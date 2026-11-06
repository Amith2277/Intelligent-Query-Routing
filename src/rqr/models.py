"""Models, routing, baselines and metrics (spec Section 7).

Latency targets are natural-log milliseconds. Every policy returns a boolean array `to_hot`
over a frame of ROUTABLE queries (eligible, usable labels on both tiers); ineligible queries
go to cold by rule and are reported separately.
"""
from __future__ import annotations

import re
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from rqr.candidates import CANDIDATES
from rqr.data import X_of
from rqr.features import FEATURE_NAMES

warnings.filterwarnings("ignore", category=UserWarning)

MONO_HOT = {"time_range_span_hours": +1, "log_est_rows_scanned": +1,
            "estimated_selectivity": +1, "has_supporting_index": -1}
MONO_COLD = {"time_range_span_hours": +1, "log_est_rows_scanned": +1, "estimated_selectivity": +1}


# ----------------------------------------------------------------------------
# training matrices
# ----------------------------------------------------------------------------
def tier_xy(df: pd.DataFrame, tier: str, with_index: bool = True):
    """X, y(ln ms) for one tier. Hot also gets the with-index labels (has_supporting_index=1)."""
    ok = ~df.mismatch.eq(True)
    sub = df[ok & df[f"y_{tier}"].notna()]
    if tier == "hot":
        sub = sub[sub.eligible]
    X, y = [X_of(sub)], [np.log(sub[f"y_{tier}"].to_numpy(float))]
    if tier == "hot" and with_index:
        for c in CANDIDATES:
            col = f"y_hot_{c}"
            if col in df:
                s2 = df[ok & df[col].notna() & df.eligible]
                if len(s2):
                    X.append(X_of(s2, has_idx=np.ones(len(s2))))
                    y.append(np.log(s2[col].to_numpy(float)))
    return np.vstack(X), np.concatenate(y)


VARIANTS = ("gbm", "gbm+w", "lin+gbm", "lin+gbm+w")
VARIANT_FILE = None   # set lazily to OUT / "router_variant.json"


class TierModel:
    """LightGBM booster, optionally on top of a ridge baseline (init_score). The linear part lets
    predictions extrapolate along log rows scanned for the heaviest queries, where pure trees
    plateau at the largest leaf value and under-predict hot-tier latency."""

    def __init__(self, booster, base=None):
        self.booster, self.base = booster, base

    def predict(self, X, num_threads=None):
        p = self.booster.predict(X, num_threads=num_threads) if num_threads else self.booster.predict(X)
        if self.base is not None:
            sc, rg = self.base
            p = p + rg.predict(sc.transform(X))
        return p

    def feature_name(self):
        return self.booster.feature_name()


def default_variant() -> str:
    from rqr.common import OUT
    f = OUT / "router_variant.json"
    if f.exists():
        import json
        return json.loads(f.read_text()).get("variant", "gbm")
    return "gbm"


def train_tier(X_tr, y_tr, X_va, y_va, mono, seed=42, threads=4, variant=None, rounds=None):
    variant = variant or default_variant()
    params = dict(objective="huber", alpha=1.0, learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
                  feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, seed=seed, deterministic=True,
                  force_row_wise=True, num_threads=threads, verbose=-1,
                  monotone_constraints=[mono.get(f, 0) for f in FEATURE_NAMES],
                  monotone_constraints_method="advanced")
    base = None
    init_tr = init_va = None
    if variant.startswith("lin"):
        sc = StandardScaler().fit(X_tr)
        rg = Ridge(alpha=1.0).fit(sc.transform(X_tr), y_tr)
        base = (sc, rg)
        init_tr = rg.predict(sc.transform(X_tr))
        init_va = rg.predict(sc.transform(X_va)) if X_va is not None and len(X_va) else None
    w = None
    if variant.endswith("+w"):                  # weight by sqrt(latency): expensive queries matter more for routing
        w = np.sqrt(np.exp(y_tr))
        w = w / w.mean()
    dtr = lgb.Dataset(X_tr, y_tr, weight=w, init_score=init_tr, feature_name=FEATURE_NAMES)
    if rounds is None and X_va is not None and len(X_va) > 10:
        dva = lgb.Dataset(X_va, y_va, init_score=init_va, reference=dtr)
        b = lgb.train(params, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        b = lgb.train(params, dtr, rounds or 200)
    return TierModel(b, base)


def select_variant(train: pd.DataFrame, val: pd.DataFrame, folds: int = 5, seed: int = 0):
    """Pick the regressor variant by routed total latency in K-fold CV over train+val only
    (the test split is never touched). Returns (best, table)."""
    from rqr.data import routable
    pool = pd.concat([train, val]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    fold_of = rng.integers(0, folds, len(pool))
    rows = []
    for v in VARIANTS:
        tot = orc = 0.0
        for k in range(folds):
            tr, te = pool[fold_of != k], pool[fold_of == k]
            R = routable(te)
            if len(R) == 0:
                continue
            h = train_tier(*tier_xy(tr, "hot"), None, None, MONO_HOT, seed, variant=v, rounds=300)
            c = train_tier(*tier_xy(tr, "cold"), None, None, MONO_COLD, seed, variant=v, rounds=300)
            th = DualRouter(h, c).to_hot(R)
            tot += total(R, th)
            orc += float(np.minimum(R.y_hot, R.y_cold).sum())
        rows.append({"variant": v, "cv_latency_ratio": tot / orc if orc else np.nan})
    t = pd.DataFrame(rows)
    return t.sort_values("cv_latency_ratio").iloc[0]["variant"], t


class DualRouter:
    """Two LightGBM regressors; route to hot when pred_hot < pred_cold - delta."""

    def __init__(self, hot, cold, delta: float = 0.0):
        self.hot, self.cold, self.delta = hot, cold, delta

    @classmethod
    def fit(cls, train: pd.DataFrame, val: pd.DataFrame, seed=42, variant=None):
        h = train_tier(*tier_xy(train, "hot"), *tier_xy(val, "hot"), MONO_HOT, seed, variant=variant)
        c = train_tier(*tier_xy(train, "cold"), *tier_xy(val, "cold"), MONO_COLD, seed, variant=variant)
        return cls(h, c)

    def predict(self, df: pd.DataFrame, has_idx=None):
        X = X_of(df, has_idx)
        return self.hot.predict(X), self.cold.predict(X)

    def to_hot(self, df: pd.DataFrame, has_idx=None, delta=None) -> np.ndarray:
        ph, pc = self.predict(df, has_idx)
        return ph < pc - (self.delta if delta is None else delta)

    def tune_delta(self, val: pd.DataFrame, grid=np.arange(-1.0, 1.01, 0.1)):
        """delta (ln units) minimising total validation latency; 0 is preferred on ties."""
        if len(val) == 0:
            return 0.0
        ph, pc = self.predict(val)
        best, best_t = 0.0, np.inf
        for d in sorted(grid, key=abs):
            t = np.where(ph < pc - d, val.y_hot, val.y_cold).sum()
            if t < best_t - 1e-9:
                best, best_t = float(d), t
        self.delta = best
        return best


# ----------------------------------------------------------------------------
# baselines (all operate on routable frames)
# ----------------------------------------------------------------------------
def total(df, to_hot):
    return float(np.where(to_hot, df.y_hot, df.y_cold).sum())


def b_static_recency(R):
    return np.ones(len(R), bool)


def b_always_cold(R):
    return np.zeros(len(R), bool)


def _tune_threshold(val, score, hot_if_below=True):
    """Pick the threshold on a scalar score minimising validation latency."""
    s = val[score].to_numpy(float)
    ok = np.isfinite(s)
    cands = np.unique(np.quantile(s[ok], np.linspace(0, 1, 41))) if ok.any() else np.array([np.inf])
    best, best_t = np.inf, np.inf
    for t in np.concatenate([[-np.inf], cands, [np.inf]]):
        t_ = total(val, s < t)
        if t_ < best_t:
            best, best_t = t, t_
    return best


def b_rows_threshold(train_val, R):
    tau = _tune_threshold(train_val, "log_est_rows_scanned")
    return R.log_est_rows_scanned.to_numpy(float) < tau


def b_planner_cost(train_val, R):
    if R.plan_cost.notna().sum() == 0 or train_val.plan_cost.notna().sum() == 0:
        return None
    c = _tune_threshold(train_val.dropna(subset=["plan_cost"]), "plan_cost")
    return R.plan_cost.fillna(np.inf).to_numpy(float) < c


def b_shape_rule(R):
    """Hand-written HTAP rule, no tuning: aggregations without time bucketing go to the columnar
    cold tier, everything else stays hot. The rule an engineer would write before any ML."""
    cold = R.has_aggregation.astype(bool) & ~R.has_time_bucket.astype(bool)
    return ~cold.to_numpy()


STRUCT_COLS = ["has_aggregation", "has_time_bucket", "has_group_by", "has_entity_filter", "has_limit", "has_order_by"]


def _structure(df) -> list[tuple]:
    return list(zip(*(df[c].astype(int) for c in STRUCT_COLS), (df.num_joins > 0).astype(int)))


def b_structure_lookup(train_val, R):
    """Lookup table, not a model: for each query structure (the yes/no features above plus 'has a
    join'), the tier with the lower total latency on train+val. Unseen structures go hot."""
    tot = {}
    for k, h, c in zip(_structure(train_val), train_val.y_hot, train_val.y_cold):
        a = tot.setdefault(k, [0.0, 0.0])
        a[0] += h
        a[1] += c
    return np.array([tot[k][0] <= tot[k][1] if k in tot else True for k in _structure(R)])


# A query with no GROUP BY and no aggregate call reads raw rows (a point lookup or a bounded
# window): on the hot tier it costs a few ms, the same order as parsing it for the router, so the
# router gains nothing on it and pays ~1 ms. This check runs on the SQL text before any parse.
_AGGREGATING = re.compile(r"\bgroup\s+by\b|\bselect\s+distinct\b|\b(?:count|sum|avg|min|max|stddev\w*|var\w*|"
                          r"percentile_\w+|quantile\w*|approx_\w+|\w+_agg|first|last|median|mode|bool_and|bool_or|"
                          r"every|histogram\w*|corr|covar_\w+|regr_\w+|entropy|kurtosis|skewness)\s*\(",
                          re.IGNORECASE)


def is_point_lookup(sql: str) -> bool:
    return _AGGREGATING.search(sql) is None


def point_mask(R) -> np.ndarray:
    return np.array([is_point_lookup(q) for q in R.sql_pg], bool)


def bypass_to_hot(router, R) -> np.ndarray:
    """Router with a point-lookup fast path: raw-row queries go hot without parsing or predicting."""
    return router.to_hot(R) | point_mask(R)


def b_ridge(train, val, R):
    out = []
    for tier in ("hot", "cold"):
        X, y = tier_xy(pd.concat([train, val]), tier, with_index=False)
        sc = StandardScaler().fit(X)
        m = Ridge(alpha=1.0).fit(sc.transform(X), y)
        out.append(m.predict(sc.transform(X_of(R))))
    return out[0] < out[1]


def b_mlp(train, val, R, seed=0):
    """Plan-free neural regressor in the spirit of Neo/QPPNet-style latency predictors, on the
    same 19 features. A re-implementation for comparison, NOT the published systems."""
    out = []
    for tier in ("hot", "cold"):
        X, y = tier_xy(pd.concat([train, val]), tier, with_index=False)
        sc = StandardScaler().fit(X)
        m = MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=600, random_state=seed).fit(sc.transform(X), y)
        out.append(m.predict(sc.transform(X_of(R))))
    return out[0] < out[1]


def b_classifier(train, val, R, seed=0):
    tr = pd.concat([train, val])
    X = X_of(tr)
    y = (tr.y_hot < tr.y_cold).astype(int)
    if y.nunique() < 2:
        return np.full(len(R), bool(y.iloc[0]))
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                           random_state=seed, verbose=-1, n_jobs=4).fit(X, y)
    return m.predict_proba(X_of(R))[:, 1] > 0.5


def b_bandit(train, val, R, seed=0, alpha=0.6, epochs=4):
    """LinUCB contextual bandit over the two tiers in the spirit of Bao's tier/arm selection
    with online feedback: it only ever sees the latency of the tier it chose. Same features,
    reward = -ln(latency). Greedy at test time. A re-implementation, NOT Bao itself."""
    tr = pd.concat([train, val])
    sc = StandardScaler().fit(X_of(tr))
    f = lambda d: np.hstack([sc.transform(X_of(d)), np.ones((len(d), 1))])
    Xt, d_ = f(tr), f(tr).shape[1]
    A = [np.eye(d_) for _ in range(2)]
    b = [np.zeros(d_) for _ in range(2)]
    rng = np.random.default_rng(seed)
    yh, yc = np.log(tr.y_hot.to_numpy(float)), np.log(tr.y_cold.to_numpy(float))
    for _ in range(epochs):
        for i in rng.permutation(len(tr)):
            x = Xt[i]
            sc_ = []
            for a in range(2):
                Ai = np.linalg.inv(A[a])
                sc_.append(x @ Ai @ b[a] + alpha * np.sqrt(x @ Ai @ x))
            a = int(np.argmax(sc_))
            r = -(yh[i] if a == 0 else yc[i])
            A[a] += np.outer(x, x)
            b[a] += r * x
    th = [np.linalg.solve(A[a], b[a]) for a in range(2)]
    Xr = f(R)
    return (Xr @ th[0]) > (Xr @ th[1])


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def route_metrics(R: pd.DataFrame, to_hot, overhead_ms=0.0) -> dict:
    """overhead_ms (scalar or per-query array) is the policy's own decision time, added to the
    chosen latency. The oracle pays none. costly_misroutes compares tiers only, without it."""
    to_hot = np.asarray(to_hot, bool)
    tier = np.where(to_hot, R.y_hot, R.y_cold)
    ch = tier + np.asarray(overhead_ms, float)
    other = np.where(to_hot, R.y_cold, R.y_hot)
    orc = np.minimum(R.y_hot, R.y_cold)
    return {
        "n": len(R),
        "latency_ratio": float(ch.sum() / orc.sum()),
        "total_s": float(ch.sum() / 1000.0),
        "acc_strict": float((ch <= orc + 1e-9).mean()),
        "acc_band10": float((ch <= 1.1 * orc).mean()),
        "p50_ms": float(np.percentile(ch, 50)), "p95_ms": float(np.percentile(ch, 95)),
        "p99_ms": float(np.percentile(ch, 99)),
        "costly_misroutes": float(((tier > 2 * other) & (tier - other > 100)).mean()),
        "hot_share": float(to_hot.mean()),
    }


def qerror(pred_ln, y_ms, censored=None) -> dict:
    y = np.log(np.asarray(y_ms, float))
    keep = np.ones(len(y), bool) if censored is None else ~np.asarray(censored, bool)
    q = np.exp(np.abs(np.asarray(pred_ln)[keep] - y[keep]))
    return {"q50": float(np.median(q)), "q90": float(np.percentile(q, 90)), "n": int(keep.sum())}


def paired_bootstrap(R: pd.DataFrame, a_hot, b_hot, n=1000, seed=0, oh_a=0.0, oh_b=0.0):
    """Distribution of ratio(a) - ratio(b) over query resamples; a negative mean favours a.
    oh_a / oh_b: per-query decision overhead (ms) of each policy, as in route_metrics."""
    rng = np.random.default_rng(seed)
    ca = np.where(a_hot, R.y_hot, R.y_cold) + np.broadcast_to(np.asarray(oh_a, float), len(R))
    cb = np.where(b_hot, R.y_hot, R.y_cold) + np.broadcast_to(np.asarray(oh_b, float), len(R))
    orc = np.minimum(R.y_hot, R.y_cold).to_numpy()
    idx = rng.integers(0, len(R), (n, len(R)))
    d = ca[idx].sum(1) / orc[idx].sum(1) - cb[idx].sum(1) / orc[idx].sum(1)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
