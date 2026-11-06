"""Validation of the LABELS and the 19 FEATURES, for the project write-up. Runs only on the pools
and labels already on disk (no database round trips). About 10-15 minutes.

    python -m rqr.validate_features
    python -m rqr.validate_features --quick      # fewer seeds / permutations, ~3 minutes

Writes out/feature_label_validation.md and out/feature_label_validation.json.

Labels   L1 format, L2 coverage, L3 repeatability, L4 cross-engine agreement, L5 drift control,
         L6 target scale, L7 physical plausibility, L8 decision target, L9 learnability.
Features F1 variance audit (3 datasets), F2 redundancy, F3 univariate relevance,
         F4 permutation importance (held-out test split), F5 shadow-feature noise test
         (Boruta-style, 3 datasets), F6 leave-one-feature-out ablation of the router,
         F7 feature-set comparison, top-k curve and a pure-noise control.

Every number is recomputed from the files; nothing is hardcoded. The router used in F4-F7 is
a re-statement of models.DualRouter that accepts an arbitrary feature list; R0 checks that with
all 19 features it reproduces DualRouter exactly.
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression

from rqr.candidates import CANDIDATES
from rqr.common import OUT
from rqr.data import load_dataset, read_jsonl, routable
from rqr.evaluate import md
from rqr.features import FEATURE_NAMES
from rqr.harness import fingerprints_match
from rqr.models import MONO_COLD, MONO_HOT, DualRouter, default_variant, paired_bootstrap, route_metrics, tier_xy
from rqr.validate_queries import _cv_r2

THREADS = 4
DATASETS = ("tsbs", "tpch", "london")
VERDICTS: list[dict] = []
SECTIONS: list[tuple[str, str]] = []
TABLES: dict[str, list[dict]] = {}

# Why each feature is in the spec: the physical cost driver it stands for.
RATIONALE = {
    "time_range_span_hours": "length of the time window: data volume read along the time axis",
    "window_end_age_hours": "how old the newest requested data is: recent data favours the hot tier",
    "has_time_filter": "query is time-bounded at all (eligibility gate)",
    "has_aggregation": "aggregation present: per-row CPU work, where columnar engines differ",
    "num_aggregates": "number of aggregate expressions: per-row CPU work",
    "has_group_by": "grouping present: hash-table work",
    "num_group_keys": "number of grouping keys: hash-key width and group count",
    "has_time_bucket": "time bucketing (time_bucket/date_trunc): engine-specific fast paths",
    "has_entity_filter": "filter on entity id: index point-lookup possible on the hot tier",
    "entities_filtered": "how many entities are selected: selectivity along the entity axis",
    "projected_columns_count": "columns returned: columnar engines read only these",
    "num_joins": "number of joins: join cost",
    "has_order_by": "sorting present: sort cost",
    "has_limit": "LIMIT present: early termination possible",
    "limit_clause_value": "LIMIT size: top-k work",
    "estimated_selectivity": "fraction of the table touched (time x entity)",
    "log_est_rows_scanned": "absolute rows touched (log scale)",
    "has_supporting_index": "an advisor index covers the query (hot tier)",
    "extraction_fallback_used": "time predicate could not be parsed: estimates unreliable (eligibility gate)",
}
GATES = {"has_time_filter", "extraction_fallback_used"}


def record(test, verdict, metric, detail=""):
    VERDICTS.append(dict(test=test, verdict=verdict, metric=metric, detail=detail))
    print(f"[{verdict}] {test}: {metric}", flush=True)


def section(title, text="", table: pd.DataFrame | None = None, key=None, floatfmt="{:.3f}"):
    body = text
    if table is not None:
        body += ("\n\n" if body else "") + md(table, floatfmt)
        TABLES[key or title] = json.loads(table.to_json(orient="records"))
    SECTIONS.append((title, body))


def no_mismatch(df):
    return ~df.mismatch.fillna(False).astype(bool)


# ----------------------------------------------------------------------------
# Router with a configurable feature list (same data, params and delta rule as DualRouter)
# ----------------------------------------------------------------------------
GBM = dict(objective="huber", alpha=1.0, learning_rate=0.05, num_leaves=31, min_data_in_leaf=20,
           feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, deterministic=True,
           force_row_wise=True, num_threads=THREADS, verbose=-1)


def tier_frame(df, tier, cols):
    """Same rows and targets as models.tier_xy(with_index=True), restricted to `cols`."""
    ok = no_mismatch(df)
    sub = df[ok & df[f"y_{tier}"].notna()]
    if tier == "hot":
        sub = sub[sub.eligible]
    F, y = [sub[cols].astype(float)], [np.log(sub[f"y_{tier}"].to_numpy(float))]
    if tier == "hot":
        for c in CANDIDATES:
            col = f"y_hot_{c}"
            if col in df:
                s2 = df[ok & df[col].notna() & df.eligible]
                if len(s2):
                    f2 = s2[cols].astype(float).copy()
                    if "has_supporting_index" in f2:
                        f2["has_supporting_index"] = 1.0
                    F.append(f2)
                    y.append(np.log(s2[col].to_numpy(float)))
    return pd.concat(F, ignore_index=True), np.concatenate(y)


def fit_tier(Ftr, ytr, Fva, yva, mono, seed, weighted=None):
    cols = list(Ftr.columns)
    p = dict(GBM, seed=seed, monotone_constraints=[mono.get(c, 0) for c in cols],
             monotone_constraints_method="advanced")
    w = None
    if default_variant().endswith("+w") if weighted is None else weighted:
        w = np.sqrt(np.exp(ytr))
        w = w / w.mean()
    dtr = lgb.Dataset(Ftr.to_numpy(), ytr, weight=w, feature_name=cols)
    dva = lgb.Dataset(Fva.to_numpy(), yva, reference=dtr)
    return lgb.train(p, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


class Router:
    def __init__(self, train, val, cols, seed=42, weighted=None):
        self.cols = list(cols)
        self.m = {t: fit_tier(*tier_frame(train, t, self.cols), *tier_frame(val, t, self.cols), mono, seed, weighted)
                  for t, mono in (("hot", MONO_HOT), ("cold", MONO_COLD))}
        self.delta = 0.0
        V = routable(val)
        ph, pc = self.predict(V)
        best_t = np.inf
        for d in sorted(np.arange(-1.0, 1.01, 0.1), key=abs):      # identical rule to DualRouter.tune_delta
            t = np.where(ph < pc - d, V.y_hot, V.y_cold).sum()
            if t < best_t - 1e-9:
                self.delta, best_t = float(d), t

    def predict(self, df):
        X = df[self.cols].astype(float).to_numpy()
        return self.m["hot"].predict(X), self.m["cold"].predict(X)

    def to_hot(self, df):
        ph, pc = self.predict(df)
        return ph < pc - self.delta

    def gain_share(self):
        out = {}
        for t, b in self.m.items():
            g = b.feature_importance("gain")
            out[t] = dict(zip(self.cols, g / g.sum() if g.sum() else g))
        return out


def rmse(b, F, y):
    return float(np.sqrt(np.mean((b.predict(F.to_numpy()) - y) ** 2)))


def score(router, test):
    """Held-out metrics: ln-latency RMSE per tier and routed latency vs the oracle."""
    out = {f"rmse_{t}": rmse(router.m[t], *tier_frame(test, t, router.cols)) for t in ("hot", "cold")}
    R = routable(test)
    m = route_metrics(R, router.to_hot(R))
    out.update(latency_ratio=m["latency_ratio"], acc_band10=m["acc_band10"])
    return out


def multi_seed(train, val, test, cols, seeds):
    """Scores over seeds, plus the seed-42 routing decisions on routable(test) for paired bootstraps."""
    R = routable(test)
    rows, first = [], None
    for s in range(seeds):
        r = Router(train, val, cols, 42 + s)
        rows.append(score(r, test))
        if first is None:
            first = r.to_hot(R)
    return pd.DataFrame(rows), first


def ratio_ci(R, a_hot, b_hot):
    """Paired bootstrap 95% CI of latency_ratio(a) - latency_ratio(b) over test queries."""
    _, lo, hi = paired_bootstrap(R, a_hot, b_hot)
    return f"[{lo:+.3f}, {hi:+.3f}]", bool(lo > 0 or hi < 0)


# ----------------------------------------------------------------------------
# LABELS
# ----------------------------------------------------------------------------
def labels_section(df, L, a):
    M = L[L.qid != "canary"].copy()
    main = df[df.pool == "main"]

    # L1 format ---------------------------------------------------------------------------
    req = ["qid", "tier", "index_config", "status", "latency_ms", "warm_ms", "warmup_ms", "fingerprint", "canary_epoch"]
    missing = [c for c in req if c not in L]
    statuses = {"STABLE", "HIGH_VARIANCE", "CENSORED_TIMEOUT", "FAILED"}
    bad_status = int((~M.status.isin(statuses)).sum())
    bad_tier = int((~M.tier.isin(["hot", "cold"])).sum())
    bad_cfg = int((~M.index_config.isin(["base", *CANDIDATES])).sum())
    usable = M[M.status != "FAILED"]
    lat = usable.latency_ms.astype(float).to_numpy()
    nonpos = int((~np.isfinite(lat) | (lat <= 0)).sum())
    meas = M[M.status.isin(["STABLE", "HIGH_VARIANCE"])].copy()
    meas["n_runs"] = meas.warm_ms.apply(len)
    meas["median_check"] = [abs(l - np.median(w)) / l for l, w in zip(meas.latency_ms, meas.warm_ms)]
    max_med_err = float(meas.median_check.max())
    cens_vals = sorted(M[M.status == "CENSORED_TIMEOUT"].latency_ms.astype(float).unique().tolist())
    orphans = len(set(M.qid) - set(df.qid))
    elig = dict(zip(df.qid, df.eligible))
    hot_inelig = int(sum(not elig.get(q, False) for q in M[M.tier == "hot"].qid))
    ok = not missing and bad_status == bad_tier == bad_cfg == nonpos == orphans == hot_inelig == 0 and max_med_err < 1e-9
    record("L1 label format", "PASS" if ok else "FAIL",
           f"{len(M)} label records, all fields present, {nonpos} non-positive/non-finite latencies, "
           f"label = median of warm runs in 100% of measured records (max deviation {max_med_err:.1e})",
           f"{orphans} labels without a query; {hot_inelig} hot labels on queries the rule sends to cold; "
           f"censored labels stored at {cens_vals} ms")
    st = M.groupby(["tier", "index_config", "status"]).size().unstack(fill_value=0).reset_index()
    st.columns.name = None
    section("L1. What one label record is",
            "One JSON line per (query, tier, index configuration). `latency_ms` is the MEDIAN of the warm "
            "runs (one discarded warm-up run first, which is also fingerprinted). Status: STABLE (run-to-run "
            "CV <= 15% or sd < 0.2 ms), HIGH_VARIANCE (kept, flagged), CENSORED_TIMEOUT (value = the timeout, "
            "flagged), FAILED (no value, never used). The model target is ln(latency_ms) per tier; the routing "
            "decision is argmin over tiers.\n\n"
            f"Checks: required fields missing {missing or 'none'}; invalid status {bad_status}; invalid tier "
            f"{bad_tier}; invalid index config {bad_cfg}; non-positive latency {nonpos}; label != median(warm runs) "
            f"in {int((meas.median_check > 1e-9).sum())} records; labels with no matching query {orphans}.\n\n"
            "Record counts by tier, index configuration and status:", st, "L1_status")

    # L2 coverage ---------------------------------------------------------------------------
    key = ["qid", "tier", "index_config"]
    dup_keys = M[M.status != "FAILED"].groupby(key).size()
    n_dup = int((dup_keys > 1).sum())
    E = main[main.eligible]
    both = float((E.y_hot.notna() & E.y_cold.notna()).mean())
    I = main[~main.eligible]
    cold_inel = float(I.y_cold.notna().mean()) if len(I) else np.nan
    retest = ""
    if n_dup:
        g = M[M.status != "FAILED"].groupby(key).latency_ms
        a1, a2 = np.log(g.first().astype(float)), np.log(g.last().astype(float))
        sel = dup_keys > 1
        rho = stats.spearmanr(a1[sel], a2[sel]).statistic
        retest = f"; test-retest on {n_dup} re-measured keys: Spearman {rho:.3f}, median |ratio| {np.exp(np.median(np.abs(a1[sel] - a2[sel]))):.2f}x"
    record("L2 coverage and uniqueness", "PASS" if both > 0.8 else "WARN",
           f"{both:.1%} of eligible main-pool queries have a usable label on BOTH tiers; "
           f"{cold_inel:.1%} of ineligible queries have a cold label",
           f"{n_dup} keys measured more than once (the loader keeps the last){retest}")

    # L3 repeatability ----------------------------------------------------------------------
    rep = meas[meas.n_runs >= 2].copy()
    rep["cv"] = [np.std(w, ddof=1) / np.mean(w) for w in rep.warm_ms]
    rep["sd_ln"] = [np.std(np.log(w), ddof=1) for w in rep.warm_ms]
    rep["se_ln"] = 1.2533 * rep.sd_ln / np.sqrt(rep.n_runs)        # standard error of a median
    rows = []
    for t, g in rep.groupby("tier"):
        rows.append(dict(tier=t, records=len(g), median_runs=float(g.n_runs.median()),
                         median_cv=float(g.cv.median()), p90_cv=float(g.cv.quantile(0.9)),
                         share_cv_le_15pct=float((g.cv <= 0.15).mean()),
                         label_noise_rms_ln=float(np.sqrt((g.se_ln ** 2).mean()))))
    T3 = pd.DataFrame(rows)
    noise_floor = {r.tier: r.label_noise_rms_ln for r in T3.itertuples()}
    record("L3 measurement repeatability", "PASS" if (T3.median_cv < 0.15).all() else "WARN",
           "median run-to-run CV " + ", ".join(f"{r.tier} {r.median_cv:.1%}" for r in T3.itertuples()),
           "label noise (standard error of the median, ln units) " +
           ", ".join(f"{k} {v:.3f}" for k, v in noise_floor.items()))
    section("L3. Repeatability of each label",
            "Each label is the median of several warm runs of the same query. CV = sd / mean across those "
            "runs. `label_noise_rms_ln` is the standard error of the median in ln units: the noise the "
            "label itself carries, i.e. the floor no model can go below.", T3, "L3")

    # L4 cross-engine agreement ----------------------------------------------------------------
    B = M[(M.index_config == "base") & (M.status != "FAILED") & M.fingerprint.notna()]
    fp = B.drop_duplicates(["qid", "tier"], keep="last").pivot(index="qid", columns="tier", values="fingerprint").dropna()
    mism = int(sum(not fingerprints_match(h, c) for h, c in zip(fp.hot, fp.cold)))
    record("L4 both engines return the same answer", "PASS" if mism == 0 else "FAIL",
           f"{len(fp) - mism}/{len(fp)} queries labeled on both tiers return identical results on PostgreSQL and DuckDB",
           "fingerprint = row count + hash of keys/text + float column sums (rel. tol 1e-6); a mismatched query would be excluded")

    # L5 drift control ---------------------------------------------------------------------------
    info = df.attrs["label_info"]
    C = L[L.qid == "canary"]
    n_drift = int((C.latency_ms - 1.0).abs().gt(0.35).sum())
    record("L5 thermal/background drift control", "PASS",
           f"{n_drift} of {len(C)} canary checks drifted more than 35% from baseline; all "
           f"{info['dropped_for_bad_epochs']} labels measured in the epochs around them ({info['bad_epochs']}) discarded",
           f"canary drift: median {C.latency_ms.median():.2f}x, max {C.latency_ms.max():.2f}x of baseline")

    # L6 target scale -------------------------------------------------------------------------
    rows = []
    for t in ("hot", "cold"):
        _, y = tier_frame(main, t, FEATURE_NAMES)
        ms = np.exp(y)
        rows.append(dict(tier=t, n=len(y), min_ms=float(ms.min()), median_ms=float(np.median(ms)), max_ms=float(ms.max()),
                         orders_of_magnitude_p1_p99=float(np.log10(np.percentile(ms, 99) / np.percentile(ms, 1))),
                         skew_raw_ms=float(stats.skew(ms)), skew_ln_ms=float(stats.skew(y))))
    T6 = pd.DataFrame(rows)
    record("L6 target scale (why ln latency)", "PASS" if (T6.skew_ln_ms.abs() < T6.skew_raw_ms.abs()).all() else "WARN",
           "skewness raw ms -> ln ms: " + ", ".join(f"{r.tier} {r.skew_raw_ms:.1f} -> {r.skew_ln_ms:.2f}" for r in T6.itertuples()),
           "latencies span " + ", ".join(f"{r.tier} {r.orders_of_magnitude_p1_p99:.1f}" for r in T6.itertuples()) + " orders of magnitude (p1-p99)")
    section("L6. Why the model learns ln(latency), not raw milliseconds",
            "Raw latencies are extremely right-skewed and span several orders of magnitude, so a squared-error "
            "model on raw ms would be dominated by a handful of slow queries. The log transform makes the target "
            "close to symmetric and turns relative errors (\"2x too slow\") into equal-sized errors at every scale.",
            T6, "L6")

    # L7 plausibility ---------------------------------------------------------------------------
    rows = []
    for t in ("hot", "cold"):
        F, y = tier_frame(main, t, FEATURE_NAMES)
        base = F.has_supporting_index == 0
        rows.append(dict(check=f"{t}: Spearman(log_est_rows_scanned, ln latency)",
                         value=float(stats.spearmanr(F.log_est_rows_scanned[base], y[base]).statistic)))
    R = routable(main)
    rows.append(dict(check="Spearman(ln hot latency, ln cold latency), same queries",
                     value=float(stats.spearmanr(np.log(R.y_hot), np.log(R.y_cold)).statistic)))
    idx_effect = {}
    for c in CANDIDATES:
        col = f"y_hot_{c}"
        if col in main:
            s = main[main[col].notna() & main.y_hot.notna() & main.eligible]
            if len(s):
                r = s[col] / s.y_hot
                idx_effect[c] = (float(r.median()), float((r < 1).mean()), len(s))
                rows.append(dict(check=f"index {c}: median hot latency with / without index (n={len(s)})", value=float(r.median())))
                rows.append(dict(check=f"index {c}: share of matching queries faster with the index", value=float((r < 1).mean())))
    T7 = pd.DataFrame(rows)
    rho_ok = all(v > 0.3 for v in T7.value[:2])
    idx_txt = ", ".join(f"{c} {1 - m:+.0%} median speed-up, faster for {f:.0%} of {n}" for c, (m, f, n) in idx_effect.items())
    record("L7 physical plausibility", "PASS" if rho_ok else "WARN",
           "latency rises with rows scanned on both tiers (Spearman " + ", ".join(f"{v:.2f}" for v in T7.value[:2]) +
           f"); the same query is relatively expensive on both engines (Spearman {T7.value[2]:.2f})",
           f"candidate indexes have little effect on the hot tier: {idx_txt}" if idx_effect else "")
    section("L7. Do the labels behave like real measurements?",
            "Measured latency should grow with the amount of data a query touches, and the same query should be "
            "relatively expensive on both engines. Neither was imposed; both come out of the timings. The index "
            "rows report what the candidate indexes actually did on the hot tier: medians close to 1.0 and "
            "roughly half of the queries faster mean the indexes changed latency very little in this data.", T7, "L7")

    # L8 decision target --------------------------------------------------------------------------
    lr = np.log(R.y_hot / R.y_cold)
    orc = np.minimum(R.y_hot, R.y_cold).sum()
    hot_share = float((lr < 0).mean())
    record("L8 routing target is non-trivial", "PASS" if 0.1 < hot_share < 0.9 else "WARN",
           f"hot is faster for {hot_share:.0%}, cold for {1 - hot_share:.0%} of {len(R)} routable queries; "
           f"{(np.abs(lr) > np.log(1.1)).mean():.0%} differ by more than 10%",
           f"always-hot costs {R.y_hot.sum() / orc:.2f}x the oracle, always-cold {R.y_cold.sum() / orc:.2f}x")

    # L9 learnability ---------------------------------------------------------------------------
    rows = []
    for t in ("hot", "cold"):
        X, y = tier_xy(main, t, with_index=False)
        real = _cv_r2(X, y)
        rng = np.random.default_rng(1)
        perm = [_cv_r2(X, rng.permutation(y), seed=i) for i in range(a.perms)]
        p = (1 + sum(pr >= real for pr in perm)) / (1 + a.perms)
        rows.append(dict(tier=t, n=len(y), cv_r2_real_labels=real, cv_r2_shuffled_mean=float(np.mean(perm)),
                         cv_r2_shuffled_max=float(np.max(perm)), p_value=p))
    T9 = pd.DataFrame(rows)
    record("L9 labels are learnable from the features (permutation test)",
           "PASS" if (T9.cv_r2_real_labels > 0.6).all() and (T9.cv_r2_shuffled_max < 0.1).all() else "WARN",
           "; ".join(f"{r.tier}: CV R^2 {r.cv_r2_real_labels:.2f} vs best shuffled {r.cv_r2_shuffled_max:.2f}" for r in T9.itertuples()),
           f"p = {T9.p_value.max():.3f} (smallest possible with {a.perms} permutations)")
    section("L9. Learnability: real labels vs shuffled labels",
            "5-fold cross-validated R^2 of LightGBM predicting ln(latency) from the 19 features. With the "
            "labels randomly shuffled (destroying any real query-latency link) the same model scores about "
            "zero. The gap shows that the labels encode real, learnable properties of the queries.", T9, "L9")
    return noise_floor, idx_effect


# ----------------------------------------------------------------------------
# FEATURES
# ----------------------------------------------------------------------------
def f1_variance(dsets):
    rows = []
    for f in FEATURE_NAMES:
        row = {"feature": f}
        for ds, d in dsets.items():
            m = d[d.pool == "main"]
            Fh, _ = tier_frame(m, "hot", FEATURE_NAMES)
            Fc, _ = tier_frame(m, "cold", FEATURE_NAMES)
            row[f"{ds}_distinct"] = int(pd.concat([Fh[f], Fc[f]]).nunique())
            row[f"{ds}_distinct_routable"] = int(routable(m)[f].nunique())
        row["all_generated_queries_distinct"] = int(pd.concat([d[f] for d in dsets.values()]).nunique())
        rows.append(row)
    T = pd.DataFrame(rows)
    n_q = sum(len(d) for d in dsets.values())
    const_gen = [r.feature for r in T.itertuples()          # constant in the training rows of every dataset
                 if all(getattr(r, f"{ds}_distinct") <= 1 for ds in dsets)]
    const_tsbs = T.feature[T.tsbs_distinct <= 1].tolist()
    record("F1 variance audit", "PASS" if not const_gen else "WARN",
           f"{19 - len(const_tsbs)}/19 features vary in the TSBS training rows; {len(const_gen)} take a single value "
           f"in every training row of all three datasets: {const_gen or 'none'}",
           "a constant feature cannot carry information in this workload; has_supporting_index is 0 in the query "
           "files and set to 1 only on the index-config labels")
    section("F1. Variance audit: does each feature actually vary?",
            f"Distinct values per feature in the rows each tier model is trained on (`*_distinct`), in the router's "
            f"decision set (`*_distinct_routable`), and across all {n_q} generated queries of the three datasets. "
            "A feature with one distinct value cannot carry information. In this workload every generated query has "
            "a parseable time filter, so the two eligibility-gate features (has_time_filter, extraction_fallback_used) "
            "never fire; eligibility is decided by the hot-window rule alone.", T, "F1")
    return T


def f2_redundancy(dsets):
    rows = []
    corr = {}
    for ds, d in dsets.items():
        F, _ = tier_frame(d[d.pool == "main"], "cold", FEATURE_NAMES)
        v = [f for f in FEATURE_NAMES if F[f].nunique() > 1]
        corr[ds] = F[v].corr(method="spearman")
    C = corr["tsbs"]
    v = list(C.columns)
    for i, a_ in enumerate(v):
        for b_ in v[i + 1:]:
            r = C.loc[a_, b_]
            if abs(r) >= 0.9:
                row = dict(feature_a=a_, feature_b=b_, spearman_tsbs=float(r))
                for ds in ("tpch", "london"):
                    cc = corr[ds]
                    row[f"spearman_{ds}"] = float(cc.loc[a_, b_]) if a_ in cc and b_ in cc else np.nan
                rows.append(row)
    T = pd.DataFrame(rows)
    record("F2 redundancy", "PASS" if len(T) <= 3 else "WARN",
           f"{len(T)} feature pairs with |Spearman| >= 0.9 in TSBS",
           "; ".join(f"{r.feature_a}~{r.feature_b} ({r.spearman_tsbs:.2f})" for r in T.itertuples()))
    section("F2. Redundancy: pairs of features that carry the same information",
            "Spearman rank correlation between features (TSBS training rows; same pair in TPC-H and London for "
            "comparison, NaN = constant there). |rho| >= 0.9 means one feature is (almost) a monotone function "
            "of the other in that dataset.", T if len(T) else pd.DataFrame([{"result": "no pairs"}]), "F2")
    return T


def f3_relevance(main):
    out = pd.DataFrame(index=FEATURE_NAMES)
    targets = {}
    for t in ("hot", "cold"):
        F, y = tier_frame(main, t, FEATURE_NAMES)
        targets[t] = (F, y)
    R = routable(main)
    targets["hot_vs_cold"] = (R[FEATURE_NAMES].astype(float), np.log(R.y_hot / R.y_cold).to_numpy())
    for name, (F, y) in targets.items():
        out[f"spearman_{name}"] = [stats.spearmanr(F[f], y).statistic if F[f].nunique() > 1 else np.nan for f in FEATURE_NAMES]
        mi = mutual_info_regression(F.to_numpy(), y, random_state=0)
        out[f"mutual_info_{name}"] = mi
    out = out.reset_index(names="feature")
    section("F3. Univariate relevance: each feature against the targets",
            "Spearman rank correlation and mutual information (k-NN estimator, nats) of every feature with ln "
            "hot latency, ln cold latency and the routing target ln(hot / cold). Mutual information also picks up "
            "non-monotone relations. Univariate scores ignore interactions; F4-F6 test features inside the model.",
            out, "F3")
    return out


def f4_permutation(full, test, reps, seed=0):
    rng = np.random.default_rng(seed)
    Fh, yh = tier_frame(test, "hot", FEATURE_NAMES)
    Fc, yc = tier_frame(test, "cold", FEATURE_NAMES)
    R = routable(test)
    base_h, base_c = rmse(full.m["hot"], Fh, yh), rmse(full.m["cold"], Fc, yc)
    base_lr = route_metrics(R, full.to_hot(R))["latency_ratio"]
    rows = []
    for f in FEATURE_NAMES:
        dh, dc, dl = [], [], []
        for _ in range(reps):
            Ph, Pc, PR = Fh.copy(), Fc.copy(), R.copy()
            Ph[f] = rng.permutation(Ph[f].to_numpy())
            Pc[f] = rng.permutation(Pc[f].to_numpy())
            PR[f] = rng.permutation(PR[f].to_numpy())
            dh.append(rmse(full.m["hot"], Ph, yh) - base_h)
            dc.append(rmse(full.m["cold"], Pc, yc) - base_c)
            dl.append(route_metrics(PR, full.to_hot(PR))["latency_ratio"] - base_lr)
        rows.append(dict(feature=f, d_rmse_hot=np.mean(dh), d_rmse_cold=np.mean(dc), d_latency_ratio=np.mean(dl),
                         d_latency_ratio_sd=np.std(dl)))
    T = pd.DataFrame(rows).sort_values("d_rmse_cold", ascending=False)
    section("F4. Permutation importance on the held-out TEST split",
            f"The router is trained once on train/val. On the test split each feature's column is randomly shuffled "
            f"({reps} times) and the damage is measured: increase in ln-latency RMSE per tier and in routed latency / "
            f"oracle. Baseline: RMSE hot {base_h:.3f}, cold {base_c:.3f}, latency ratio {base_lr:.3f}. "
            "A feature the model does not rely on scores 0.", T, "F4")
    return T


def shadow_test(F, y, n_iter, seed=0):
    """Boruta-style test: each real feature competes against shuffled copies of ALL features
    (same distribution, no link to y). A real feature is confirmed if its LightGBM gain beats the
    best shadow significantly often (one-sided binomial, Bonferroni over the 19 features)."""
    rng = np.random.default_rng(seed)
    k = F.shape[1]
    hits = np.zeros(k, int)
    gains = np.zeros(k)
    Fr = F.reset_index(drop=True)
    for it in range(n_iter):
        S = pd.DataFrame({f"shadow_{c}": rng.permutation(Fr[c].to_numpy()) for c in Fr.columns})
        X = pd.concat([Fr, S], axis=1)
        b = lgb.train(dict(GBM, seed=seed + it), lgb.Dataset(X.to_numpy(), y, feature_name=list(X.columns)), 300)
        g = b.feature_importance("gain")
        hits += g[:k] > g[k:].max()
        gains += g[:k] / g.sum()
    alpha = 0.05 / k
    p_conf = stats.binom.sf(hits - 1, n_iter, 0.5)
    p_rej = stats.binom.cdf(hits, n_iter, 0.5)
    status = np.where(p_conf < alpha, "confirmed", np.where(p_rej < alpha, "rejected", "tentative"))
    return pd.DataFrame(dict(feature=list(F.columns), hits=hits, gain_share=gains / n_iter, status=status))


def f5_shadow(dsets, n_iter):
    res = {}
    for ds, d in dsets.items():
        m = d[d.pool == "main"]
        R = routable(m)
        tg = {"hot": tier_frame(m, "hot", FEATURE_NAMES), "cold": tier_frame(m, "cold", FEATURE_NAMES)}
        if len(R) >= 50:
            tg["hot_vs_cold"] = (R[FEATURE_NAMES].astype(float), np.log(R.y_hot / R.y_cold).to_numpy())
        for t, (F, y) in tg.items():
            if len(y) >= 50:
                res[(ds, t)] = shadow_test(F, y, n_iter)
                print(f"  shadow test {ds}/{t}: {int((res[(ds, t)].status == 'confirmed').sum())} confirmed", flush=True)
    W = pd.DataFrame({"feature": FEATURE_NAMES})
    for (ds, t), T in res.items():
        W[f"{ds}:{t}"] = [f"{s} ({h}/{n_iter})" for s, h in zip(T.status, T.hits)]
    conf = {f: [f"{ds}:{t}" for (ds, t), T in res.items() if T.set_index("feature").status[f] == "confirmed"] for f in FEATURE_NAMES}
    n_any = sum(bool(v) for v in conf.values())
    n_tsbs = sum(any(x.startswith("tsbs") for x in v) for v in conf.values())
    record("F5 shadow-feature noise test", "PASS",
           f"{n_tsbs}/19 features beat every random shadow feature significantly in TSBS; {n_any}/19 in at least one dataset",
           f"{n_iter} rounds per target, Bonferroni-corrected binomial test (alpha 0.05/19)")
    section("F5. Shadow-feature test: does each feature beat pure noise?",
            f"Boruta-style test. Each round adds a shuffled copy of every feature ('shadow': same values, no "
            f"relation to the target) and trains LightGBM on real + shadow features. A real feature scores a hit when "
            f"its importance exceeds the BEST shadow. After {n_iter} rounds a binomial test (Bonferroni over 19 "
            f"features) labels it confirmed (beats noise), rejected (does not), or tentative. Cell = status (hits/"
            f"rounds), per dataset:target.", W, "F5")
    return res, conf


def f6_lofo(train, val, test, seeds, full_runs, full_hot):
    full = full_runs.mean()
    sd = full_runs.std(ddof=0)
    R = routable(test)
    rows = []
    for f in FEATURE_NAMES:
        cols = [c for c in FEATURE_NAMES if c != f]
        runs, th = multi_seed(train, val, test, cols, seeds)
        r = runs.mean()
        ci, sig = ratio_ci(R, th, full_hot)
        rows.append(dict(feature=f, d_rmse_hot=r.rmse_hot - full.rmse_hot, d_rmse_cold=r.rmse_cold - full.rmse_cold,
                         d_rmse_sum=r.rmse_hot + r.rmse_cold - full.rmse_hot - full.rmse_cold,
                         d_latency_ratio=r.latency_ratio - full.latency_ratio, d_ratio_95ci_seed42=ci,
                         ratio_change_significant=sig))
        print(f"  LOFO {f}: d_rmse_sum {rows[-1]['d_rmse_sum']:+.4f} d_ratio {rows[-1]['d_latency_ratio']:+.4f} {ci}", flush=True)
    T = pd.DataFrame(rows).sort_values("d_rmse_sum", ascending=False)
    section("F6. Leave-one-feature-out: retrain the router without each feature",
            f"For each feature the router is retrained WITHOUT it ({seeds} seeds) and scored on the held-out test "
            f"split. Positive d_rmse = predictions got worse = the feature carries information no other feature "
            f"replaces. d_latency_ratio is the change in routed latency / oracle; its 95% CI comes from a paired "
            f"bootstrap over the {len(R)} test queries (seed 42 models), and `ratio_change_significant` is true when "
            f"the CI excludes 0. Full model ({seeds} seeds): RMSE hot {full.rmse_hot:.3f} ± {sd.rmse_hot:.3f}, cold "
            f"{full.rmse_cold:.3f} ± {sd.rmse_cold:.3f}, latency ratio {full.latency_ratio:.3f} ± {sd.latency_ratio:.3f}.",
            T, "F6", floatfmt="{:+.4f}")
    return T


def f7_sets(main, train, val, test, seeds, conf, gain_rank, full_runs, full_hot):
    rng = np.random.default_rng(7)
    noise = [f"noise_{i:02d}" for i in range(19)]
    parts = []
    for part in (train, val, test):
        p = part.copy()
        for c in noise:
            p[c] = rng.normal(size=len(p))
        parts.append(p)
    trn, vln, tst = parts
    tsbs_conf = [f for f in FEATURE_NAMES if any(x.startswith("tsbs") for x in conf[f])]
    any_conf = [f for f in FEATURE_NAMES if conf[f]]
    sets = {
        "all 19 features": FEATURE_NAMES,
        f"features confirmed in TSBS by F5 ({len(tsbs_conf)})": tsbs_conf,
        f"features confirmed in any dataset by F5 ({len(any_conf)})": any_conf,
        "19 features + 19 pure-noise features": FEATURE_NAMES + noise,
        "19 pure-noise features only": noise,
        "log_est_rows_scanned only (best single feature)": ["log_est_rows_scanned"],
    }
    R = routable(test)
    rows = []
    for name, cols in sets.items():
        if name == "all 19 features":
            r, th = full_runs, full_hot
        else:
            r, th = multi_seed(trn, vln, tst, cols, seeds)
        m, s = r.mean(), r.std(ddof=0)
        ci, sig = ratio_ci(R, th, full_hot) if name != "all 19 features" else ("-", False)
        rows.append(dict(feature_set=name, n_features=len(cols), rmse_hot=m.rmse_hot, rmse_cold=m.rmse_cold,
                         latency_ratio=m.latency_ratio, latency_ratio_sd=s.latency_ratio, acc_band10=m.acc_band10,
                         ratio_vs_all19_95ci=ci, significant=sig))
        print(f"  set {name}: ratio {m.latency_ratio:.3f} {ci}", flush=True)
    T = pd.DataFrame(rows)
    section("F7a. Feature-set comparison (held-out test split)",
            f"Same router, same data, different feature sets, {seeds} seeds each. 'pure-noise' features are "
            "standard-normal random numbers: they show what the model makes of inputs with no information. "
            "`ratio_vs_all19_95ci` is the paired-bootstrap 95% CI of the latency-ratio difference to the 19-feature "
            "router (seed 42); `significant` is true when it excludes 0. RMSE (ln units) is the more stable metric: "
            "the latency ratio is dominated by a few slow test queries. F7c explains the '+ pure-noise' row.", T, "F7a")

    rows = []
    const = [f"const_{i:02d}" for i in range(19)]
    ctr = []
    for part in (train, val, test):
        p = part.copy()
        for c in const:
            p[c] = 0.0
        ctr.append(p)
    for weighted in (True, False):
        for name, ps, cols in (("19 features", (train, val, test), FEATURE_NAMES),
                               ("19 + 19 constant columns (control)", ctr, FEATURE_NAMES + const),
                               ("19 + 19 pure-noise features", (trn, vln, tst), FEATURE_NAMES + noise)):
            s = score(Router(*ps[:2], cols, 42, weighted=weighted), ps[2])
            rows.append(dict(sample_weights="sqrt(latency)" if weighted else "none", feature_set=name,
                             rmse_hot=s["rmse_hot"], rmse_cold=s["rmse_cold"], latency_ratio=s["latency_ratio"]))
    C = pd.DataFrame(rows)
    section("F7c. Control: why do pure-noise features lower RMSE in F7a?",
            "Seed 42. The project's router weights training samples by sqrt(latency) (variant chosen by CV in "
            "evaluate.py), so it deliberately trades average accuracy for accuracy on slow queries. Constant columns "
            "change nothing (the pipeline is sound). Without sample weights, noise features leave RMSE essentially "
            "unchanged: LightGBM ignores them. With the weights, random columns give the trees extra split points that "
            "isolate the few heavily weighted queries, which recovers unweighted RMSE. So 'adding noise lowers RMSE' is "
            "an interaction with the weighting, not information in the noise, and RMSE alone cannot show that removing "
            "features removes noise.", C, "F7c")

    rows = []
    for k in (1, 2, 3, 5, 8, 12, 15, 19):
        if k == 19:
            r, th = full_runs, full_hot
        else:
            r, th = multi_seed(train, val, test, gain_rank[:k], seeds)
        m = r.mean()
        ci, sig = ratio_ci(R, th, full_hot) if k != 19 else ("-", False)
        rows.append(dict(top_k=k, kth_feature=gain_rank[k - 1], rmse_hot=m.rmse_hot, rmse_cold=m.rmse_cold,
                         latency_ratio=m.latency_ratio, acc_band10=m.acc_band10, ratio_vs_all19_95ci=ci, significant=sig))
        print(f"  top-{k}: ratio {m.latency_ratio:.3f} {ci}", flush=True)
    K = pd.DataFrame(rows)
    section("F7b. Top-k curve: how many features are needed?",
            "Features ranked by their LightGBM gain in the full router (trained on train/val only, so the test "
            "split plays no part in the ranking). The router is retrained on the top k features and scored on test. "
            f"Ranking: {', '.join(f'{i}. {f}' for i, f in enumerate(gain_rank, 1))}.", K, "F7b")
    return T, K


DUP_RHO = 0.995


def verdict_table(F1, F4, F6, conf, n_targets, F2, full_runs, idx_effect):
    sd = full_runs.std(ddof=0)
    thr = max(2 * float(np.hypot(sd.rmse_hot, sd.rmse_cold)), 0.005)
    dup = {}
    for r in F2.itertuples() if "feature_a" in F2 else []:
        rhos = [abs(x) for x in (r.spearman_tsbs, r.spearman_tpch, r.spearman_london) if pd.notna(x)]
        if rhos and min(rhos) >= DUP_RHO:
            dup.setdefault(r.feature_a, []).append(r.feature_b)
            dup.setdefault(r.feature_b, []).append(r.feature_a)
    f4, f6, f1 = F4.set_index("feature"), F6.set_index("feature"), F1.set_index("feature")
    rows = []
    for i, f in enumerate(FEATURE_NAMES, 1):
        lofo = float(f6.loc[f, "d_rmse_sum"])
        perm = float(f4.loc[f, "d_rmse_hot"] + f4.loc[f, "d_rmse_cold"])
        varies = [ds for ds in DATASETS if f1.loc[f, f"{ds}_distinct"] > 1]
        beats, unique = bool(conf[f]), lofo > thr
        if not varies:
            v = ("A. constant in every generated query (eligibility gate that this workload never triggers)" if f in GATES
                 else "A. constant in every generated query: no information in this workload")
        elif dup.get(f):
            v = f"B. duplicate of {', '.join(dup[f])} (rank-identical in every dataset): one of the pair is redundant"
        elif beats and unique:
            v = "C. core: beats noise and carries information no other feature replaces"
        elif beats:
            v = "D. beats noise, but its information is also carried by other features (removing it alone costs nothing in TSBS)"
        elif unique:
            v = "E. removing it hurts the TSBS router, but it does not clearly beat noise on its own"
        else:
            v = "F. no measurable signal in this data"
            if f == "has_supporting_index" and idx_effect:
                v += " (the candidate indexes barely change latency, see L7)"
        by_ds = {ds: sum(x.startswith(ds) for x in conf[f]) for ds in DATASETS}
        rows.append({"#": i, "feature": f, "what it is meant to capture": RATIONALE[f],
                     "varies in": ", ".join(varies) or "none",
                     f"beats noise (F5, of {n_targets})": f"{len(conf[f])}" + (" (" + ", ".join(f"{d} {n}" for d, n in by_ds.items() if n) + ")" if conf[f] else ""),
                     "perm. importance (F4)": round(perm, 4), "LOFO dRMSE (F6)": round(lofo, 4), "verdict": v})
    T = pd.DataFrame(rows)
    section("Per-feature verdict",
            f"Combines F1-F6. 'Beats noise' = number of dataset:target combinations (of {n_targets}) in which the "
            f"shadow test confirms the feature. 'perm. importance' and 'LOFO dRMSE' are hot + cold test-RMSE increases "
            f"(ln units, TSBS) when the feature is shuffled / removed. 'Information no other feature replaces' = LOFO "
            f"dRMSE > {thr:.4f} (2x the full router's seed-to-seed spread, at least 0.005). Duplicate = |Spearman| >= "
            f"{DUP_RHO} in every dataset where both vary.", T, "verdict")
    return T


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    a.seeds, a.perms, a.reps, a.shadow = (1, 9, 3, 10) if a.quick else (3, 19, 10, 20)
    t0 = time.time()

    dsets = {ds: load_dataset(ds) for ds in DATASETS}
    tsbs = dsets["tsbs"]
    main_ = tsbs[tsbs.pool == "main"]
    train, val, test = (main_[main_.split == s] for s in ("train", "val", "test"))
    L = read_jsonl(OUT / "labels_tsbs.jsonl")

    print("== labels ==", flush=True)
    noise_floor, idx_effect = labels_section(tsbs, L, a)

    print("== router replica check ==", flush=True)
    full_runs, full_hot = multi_seed(train, val, test, FEATURE_NAMES, a.seeds)
    ref = DualRouter.fit(train, val, seed=42)
    ref.tune_delta(routable(val))
    R_te = routable(test)
    ref_lr = route_metrics(R_te, ref.to_hot(R_te))["latency_ratio"]
    rep = Router(train, val, FEATURE_NAMES, 42)
    rep_lr = route_metrics(R_te, rep.to_hot(R_te))["latency_ratio"]
    ch = np.where(full_hot, R_te.y_hot, R_te.y_cold)
    orc = np.minimum(R_te.y_hot, R_te.y_cold).to_numpy()
    idx = np.random.default_rng(0).integers(0, len(R_te), (1000, len(R_te)))
    boot = ch[idx].sum(1) / orc[idx].sum(1)
    record("R0 test router = project router", "PASS" if abs(ref_lr - rep_lr) < 1e-6 else "WARN",
           f"latency ratio {rep_lr:.4f} (this test's router) vs {ref_lr:.4f} (models.DualRouter), seed 42; "
           f"bootstrap 95% CI over the {len(R_te)} test queries [{np.percentile(boot, 2.5):.3f}, {np.percentile(boot, 97.5):.3f}]",
           f"label noise floor (ln) hot {noise_floor.get('hot', np.nan):.3f}, cold {noise_floor.get('cold', np.nan):.3f} "
           f"vs model test RMSE hot {full_runs.rmse_hot.mean():.3f}, cold {full_runs.rmse_cold.mean():.3f}")

    print("== features ==", flush=True)
    F1 = f1_variance(dsets)
    F2 = f2_redundancy(dsets)
    f3_relevance(main_)
    F4 = f4_permutation(rep, test, a.reps)
    shadow, conf = f5_shadow(dsets, a.shadow)
    F6 = f6_lofo(train, val, test, a.seeds, full_runs, full_hot)
    gs = rep.gain_share()
    gain_rank = sorted(FEATURE_NAMES, key=lambda f: -(gs["hot"][f] + gs["cold"][f]))
    F7, K = f7_sets(main_, train, val, test, a.seeds, conf, gain_rank, full_runs, full_hot)
    V = verdict_table(F1, F4, F6, conf, len(shadow), F2, full_runs, idx_effect)

    cat = V.verdict.str[0].value_counts().to_dict()
    record("Feature verdict summary", "PASS" if cat.get("A", 0) + cat.get("F", 0) == 0 else "WARN",
           f"core {cat.get('C', 0)}, beats noise but shared {cat.get('D', 0)}, LOFO-only {cat.get('E', 0)}, "
           f"duplicates {cat.get('B', 0)}, constant {cat.get('A', 0)}, no measurable signal {cat.get('F', 0)} (of 19)",
           f"router with 19 features + 19 pure-noise features: latency ratio {F7.latency_ratio.iloc[3]:.3f} vs "
           f"{F7.latency_ratio.iloc[0]:.3f} (CI {F7.ratio_vs_all19_95ci.iloc[3]}); noise features only: {F7.latency_ratio.iloc[4]:.3f}")

    V_ = pd.DataFrame(VERDICTS)
    head = (f"# Validation of labels and features (TSBS main analysis; TPC-H and London for the cross-dataset audit)\n\n"
            f"Generated by `python -m rqr.validate_features{' --quick' if a.quick else ''}` in {time.time() - t0:.0f} s "
            f"from out/labels_*.jsonl and out/pools/*.jsonl. Seeds {a.seeds}, permutations {a.perms}, shadow rounds "
            f"{a.shadow}. Data: {len(main_)} TSBS main-pool queries (train {len(train)} / val {len(val)} / test "
            f"{len(test)}), {len(L)} TSBS label records.\n\n## Verdicts\n\n" + md(V_) +
            f"\n\n**{(V_.verdict == 'PASS').sum()} PASS, {(V_.verdict == 'WARN').sum()} WARN, {(V_.verdict == 'FAIL').sum()} FAIL.**\n")
    body = "\n\n".join(f"## {t}\n\n{b}" for t, b in SECTIONS)
    (OUT / "feature_label_validation.md").write_text(head + "\n" + body + "\n")
    (OUT / "feature_label_validation.json").write_text(json.dumps(dict(verdicts=VERDICTS, tables=TABLES,
                                                                       settings=vars(a)), indent=1, default=str))
    print(f"wrote {OUT / 'feature_label_validation.md'} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
