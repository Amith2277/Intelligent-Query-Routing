"""Validation of the generated query workload: is it AUTHENTIC (grounded in the dataset) and is it
USEFUL for the learned router? Runs on the pools and labels you already have; executes no labeling.

    python -m rqr.validate_queries                       # TSBS (main + burst + recov)
    python -m rqr.validate_queries --dataset london
    python -m rqr.validate_queries --dataset tpch
    python -m rqr.validate_queries --all                 # all three, one report each

Writes out/query_validation_<dataset>.md and .json. Every test prints PASS / WARN / FAIL / SKIP
with the number behind the verdict.

Part A, authenticity:  A1 schema grounding, A2 value grounding, A3 executes on both engines,
  A4 same answer on both engines, A5 non-empty answers, A6 recency and coverage profile,
  A7 feature estimates vs exact row counts on the real data.
Part B, usefulness for the AI:  B1 diversity, B2 split leakage, B3 label quality,
  B4 the routing decision is non-trivial, B5 learnability (permutation test),
  B6 which features carry the signal, B7 learning curve, B8 distribution checks (train/test and drift).
"""
from __future__ import annotations

import argparse
import json
import math
import threading
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sqlglot
from scipy import stats
from sqlglot import exp

from rqr.common import OUT, POOLS, SPEC, get_context, open_cold
from rqr.data import X_of, load_dataset, read_jsonl, routable
from rqr.features import FEATURE_NAMES

UTC = timezone.utc
RESULTS: list[dict] = []


def record(test, verdict, metric, detail=""):
    RESULTS.append(dict(test=test, verdict=verdict, metric=metric, detail=detail))
    print(f"[{verdict:4}] {test}: {metric}" + (f"  ({detail})" if detail else ""), flush=True)


def _dt(s) -> datetime:
    d = datetime.fromisoformat(str(s))
    return d.replace(tzinfo=UTC) if d.tzinfo is None else d.astimezone(UTC)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


# =============================================================================
# Part A: authenticity
# =============================================================================
def catalog(cold) -> dict[str, set[str]]:
    views = [r[0] for r in cold.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()]
    return {v: {r[0].lower() for r in cold.execute(f"DESCRIBE {v}").fetchall()} for v in views}


def a1_schema(P, cold):
    """Every table and column a query names exists in the real dataset schema."""
    cat = catalog(cold)
    all_cols = set().union(*cat.values()) if cat else set()
    bad, n = [], 0
    for r in P.itertuples():
        for sql, dia in ((r.sql_pg, "postgres"), (r.sql_duck, "duckdb")):
            n += 1
            try:
                ast = sqlglot.parse_one(sql, read=dia)
            except Exception as e:
                bad.append((r.qid, f"parse error {e!r}"[:80]))
                continue
            tables = {t.name.lower() for t in ast.find_all(exp.Table)}
            aliases = {a.alias.lower() for a in ast.find_all(exp.Alias)}
            missing_t = tables - set(cat)
            cols = {c.name.lower() for c in ast.find_all(exp.Column)} - aliases
            missing_c = {c for c in cols if c not in all_cols}
            if missing_t or missing_c:
                bad.append((r.qid, f"unknown tables {sorted(missing_t)} columns {sorted(missing_c)}"))
    ok = 1 - len(bad) / max(n, 1)
    record("A1 schema grounding", "PASS" if not bad else "FAIL",
           f"{ok:.1%} of {n} SQL strings parse and name only real tables/columns",
           "; ".join(f"{q}: {m}" for q, m in bad[:3]))


def entity_universe(ds, cold) -> set[str]:
    if ds == "tsbs":
        return {str(r[0]) for r in cold.execute("SELECT DISTINCT hostname FROM tags").fetchall()}
    if ds == "london":
        return {str(r[0]) for r in cold.execute("SELECT meter_id FROM meter_info").fetchall()}
    return {str(r[0]) for r in cold.execute("SELECT c_custkey FROM customer").fetchall()}


def a2_values(P, ctx, ds, cold):
    """Every entity value and time bound in a query exists in / lies inside the real data."""
    universe = entity_universe(ds, cold)
    ent_total = ent_bad = 0
    for ents in P.entities:
        for e in (ents or []):
            ent_total += 1
            ent_bad += str(e) not in universe
    lo = P.lo.map(_dt)
    hi = P.hi.map(_dt)
    tol = pd.Timedelta(seconds=1)
    t_bad = int(((lo < ctx.data_start - tol) | (hi > ctx.simulated_now + tol) | (lo >= hi)).sum())
    v = "PASS" if ent_bad == 0 and t_bad == 0 else "FAIL"
    record("A2 value grounding", v,
           f"{ent_total - ent_bad}/{ent_total} entity literals exist in the data; "
           f"{len(P) - t_bad}/{len(P)} time windows lie inside [{ctx.data_start:%Y-%m-%d}, {ctx.simulated_now:%Y-%m-%d}]",
           f"{len(universe)} distinct entities in the dataset")
    # how much of the entity population and of the history the workload touches
    touched = {str(e) for ents in P.entities for e in (ents or [])}
    days_total = (ctx.simulated_now - ctx.data_start).days + 1
    days_hit = set()
    for a, b in zip(lo, hi):
        d = a.normalize()
        while d <= b and len(days_hit) < days_total * 2:
            days_hit.add(d.date())
            d += pd.Timedelta(days=1)
    record("A2b population coverage", "PASS" if len(touched) >= 0.5 * len(universe) else "WARN",
           f"queries filter on {len(touched)}/{len(universe)} entities and touch {len(days_hit)}/{days_total} days of history")


def a3_a4_a5(P, L):
    """Executes on both engines, same answer on both, non-empty answers."""
    if L.empty:
        for t in ("A3 executes on both engines", "A4 same answer on both engines", "A5 non-empty answers"):
            record(t, "SKIP", "no labels yet")
        return
    base = L[(L.qid != "canary") & (L.index_config == "base") & L.qid.isin(P.qid)]
    fails = base.groupby("tier").status.apply(lambda s: (s == "FAILED").mean()).to_dict()
    cens = base.groupby("tier").status.apply(lambda s: (s == "CENSORED_TIMEOUT").mean()).to_dict()
    n_f = int((base.status == "FAILED").sum())
    record("A3 executes on both engines", "PASS" if n_f == 0 else ("WARN" if n_f / max(len(base), 1) < 0.01 else "FAIL"),
           f"{len(base)} executions; failure rate " + ", ".join(f"{k} {v:.2%}" for k, v in fails.items()),
           "timeout (censored) rate " + ", ".join(f"{k} {v:.1%}" for k, v in cens.items()))

    from rqr.harness import fingerprints_match
    fp = base.dropna(subset=["fingerprint"]).drop_duplicates(["qid", "tier"], keep="last") \
             .pivot(index="qid", columns="tier", values="fingerprint")
    if {"hot", "cold"} <= set(fp.columns):
        both = fp.dropna()
        agree = sum(fingerprints_match(a, b) for a, b in zip(both.hot, both.cold))
        rate = agree / max(len(both), 1)
        record("A4 same answer on both engines", "PASS" if rate >= 0.99 else ("WARN" if rate >= 0.95 else "FAIL"),
               f"{agree}/{len(both)} queries return identical results on PostgreSQL and DuckDB ({rate:.1%})",
               "row count, every key/timestamp/text cell, and float column sums within 1e-6")
    else:
        record("A4 same answer on both engines", "SKIP", "no query labeled on both tiers yet")

    cold_fp = base[base.tier == "cold"].dropna(subset=["fingerprint"]).drop_duplicates("qid", keep="last")
    cold_fp = cold_fp.assign(n_rows=cold_fp.fingerprint.str.split(":").str[0].astype(int))
    m = cold_fp.merge(P[["qid", "shape_id"]], on="qid")
    per = m.groupby("shape_id").n_rows.agg(nonempty=lambda s: (s > 0).mean(), median_rows="median").reset_index()
    worst = per.nonempty.min() if len(per) else np.nan
    record("A5 non-empty answers", "PASS" if worst >= 0.8 else "WARN",
           f"{(m.n_rows > 0).mean():.1%} of {len(m)} queries return rows; lowest shape {worst:.0%}",
           "a query that never finds data would not be realistic")
    return per


def a6_profile(P, ctx):
    """Recency and coverage profile of the workload (the access pattern of observability dashboards)."""
    end_age = P.window_end_age_hours
    span = P.time_range_span_hours
    hot_days = (ctx.simulated_now - ctx.hot_min_time).total_seconds() / 86400 if ctx.hot_min_time else np.nan
    m = P[P.pool == "main"] if "pool" in P else P
    within_day = float((m.window_end_age_hours <= 24).mean())
    record("A6 recency profile", "PASS" if within_day >= 0.5 and m.eligible.mean() < 1.0 else "WARN",
           f"main pool: {within_day:.0%} of windows end within 24 h of 'now', median end age {m.window_end_age_hours.median():.1f} h; "
           f"{m.eligible.mean():.0%} fit the {hot_days:.0f}-day hot window",
           f"window span: median {span.median():.2f} h, p10 {span.quantile(.1):.2f} h, p90 {span.quantile(.9):.1f} h")
    return dict(end_age_q=end_age.quantile([.1, .25, .5, .75, .9]).round(2).to_dict(),
                span_q=span.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())


def _count_sql(sql_duck):
    ast = sqlglot.parse_one(sql_duck, read="duckdb")
    sel = ast if isinstance(ast, exp.Select) else ast.find(exp.Select)
    q = sel.copy()
    q.set("expressions", [exp.Count(this=exp.Star())])
    for k in ("group", "order", "limit", "having", "distinct"):
        q.set(k, None)
    return q.sql(dialect="duckdb")


def a7_estimates(P, cold, sample, seed=0, timeout_s=20.0):
    """The extractor's row estimate (from the SQL text alone) vs the exact number of rows the query's
    filter selects in the real data. High rank correlation = features describe the data, not just the text."""
    S = P.sample(min(sample, len(P)), random_state=seed)
    est, act = [], []
    for r in S.itertuples():
        try:
            q = _count_sql(r.sql_duck)
        except Exception:
            continue
        t = threading.Timer(timeout_s, cold.interrupt)
        t.start()
        try:
            n = cold.execute(q).fetchone()[0]
        except Exception:
            continue
        finally:
            t.cancel()
        est.append(math.expm1(r.log_est_rows_scanned))
        act.append(n)
    if len(est) < 10:
        record("A7 estimates vs exact counts", "SKIP", f"only {len(est)} count queries ran")
        return None
    est, act = np.array(est), np.array(act, float)
    rho = stats.spearmanr(est, act).statistic
    q = np.exp(np.abs(np.log1p(est) - np.log1p(act)))
    record("A7 estimates vs exact counts", "PASS" if rho >= 0.7 else ("WARN" if rho >= 0.4 else "FAIL"),
           f"Spearman rho {rho:.2f} between estimated and exact filtered rows on {len(est)} queries",
           f"q-error median {np.median(q):.1f}x, p90 {np.percentile(q, 90):.1f}x (the estimate ignores data skew by design)")
    return dict(rho=float(rho), n=len(est), q50=float(np.median(q)), q90=float(np.percentile(q, 90)))


# =============================================================================
# Part B: usefulness for the AI
# =============================================================================
def b1_diversity(P):
    m = P[P.pool == "main"]
    n = len(m)
    cnt = Counter(m.shape_id)
    H = -sum((c / n) * math.log(c / n) for c in cnt.values()) / math.log(len(cnt)) if len(cnt) > 1 else 0
    tmpl = m.template_hash.nunique()
    num = [f for f in FEATURE_NAMES if m[f].nunique() > 1]
    ranges = {f: (float(m[f].min()), float(m[f].max())) for f in ("time_range_span_hours", "entities_filtered", "log_est_rows_scanned")}
    record("B1 diversity", "PASS" if H >= 0.9 and m.sql_pg.nunique() == n else "WARN",
           f"{n} unique queries, {len(cnt)} shapes (balance {H:.2f}/1.00), {tmpl} distinct templates, "
           f"{len(num)}/{len(FEATURE_NAMES)} features vary",
           f"span {ranges['time_range_span_hours'][0]:.2f}-{ranges['time_range_span_hours'][1]:.0f} h, "
           f"entities {ranges['entities_filtered'][0]:.0f}-{ranges['entities_filtered'][1]:.0f}, "
           f"log rows {ranges['log_est_rows_scanned'][0]:.1f}-{ranges['log_est_rows_scanned'][1]:.1f}")


def b2_leakage(P):
    m = P[P.pool == "main"]
    tr, te = set(m[m.split == "train"].sql_pg), set(m[m.split == "test"].sql_pg)
    t_tr, t_te = set(m[m.split == "train"].template_hash), set(m[m.split == "test"].template_hash)
    record("B2 split leakage", "PASS" if not (tr & te) else "FAIL",
           f"{len(tr & te)} identical SQL strings shared by train and test",
           f"{len(t_te & t_tr)}/{len(t_te)} test templates also occur in train (expected: same shapes, new parameters; "
           f"leave-one-shape-out in evaluate.py covers unseen shapes)")


def b3_label_quality(L, P, info):
    base = L[(L.qid != "canary") & L.qid.isin(P.qid)]
    if base.empty:
        record("B3 label quality", "SKIP", "no labels yet")
        return
    ok = base[base.status.isin(["STABLE", "HIGH_VARIANCE"])]
    cv = ok.warm_ms.map(lambda w: np.std(w, ddof=1) / np.mean(w) if isinstance(w, list) and len(w) > 1 and np.mean(w) > 0 else np.nan)
    st = base.status.value_counts(normalize=True).to_dict()
    record("B3 label quality", "PASS" if st.get("STABLE", 0) >= 0.9 else "WARN",
           f"{st.get('STABLE', 0):.1%} STABLE, {st.get('HIGH_VARIANCE', 0):.1%} high variance, "
           f"{st.get('CENSORED_TIMEOUT', 0):.1%} censored; median run-to-run CV {np.nanmedian(cv):.1%}",
           f"labels dropped for thermal/background drift: {info.get('dropped_for_bad_epochs', 0)}")


def b4_nontrivial(R):
    if len(R) < 20:
        record("B4 non-trivial routing decision", "SKIP", f"{len(R)} routable queries")
        return
    lr = np.log(R.y_hot / R.y_cold)
    hot_win = float((lr < 0).mean())
    clear = float((np.abs(lr) > math.log(1.1)).mean())
    orc = np.minimum(R.y_hot, R.y_cold).sum()
    rec = dict(always_hot=R.y_hot.sum() / orc, always_cold=R.y_cold.sum() / orc)
    lat = np.minimum(R.y_hot, R.y_cold)
    decades = math.log10(lat.quantile(.95) / max(lat.quantile(.05), 1e-3))
    v = "PASS" if 0.05 <= hot_win <= 0.95 and min(rec.values()) > 1.05 else "WARN"
    record("B4 non-trivial routing decision", v,
           f"hot is faster for {hot_win:.0%} and cold for {1 - hot_win:.0%} of {len(R)} routable queries; "
           f"{clear:.0%} differ by >10%",
           f"best fixed tier costs {min(rec.values()):.2f}x the oracle (always hot {rec['always_hot']:.2f}x, always cold "
           f"{rec['always_cold']:.2f}x); latencies span {decades:.1f} orders of magnitude (p5-p95)")


def _cv_r2(X, y, seed=0, folds=5, rounds=300):
    from rqr.models import train_tier, MONO_HOT
    rng = np.random.default_rng(seed)
    f = rng.integers(0, folds, len(y))
    pred = np.zeros(len(y))
    for k in range(folds):
        tr, te = f != k, f == k
        m = train_tier(X[tr], y[tr], None, None, {}, seed, variant="gbm", rounds=rounds)
        pred[te] = m.predict(X[te])
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def b5_learnability(df, n_perm=19):
    """5-fold CV R^2 of LightGBM on ln(latency): real labels vs randomly permuted labels.
    If the queries carried no learnable signal, the two would be equal."""
    from rqr.models import tier_xy
    m = df[df.pool == "main"]
    rows = []
    for tier in ("hot", "cold"):
        X, y = tier_xy(m, tier, with_index=False)
        if len(y) < 50:
            continue
        real = _cv_r2(X, y)
        rng = np.random.default_rng(1)
        perm = [_cv_r2(X, rng.permutation(y), seed=i) for i in range(n_perm)]
        p = (1 + sum(pr >= real for pr in perm)) / (1 + n_perm)
        rows.append(dict(tier=tier, n=len(y), r2_real=real, r2_shuffled_mean=float(np.mean(perm)), p_value=p))
    if not rows:
        record("B5 learnability (permutation test)", "SKIP", "too few labels")
        return None
    T = pd.DataFrame(rows)
    v = "PASS" if (T.r2_real >= 0.6).all() and (T.r2_shuffled_mean < 0.1).all() else "WARN"
    record("B5 learnability (permutation test)", v,
           "; ".join(f"{r.tier}: CV R^2 {r.r2_real:.2f} vs {r.r2_shuffled_mean:.2f} with shuffled labels (p={r.p_value:.2f})" for r in T.itertuples()),
           f"p is limited to >= 1/{n_perm + 1} by the number of permutations")
    return T


def b6_features(df):
    """Which query properties carry the latency signal (rank correlation + LightGBM gain)."""
    from rqr.models import tier_xy, train_tier, MONO_HOT, MONO_COLD
    m = df[df.pool == "main"]
    out = pd.DataFrame(index=FEATURE_NAMES)
    for tier, mono in (("hot", MONO_HOT), ("cold", MONO_COLD)):
        X, y = tier_xy(m, tier, with_index=False)
        if len(y) < 50:
            continue
        out[f"spearman_{tier}"] = [stats.spearmanr(X[:, j], y).statistic if np.std(X[:, j]) > 0 else np.nan
                                   for j in range(X.shape[1])]
        b = train_tier(X, y, None, None, mono, 0, variant="gbm", rounds=300).booster
        g = b.feature_importance("gain")
        out[f"gain_share_{tier}"] = g / g.sum()
    R = routable(m)
    if len(R) >= 50:
        lr = np.log(R.y_hot / R.y_cold).to_numpy()
        Xr = X_of(R)
        out["spearman_hot_vs_cold_ratio"] = [stats.spearmanr(Xr[:, j], lr).statistic if np.std(Xr[:, j]) > 0 else np.nan
                                             for j in range(Xr.shape[1])]
    if out.shape[1] == 0:
        record("B6 informative features", "SKIP", "too few labels")
        return None
    out = out.reset_index(names="feature")
    key = "gain_share_cold" if "gain_share_cold" in out else out.columns[1]
    out = out.sort_values(key, ascending=False)
    top = out.head(3).feature.tolist()
    record("B6 informative features", "PASS", f"top features by LightGBM gain ({key.split('_')[-1]} tier): {', '.join(top)}",
           f"{int((out.filter(like='gain_share').max(axis=1) > 0.01).sum())}/{len(out)} features carry >1% of the gain in at least one tier")
    return out


def b7_learning_curve(df, fracs=(0.1, 0.25, 0.5, 1.0), seeds=3):
    from rqr.models import DualRouter, route_metrics
    m = df[df.pool == "main"]
    tr, va, te = m[m.split == "train"], m[m.split == "val"], routable(m[m.split == "test"])
    if len(te) < 20 or len(routable(tr)) < 40:
        record("B7 learning curve", "SKIP", "too few routable queries")
        return None
    rows = []
    for f in fracs:
        vals = []
        for s in range(seeds):
            sub = tr.sample(frac=f, random_state=s) if f < 1 else tr
            r = DualRouter.fit(sub, va, seed=42 + s)
            r.tune_delta(routable(va))
            vals.append(route_metrics(te, r.to_hot(te))["latency_ratio"])
        rows.append(dict(train_fraction=f, n_train=int(len(sub)), latency_ratio_mean=float(np.mean(vals)),
                         latency_ratio_sd=float(np.std(vals))))
    T = pd.DataFrame(rows)
    first, last = T.latency_ratio_mean.iloc[0], T.latency_ratio_mean.iloc[-1]
    record("B7 learning curve", "PASS" if last < first or last <= 1.01 else "WARN",
           f"router latency ratio {first:.3f} with {T.n_train.iloc[0]} training queries -> {last:.3f} with {T.n_train.iloc[-1]}",
           "a falling curve means more generated queries make a better router")
    return T


def _adv_auc(A, B, seed=0):
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    X = np.vstack([X_of(A), X_of(B)])
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=seed, verbose=-1, n_jobs=4)
    p = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def b8_distribution(P):
    """Adversarial validation: can a classifier tell two query sets apart from their features?
    train vs test should be indistinguishable (AUC ~ 0.5); steady vs incident burst should not."""
    m = P[P.pool == "main"]
    auc = _adv_auc(m[m.split == "train"], m[m.split == "test"])
    record("B8a train/test same distribution", "PASS" if auc <= 0.6 else "WARN",
           f"adversarial AUC {auc:.2f} (0.5 = indistinguishable)")
    out = dict(train_vs_test_auc=auc)
    b = P[P.pool == "burst"]
    if len(b) >= 30:
        auc2 = _adv_auc(m, b)
        ks_age = stats.ks_2samp(m.window_end_age_hours, b.window_end_age_hours)
        ks_span = stats.ks_2samp(m.time_range_span_hours, b.time_range_span_hours)
        sc = pd.crosstab(pd.concat([m.qclass, b.qclass]), np.r_[np.zeros(len(m)), np.ones(len(b))])
        chi = stats.chi2_contingency(sc)
        record("B8b incident drift is real", "PASS" if auc2 >= 0.7 else "WARN",
               f"steady vs burst adversarial AUC {auc2:.2f}; burst scan share {(b.qclass == 'scan').mean():.0%} vs {(m.qclass == 'scan').mean():.0%}",
               f"KS end-age D={ks_age.statistic:.2f} p={ks_age.pvalue:.1e}; KS span D={ks_span.statistic:.2f} p={ks_span.pvalue:.1e}; "
               f"chi-square point/scan mix p={chi.pvalue:.1e}")
        out.update(main_vs_burst_auc=auc2, ks_end_age=float(ks_age.statistic), ks_span=float(ks_span.statistic),
                   chi2_p=float(chi.pvalue))
    return out


# =============================================================================
TSBS_REFERENCE = pd.DataFrame([
    ("lastpoint", "lastpoint", "newest reading per host"),
    ("raw_window", "(raw scan used by dashboards / drill-down)", "raw rows in a window, bounded LIMIT"),
    ("high_cpu", "high-cpu-1, high-cpu-all", "rows where usage_user > threshold"),
    ("single_groupby", "single-groupby-1-1-1 ... 5-8-1", "max of k metrics per time bucket for k hosts"),
    ("double_groupby", "double-groupby-1 / 5 / all", "avg per (time bucket, host)"),
    ("groupby_orderby_limit", "groupby-orderby-limit", "latest N buckets of max(usage_user)"),
    ("topk_hosts", "cpu-max-all-* (ranked variant)", "hosts ranked by an aggregate"),
    ("region_rollup", "(join with tags, TSBS metadata table)", "aggregate per region via the tags dimension"),
], columns=["generator shape", "TSBS devops query type it mirrors", "what it asks"])


def run(ds, a):
    RESULTS.clear()
    ctx = get_context(ds)
    pools = ("main", "burst", "recov") if ds == "tsbs" else ("main",)
    pools = tuple(p for p in pools if (POOLS / f"{ds}_{p}.jsonl").exists())
    P = pd.concat([read_jsonl(POOLS / f"{ds}_{p}.jsonl").assign(pool=p) for p in pools], ignore_index=True)
    L = read_jsonl(OUT / f"labels_{ds}.jsonl")
    print(f"\n=== {ds}: {len(P)} queries in pools {pools}; {len(L)} label records ===")
    cold = open_cold()
    extra = {}

    a1_schema(P, cold)
    a2_values(P, ctx, ds, cold)
    shape_rows = a3_a4_a5(P, L)
    extra["profile"] = a6_profile(P, ctx)
    if not a.skip_counts:
        extra["estimates"] = a7_estimates(P, cold, a.count_sample)

    df = load_dataset(ds, pools=pools) if not L.empty else None
    b1_diversity(P)
    b2_leakage(P)
    if df is not None:
        b3_label_quality(L, P, df.attrs.get("label_info", {}))
        b4_nontrivial(routable(df[df.pool == "main"]))
        lt = b5_learnability(df)
        ft = b6_features(df)
        lc = b7_learning_curve(df)
    else:
        lt = ft = lc = None
        for t in ("B3 label quality", "B4 non-trivial routing decision", "B5 learnability (permutation test)",
                  "B6 informative features", "B7 learning curve"):
            record(t, "SKIP", "no labels yet")
    extra["distribution"] = b8_distribution(P)

    T = pd.DataFrame(RESULTS)
    md = [f"# Query workload validation: {ds}\n",
          f"{len(P)} generated queries (pools: {', '.join(pools)}), {int((L.qid != 'canary').sum()) if len(L) else 0} label records. "
          f"Data range {ctx.data_start:%Y-%m-%d %H:%M} to {ctx.simulated_now:%Y-%m-%d %H:%M} UTC.\n",
          "## Verdicts\n", md_table(T),
          f"\n**{(T.verdict == 'PASS').sum()} PASS, {(T.verdict == 'WARN').sum()} WARN, {(T.verdict == 'FAIL').sum()} FAIL, "
          f"{(T.verdict == 'SKIP').sum()} SKIP.**\n"]
    if ds == "tsbs":
        md += ["## Correspondence with the official TSBS devops queries\n", md_table(TSBS_REFERENCE)]
    if shape_rows is not None and len(shape_rows):
        md += ["\n## Non-empty answers per shape (cold tier)\n", md_table(shape_rows)]
    md += ["\n## Recency and span profile (quantiles, hours)\n",
           md_table(pd.DataFrame({"window_end_age_h": extra["profile"]["end_age_q"], "span_h": extra["profile"]["span_q"]})
                    .reset_index(names="quantile"))]
    if lt is not None:
        md += ["\n## Learnability: CV R^2 of ln(latency), real vs shuffled labels\n", md_table(lt)]
    if lc is not None:
        md += ["\n## Learning curve (test latency ratio vs training size)\n", md_table(lc)]
    if ft is not None:
        md += ["\n## Feature signal (Spearman rank correlation with ln latency; LightGBM gain share)\n", md_table(ft)]
    (OUT / f"query_validation_{ds}.md").write_text("\n".join(md))
    (OUT / f"query_validation_{ds}.json").write_text(json.dumps(
        dict(verdicts=RESULTS, extra=extra,
             learnability=None if lt is None else lt.to_dict("records"),
             learning_curve=None if lc is None else lc.to_dict("records"),
             features=None if ft is None else ft.to_dict("records")), indent=1, default=float))
    print(f"wrote {OUT / f'query_validation_{ds}.md'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tsbs", choices=["tsbs", "london", "tpch"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--count-sample", type=int, default=200, help="queries for the exact-count test A7")
    ap.add_argument("--skip-counts", action="store_true", help="skip A7 (it runs COUNT(*) queries on the cold tier)")
    a = ap.parse_args()
    for ds in (["tsbs", "london", "tpch"] if a.all else [a.dataset]):
        if not (POOLS / f"{ds}_main.jsonl").exists():
            print(f"skip {ds}: no pools")
            continue
        run(ds, a)


if __name__ == "__main__":
    main()
