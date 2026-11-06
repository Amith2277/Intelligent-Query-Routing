"""All routing experiments (spec Sections 6-7): steady state, leave-one-shape-out, cross-dataset
transfer, London entity holdout, router overhead.

    python -m rqr.evaluate --seeds 5            # writes out/results.json and out/results.md
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from rqr.common import OUT, get_context, open_cold
from rqr.data import load_dataset, routable
from rqr.features import extract_features
from rqr.models import (DualRouter, default_variant, select_variant, b_always_cold, b_bandit, b_classifier, b_mlp, b_planner_cost, b_ridge,
                    b_rows_threshold, b_shape_rule, b_static_recency, b_structure_lookup, bypass_to_hot,
                    is_point_lookup, paired_bootstrap, point_mask, qerror, route_metrics, tier_xy)
from rqr.splits import entity_holdout, leave_one_shape_out


def md(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(rows)


def frames(df):
    main = df[df.pool == "main"]
    return main[main.split == "train"], main[main.split == "val"], main[main.split == "test"]


def all_policies(train, val, R_te, router, seed):
    """name -> to_hot array on R_te."""
    Rtv = routable(pd.concat([train, val]))
    pol = {
        "router (dual LightGBM)": router.to_hot(R_te),
        "router + point-lookup bypass": bypass_to_hot(router, R_te),
        "static recency rule": b_static_recency(R_te),
        "always cold": b_always_cold(R_te),
        "rows-threshold rule": b_rows_threshold(Rtv, R_te),
        "shape rule (agg without bucket -> cold)": b_shape_rule(R_te),
        "structure lookup (tuned on train+val)": b_structure_lookup(Rtv, R_te),
        "ridge (dual)": b_ridge(train, val, R_te),
        "direct classifier": b_classifier(routable(train), routable(val), R_te, seed),
        "NN regressor (Neo-style, plan-free)": b_mlp(train, val, R_te, seed),
        "LinUCB bandit (Bao-style)": b_bandit(routable(train), routable(val), R_te, seed),
    }
    pc = b_planner_cost(Rtv, R_te)
    if pc is not None:
        pol["planner-cost rule"] = pc
    return pol


# what each policy has to compute per query before it can decide
COST_CLASS = {
    "static recency rule": "none", "always cold": "none",
    "rows-threshold rule": "features", "shape rule (agg without bucket -> cold)": "features",
    "structure lookup (tuned on train+val)": "features", "planner-cost rule": "explain",
    "router + point-lookup bypass": "bypass",
}   # every other policy: features + model prediction


def decision_overhead(R, ctx, router, reps=3) -> dict:
    """Per-query decision time (ms) on R, median of `reps` runs: feature extraction alone, and
    features + both regressor predictions. The prediction time of the other learned baselines is
    approximated by the router's (parsing dominates both). `bypass` = the text check alone for
    point lookups, the text check + features + predictions for the rest."""
    feat, full, fast = [], [], []
    names = router.hot.feature_name()
    for q in R.sql_pg:
        tf, tm, tq = [], [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            is_point_lookup(q)
            tq.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            f = extract_features(q, ctx)
            t1 = time.perf_counter()
            x = np.array([[float(f[k]) for k in names]])
            router.hot.predict(x, num_threads=1)
            router.cold.predict(x, num_threads=1)
            t2 = time.perf_counter()
            tf.append((t1 - t0) * 1000)
            tm.append((t2 - t0) * 1000)
        feat.append(np.median(tf))
        full.append(np.median(tm))
        fast.append(np.median(tq))
    explain = R.explain_ms.to_numpy(float) if "explain_ms" in R else np.full(len(R), np.nan)
    fast, full = np.array(fast), np.array(full)
    return dict(none=np.zeros(len(R)), features=np.array(feat), model=full,
                explain=np.nan_to_num(explain, nan=0.0), bypass=np.where(point_mask(R), fast, fast + full))


def charged(R, pol, oh) -> tuple[pd.DataFrame, dict]:
    """Seed-0 policies re-scored with their decision overhead, overall and per query class."""
    rows, per_policy = [], {}
    classes = sorted(R.qclass.dropna().unique()) if "qclass" in R else []
    for name, th in pol.items():
        o = oh[COST_CLASS.get(name, "model")]
        per_policy[name] = o
        m0, m1 = route_metrics(R, th), route_metrics(R, th, o)
        row = dict(policy=name, overhead=COST_CLASS.get(name, "features+model"),
                   median_oh_ms=float(np.median(o)), ratio_free=m0["latency_ratio"], ratio_charged=m1["latency_ratio"],
                   p50_charged_ms=m1["p50_ms"])
        for c in classes:
            k = (R.qclass == c).to_numpy()
            row[f"ratio_charged_{c}"] = route_metrics(R[k], np.asarray(th)[k], o[k])["latency_ratio"]
        rows.append(row)
    return pd.DataFrame(rows), per_policy


# ----------------------------------------------------------------------------
def steady_state(df, seeds, ctx=None):
    train, val, test = frames(df)
    R_te = routable(test)
    per_seed = {}
    qerrs = []
    for s in range(seeds):
        router = DualRouter.fit(train, val, seed=42 + s)
        router.tune_delta(routable(val))
        for name, th in all_policies(train, val, R_te, router, s).items():
            per_seed.setdefault(name, []).append(route_metrics(R_te, th))
        if default_variant() != "gbm":
            plain = DualRouter.fit(train, val, seed=42 + s, variant="gbm")
            plain.tune_delta(routable(val))
            per_seed.setdefault("router: plain LightGBM (ablation)", []).append(route_metrics(R_te, plain.to_hot(R_te)))
        ph, pc = router.predict(R_te)
        qerrs.append({"hot": qerror(ph, R_te.y_hot, R_te.cens_hot), "cold": qerror(pc, R_te.y_cold, R_te.cens_cold)})
        if s == 0:
            pol0 = all_policies(train, val, R_te, router, s)
            router0 = router
    rows = []
    for name, ms in per_seed.items():
        row = {"policy": name}
        for k in ("latency_ratio", "acc_strict", "acc_band10", "p95_ms", "p99_ms", "costly_misroutes"):
            v = np.array([m[k] for m in ms])
            row[k] = f"{v.mean():.3f} ± {v.std():.3f}" if k not in ("p95_ms", "p99_ms") else f"{v.mean():.1f} ± {v.std():.1f}"
        rows.append(row)
    rows.append({"policy": "oracle", "latency_ratio": "1.000", "acc_strict": "1.000", "acc_band10": "1.000",
                 "p95_ms": f"{np.percentile(np.minimum(R_te.y_hot, R_te.y_cold), 95):.1f}",
                 "p99_ms": f"{np.percentile(np.minimum(R_te.y_hot, R_te.y_cold), 99):.1f}", "costly_misroutes": "0.000"})
    boot = {}
    for name, th in pol0.items():
        if name.startswith("router"):
            continue
        m, lo, hi = paired_bootstrap(R_te, pol0["router (dual LightGBM)"], th)
        verdict = "router better" if hi < 0 else ("router worse" if lo > 0 else "no significant difference")
        boot[name] = dict(diff=m, lo=lo, hi=hi, verdict=verdict)
    vs_static = {}
    for name, th in pol0.items():
        if name == "static recency rule":
            continue
        m, lo, hi = paired_bootstrap(R_te, th, pol0["static recency rule"])
        vs_static[name] = dict(diff=m, lo=lo, hi=hi,
                               verdict="better than static" if hi < 0 else ("worse than static" if lo > 0 else "no significant difference"))
    oh_table, boot_oh = None, {}
    if ctx is not None:
        oh_table, oh_of = charged(R_te, pol0, decision_overhead(R_te, ctx, router0))
        r_name = "router (dual LightGBM)"
        for name, th in pol0.items():
            if name == r_name:
                continue
            m, lo, hi = paired_bootstrap(R_te, pol0[r_name], th, oh_a=oh_of[r_name], oh_b=oh_of[name])
            verdict = "router better" if hi < 0 else ("router worse" if lo > 0 else "no significant difference")
            boot_oh[name] = dict(diff=m, lo=lo, hi=hi, verdict=verdict)
    qe ={t: {k: float(np.mean([q[t][k] for q in qerrs])) for k in ("q50", "q90")} for t in ("hot", "cold")}
    return dict(table=pd.DataFrame(rows), bootstrap=boot, vs_static=vs_static, qerror=qe, n_test=len(R_te),
                overhead_table=oh_table, bootstrap_charged=boot_oh,
                n_test_all=len(test), n_ineligible=int((~test.eligible).sum()),
                censored=dict(hot=int(df.cens_hot.fillna(False).sum()), cold=int(df.cens_cold.fillna(False).sum())),
                high_variance=dict(hot=int(df.get("hv_hot", pd.Series(dtype=bool)).fillna(False).sum()),
                                   cold=int(df.get("hv_cold", pd.Series(dtype=bool)).fillna(False).sum())),
                router_seed0=pol0["router (dual LightGBM)"],
                point_check=dict(n_point=int(point_mask(R_te).sum()),
                                 agrees_with_features=float((point_mask(R_te) == (R_te.has_aggregation == 0)).mean())))


def loso(df):
    main = df[df.pool == "main"].reset_index(drop=True)
    rows = []
    for shape, tr, va, te in leave_one_shape_out(main):
        train, val, test = main.loc[tr], main.loc[va], main.loc[te]
        R = routable(test)
        if len(R) < 5:
            continue
        router = DualRouter.fit(train, val)
        router.tune_delta(routable(val))
        th = router.to_hot(R)
        rows.append(dict(held_out_shape=shape, n=len(R),
                         router=route_metrics(R, th)["latency_ratio"],
                         router_bypass=route_metrics(R, th | point_mask(R))["latency_ratio"],
                         static=route_metrics(R, b_static_recency(R))["latency_ratio"],
                         shape_rule=route_metrics(R, b_shape_rule(R))["latency_ratio"],
                         rows_rule=route_metrics(R, b_rows_threshold(routable(pd.concat([train, val])), R))["latency_ratio"],
                         always_cold=route_metrics(R, b_always_cold(R))["latency_ratio"]))
    t = pd.DataFrame(rows)
    return t


def transfer(tsbs, target, name, ks=(25, 50, 100), seed=0):
    t_tr, t_va, _ = frames(tsbs)
    g_tr, g_va, g_te = frames(target)
    R = routable(g_te)
    if len(R) < 10:
        return None
    base = DualRouter.fit(t_tr, t_va)
    base.tune_delta(routable(t_va))
    Rtv = routable(pd.concat([t_tr, t_va]))
    rows = []

    def add(label, th):
        m = route_metrics(R, th)
        rows.append(dict(setting=label, latency_ratio=m["latency_ratio"], acc_band10=m["acc_band10"],
                         costly_misroutes=m["costly_misroutes"], hot_share=m["hot_share"]))
    add("zero-shot router (trained on TSBS)", base.to_hot(R))
    add("zero-shot router + point-lookup bypass", bypass_to_hot(base, R))
    add("static recency rule", b_static_recency(R))
    add("always cold", b_always_cold(R))
    add("shape rule (agg without bucket -> cold, untuned)", b_shape_rule(R))
    add("rows-threshold rule (tuned on TSBS)", b_rows_threshold(Rtv, R))
    pc = b_planner_cost(Rtv, R)
    if pc is not None:
        add("planner-cost rule (tuned on TSBS)", pc)
    rng = np.random.default_rng(seed)
    pool = g_tr.index.to_numpy()
    for k in ks:
        pick = target.loc[rng.choice(pool, size=min(k, len(pool)), replace=False)]
        r = DualRouter.fit(pd.concat([t_tr, pick]), t_va)
        r.tune_delta(routable(t_va))
        add(f"few-shot router (+{k} labeled {name} queries)", r.to_hot(R))
    ind = DualRouter.fit(g_tr, g_va)
    ind.tune_delta(routable(g_va))
    add(f"in-domain router (trained on {name})", ind.to_hot(R))
    add("in-domain router + point-lookup bypass", bypass_to_hot(ind, R))
    t = pd.DataFrame(rows)
    return dict(table=t, n_test=len(R))


def entity_holdout_eval(london, meters, seed=42):
    main = london[london.pool == "main"].reset_index(drop=True)
    roles, held = entity_holdout(main, meters, frac=0.2, seed=seed)
    main["role"] = roles
    train = main[(main.role == "seen") & (main.split == "train")]
    val = main[(main.role == "seen") & (main.split == "val")]
    test = main[main.role == "heldout"]
    R = routable(test)
    if len(R) < 10 or len(routable(train)) < 20:
        return None
    router = DualRouter.fit(train, val)
    router.tune_delta(routable(val))
    rows = [dict(policy="router (trained on seen meters)", **{k: v for k, v in route_metrics(R, router.to_hot(R)).items() if k in ("latency_ratio", "acc_band10", "costly_misroutes")}),
            dict(policy="static recency rule", **{k: v for k, v in route_metrics(R, b_static_recency(R)).items() if k in ("latency_ratio", "acc_band10", "costly_misroutes")}),
            dict(policy="rows-threshold rule", **{k: v for k, v in route_metrics(R, b_rows_threshold(routable(pd.concat([train, val])), R)).items() if k in ("latency_ratio", "acc_band10", "costly_misroutes")})]
    return dict(table=pd.DataFrame(rows), n_test=len(R), n_heldout_meters=len(held),
                n_train=len(routable(train)))


def overhead(df, ctx, router, n=500):
    test = df[(df.pool == "main") & (df.split == "test")].head(n)
    sqls = test.sql_pg.tolist()
    ts = []
    for q in sqls:
        t0 = time.perf_counter()
        f = extract_features(q, ctx)
        x = np.array([[float(f[k]) for k in router.hot.feature_name()]])
        router.hot.predict(x, num_threads=1)
        router.cold.predict(x, num_threads=1)
        ts.append((time.perf_counter() - t0) * 1000)
    cache, tc = {}, []
    for q in sqls:                       # first pass fills the cache, second pass is measured
        f = extract_features(q, ctx)
        cache[q] = np.array([[float(f[k]) for k in router.hot.feature_name()]])
    for q in sqls:
        t0 = time.perf_counter()
        x = cache[q]
        router.hot.predict(x, num_threads=1)
        router.cold.predict(x, num_threads=1)
        tc.append((time.perf_counter() - t0) * 1000)
    pct = lambda v: dict(p50=float(np.percentile(v, 50)), p99=float(np.percentile(v, 99)))
    return dict(uncached_ms=pct(ts), cached_ms=pct(tc), n=len(sqls))


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    res, out = {}, []
    tsbs = load_dataset("tsbs")
    info = tsbs.attrs["label_info"]
    out.append(f"# Routing results\n\nTSBS label info: {json.dumps(info)}\n")

    tr0, va0, _ = frames(tsbs)
    best, cvt = select_variant(tr0, va0)
    (OUT / "router_variant.json").write_text(json.dumps({"variant": best, "cv": cvt.to_dict("records")}, default=float))
    out.append("## 0. Regressor variant (5-fold CV on train+val only; the test split is not used)\n")
    out.append(md(cvt))
    out.append(f"\nChosen: **{best}** (gbm = LightGBM as specified; lin = ridge baseline + LightGBM residual; "
               f"+w = samples weighted by sqrt(latency)). Used for every router below and in drift.py.\n")

    ctx = get_context("tsbs")
    ss = steady_state(tsbs, a.seeds, ctx)
    res["steady"] = dict(bootstrap=ss["bootstrap"], qerror=ss["qerror"], n_test=ss["n_test"], censored=ss["censored"],
                         overhead_charged=ss["overhead_table"].to_dict("records"), bootstrap_charged=ss["bootstrap_charged"],
                         table=ss["table"].to_dict("records"), vs_static=ss["vs_static"])
    out.append(f"## 1. TSBS steady state (test split, {ss['n_test']} routable queries; {ss['n_ineligible']} of {ss['n_test_all']} "
               f"test queries are ineligible and go to cold by rule)\n\nMean ± sd over {a.seeds} seeds. latency_ratio = total chosen latency / oracle.\n")
    out.append(md(ss["table"]))
    out.append("\nPaired bootstrap (1,000 resamples), router minus baseline in latency_ratio (seed 0); negative favours the router:\n")
    out.append(md(pd.DataFrame([dict(baseline=k, **v) for k, v in ss["bootstrap"].items()])))
    out.append("\nEach policy vs the static recency rule (paired bootstrap, seed 0; negative = lower latency than static):\n")
    out.append(md(pd.DataFrame([dict(policy=k, **v) for k, v in ss["vs_static"].items()])))
    out.append(f"\nRegressor q-error (median / p90, censored excluded): hot {ss['qerror']['hot']['q50']:.2f} / {ss['qerror']['hot']['q90']:.2f}, "
               f"cold {ss['qerror']['cold']['q50']:.2f} / {ss['qerror']['cold']['q90']:.2f}. "
               f"Censored labels (all pools): {ss['censored']}; high-variance labels: {ss['high_variance']}.\n")
    pt = ss["point_check"]
    out.append(f"Point-lookup bypass: the text check (no GROUP BY, no aggregate call) marks {pt['n_point']} of {ss['n_test']} "
               f"test queries as point lookups and agrees with the parsed has_aggregation feature on {pt['agrees_with_features']:.1%}.\n")
    out.append("### 1b. With decision overhead charged (seed 0)\n\nEach policy pays, per query, what it must compute before "
               "deciding: nothing (static, always cold), feature extraction (rule baselines), EXPLAIN time (planner-cost rule), "
               "or features + prediction (learned policies; the router's prediction time stands in for the others). "
               "The point-lookup bypass pays the text check, plus features and prediction only on queries it does not send "
               "straight to hot. The oracle pays nothing. Per-class columns split point lookups from scans.\n")
    out.append(md(ss["overhead_table"]))
    out.append("\nPaired bootstrap with overhead charged to both sides, router minus baseline:\n")
    out.append(md(pd.DataFrame([dict(baseline=k, **v) for k, v in ss["bootstrap_charged"].items()])))

    lo = loso(tsbs)
    res["loso"] = lo.to_dict("records")
    out.append("## 2. Leave-one-shape-out (TSBS)\n")
    out.append(md(lo))

    train, val, _ = frames(tsbs)
    r0 = DualRouter.fit(train, val)
    oh = overhead(tsbs, ctx, r0)
    res["overhead"] = oh
    out.append(f"\n## 3. Router overhead (parse + features + 2 predictions, {oh['n']} test queries)\n\n"
               f"Uncached p50 {oh['uncached_ms']['p50']:.3f} ms, p99 {oh['uncached_ms']['p99']:.3f} ms. "
               f"Cached p50 {oh['cached_ms']['p50']:.3f} ms, p99 {oh['cached_ms']['p99']:.3f} ms.\n")

    for ds in ("tpch", "london"):
        lp = OUT / f"labels_{ds}.jsonl"
        if not lp.exists() or lp.stat().st_size == 0:
            out.append(f"\n## Transfer to {ds}: skipped (labels_missing: run scripts/04_labels.sh to the end)\n")
            continue
        try:
            tgt = load_dataset(ds, pools=("main",))
        except Exception as e:
            out.append(f"\n## Transfer to {ds}: skipped ({e})\n")
            continue
        tr = transfer(tsbs, tgt, ds)
        if tr is None:
            out.append(f"\n## Transfer to {ds}: too few routable test queries\n")
            continue
        res[f"transfer_{ds}"] = tr["table"].to_dict("records")
        out.append(f"\n## 4. Transfer TSBS -> {ds} ({tr['n_test']} routable test queries)\n")
        out.append(md(tr["table"]))
        if ds == "london":
            meters = [r[0] for r in open_cold().execute("SELECT meter_id FROM meter_info ORDER BY 1").fetchall()]
            eh = entity_holdout_eval(tgt, meters)
            if eh:
                res["london_entity_holdout"] = eh["table"].to_dict("records")
                out.append(f"\n## 5. London entity holdout ({eh['n_heldout_meters']} held-out meters, {eh['n_test']} test queries, "
                           f"{eh['n_train']} training queries on seen meters)\n")
                out.append(md(eh["table"]))
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "results.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
