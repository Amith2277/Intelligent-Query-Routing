"""Checks made for the project review of 11 November 2026. Read-only: nothing under out/ is written.

  e1  variant chosen inside each re-drawn split (no selection leak) vs the fixed gbm+w and plain gbm
  e2  total latency vs per-query accuracy on the fixed split; how much rests on the 10 heaviest queries
  e3  drift replay with bootstrap intervals over the query pools (advisor off)
  e4  router vs direct classifier with equal training data, over the re-drawn splits

    python -m rqr.review_checks            # all four (about 10 minutes)
    python -m rqr.review_checks e2 e3      # a subset

Results as run on 11 November are in the project folder: 03_Results/Project_Review_2026-11-11.md.
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from rqr.common import get_context
from rqr.data import load_dataset, routable
from rqr.drift import build_universe, load_costs, simulate, summarize
from rqr.evaluate import frames
from rqr.models import (MONO_COLD, MONO_HOT, DualRouter, b_classifier, b_planner_cost, b_static_recency,
                        b_structure_lookup, paired_bootstrap, point_mask, route_metrics, select_variant, tier_xy,
                        train_tier)
from rqr.robustness import fit_router, resplit, verdict

def main():
    which = set(sys.argv[1:]) or {"e1", "e2", "e3", "e4"}
    tsbs = load_dataset("tsbs")
    SEEDS = [1000 + i for i in range(10)]


    def wtl(v):
        return f"{v.count('win')}/{v.count('tie')}/{v.count('loss')}"


    if "e2" in which:
        print("\n== E2: how much the headline rests on a few heavy queries (fixed split)")
        tr, va, te = frames(tsbs)
        R = routable(te)
        r = fit_router(tr, va)
        Rtv = routable(pd.concat([tr, va]))
        pol = {"router": r.to_hot(R), "static": b_static_recency(R), "planner": b_planner_cost(Rtv, R),
               "point rule": point_mask(R), "structure": b_structure_lookup(Rtv, R),
               "classifier": b_classifier(routable(tr), routable(va), R, 0)}
        orc = np.minimum(R.y_hot, R.y_cold).to_numpy()
        heavy = np.argsort(-np.maximum(R.y_hot, R.y_cold).to_numpy())[:10]
        keep = np.ones(len(R), bool); keep[heavy] = False
        rows = []
        for n, th in pol.items():
            ch = np.where(th, R.y_hot, R.y_cold)
            rows.append(dict(policy=n, total_ratio=ch.sum() / orc.sum(), ratio_without_10_heaviest=ch[keep].sum() / orc[keep].sum(),
                             geo_mean_per_query=float(np.exp(np.mean(np.log(ch / orc)))), median_per_query=float(np.median(ch / orc)),
                             mean_regret_ms=float((ch - orc).mean()), median_regret_ms=float(np.median(ch - orc)),
                             wrong_tier=float((ch > orc + 1e-9).mean())))
        print(pd.DataFrame(rows).round(3).to_string(index=False))
        st = np.where(pol["static"], R.y_hot, R.y_cold) - orc
        print("static rule: share of its total regret from its 10 worst queries:", round(np.sort(st)[-10:].sum() / st.sum(), 3))
        rt = np.where(pol["router"], R.y_hot, R.y_cold) - orc
        print("router: share of its total regret from its 10 worst queries:", round(np.sort(rt)[-10:].sum() / rt.sum(), 3))

    if "e1" in which:
        print("\n== E1: variant chosen per split (no leak) vs fixed gbm+w vs gbm, 10 re-drawn splits")
        rows = []
        for s in SEEDS:
            tr, va, te = frames(resplit(tsbs, s))
            R = routable(te)
            best, _ = select_variant(tr, va)
            a = route_metrics(R, fit_router(tr, va, variant=best).to_hot(R))["latency_ratio"]
            b = route_metrics(R, fit_router(tr, va, variant="gbm+w").to_hot(R))["latency_ratio"]
            c = route_metrics(R, fit_router(tr, va, variant="gbm").to_hot(R))["latency_ratio"]
            rows.append(dict(seed=s, chosen=best, per_split=a, fixed_gbm_w=b, gbm=c))
            print(rows[-1], flush=True)
        t = pd.DataFrame(rows)
        print(t[["per_split", "fixed_gbm_w", "gbm"]].agg(["mean", "std", "min", "max"]).round(3))
        print("variants chosen:", t.chosen.value_counts().to_dict())

    if "e4" in which:
        print("\n== E4: router vs classifier with equal training data, 10 re-drawn splits")
        res = {k: [] for k in ("router(train)", "router(train+val)", "clf(train+val)", "clf(train)")}
        v = {"router(train) vs clf(train+val)": [], "router(train+val) vs clf(train+val)": [], "router(train) vs clf(train)": []}
        for s in SEEDS:
            tr, va, te = frames(resplit(tsbs, s))
            R = routable(te)
            r = fit_router(tr, va)
            tv = pd.concat([tr, va])
            nh = max(50, r.hot.booster.best_iteration or 200); nc = max(50, r.cold.booster.best_iteration or 200)
            r2 = DualRouter(train_tier(*tier_xy(tv, "hot"), None, None, MONO_HOT, 42, rounds=nh),
                            train_tier(*tier_xy(tv, "cold"), None, None, MONO_COLD, 42, rounds=nc), delta=r.delta)
            th = {"router(train)": r.to_hot(R), "router(train+val)": r2.to_hot(R),
                  "clf(train+val)": b_classifier(routable(tr), routable(va), R, 0),
                  "clf(train)": b_classifier(routable(tr), routable(tr).iloc[:0], R, 0)}
            for k in res:
                res[k].append(route_metrics(R, th[k])["latency_ratio"])
            for k in v:
                a, b = k.split(" vs ")
                _, lo, hi = paired_bootstrap(R, th[a], th[b])
                v[k].append(verdict(lo, hi))
        for k, x in res.items():
            print(f"  {k:20s} mean {np.mean(x):.3f} sd {np.std(x):.3f} range {min(x):.3f}-{max(x):.3f}")
        for k, x in v.items():
            print(f"  {k}: W/T/L {wtl(x)}")

    if "e3" in which:
        print("\n== E3: drift numbers with uncertainty (bootstrap over the query pools), advisor off")
        ctx = get_context("tsbs")
        S, index_of = build_universe(tsbs, ctx)
        slow, build_s, _ = load_costs()
        tr, va, _ = frames(tsbs)
        r0 = DualRouter.fit(tr, va); r0.tune_delta(routable(va))
        print("pool sizes:", {k: len(v) for k, v in index_of.items()}, "tuned delta", r0.delta, "(the replay ignores it)")
        rng = np.random.default_rng(0)
        out = {"frozen": [], "static": []}
        for b in range(60):
            idx = np.concatenate([rng.choice(index_of[p], len(index_of[p])) for p in ("steady", "incident_burst", "recovery")]) if b else np.arange(len(S))
            Sb = S.iloc[idx].reset_index(drop=True)
            io = {n: Sb.index[Sb._phase_pool == ("steady" if n == "steady_after" else n)].to_numpy() for n in index_of}
            for pol in out:
                out[pol].append(summarize(simulate(Sb, io, r0, tr, pol, False, 2000.0, b % 3, slow, build_s)))
        for pol, v in out.items():
            d = pd.DataFrame(v)
            d["burst_rise_pct"] = (d.incident_burst / d.steady - 1) * 100
            q = d[["steady", "incident_burst", "recovery", "steady_after", "burst_rise_pct", "regret_s"]].quantile([0.025, 0.5, 0.975]).round(3)
            print(pol, "point estimate:", d.iloc[0][["steady", "incident_burst", "burst_rise_pct", "regret_s"]].round(3).to_dict())
            print(q.to_string())
        f, s = pd.DataFrame(out["frozen"]), pd.DataFrame(out["static"])
        diff = (s.incident_burst / s.steady) - (f.incident_burst / f.steady)
        print("static rise minus router rise (pct points): 2.5%/50%/97.5%:", (diff.quantile([0.025, 0.5, 0.975]) * 100).round(1).tolist())


if __name__ == "__main__":
    main()
