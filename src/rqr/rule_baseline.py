"""Model-free hybrid rules: how much does the learned router add over hand-written routing?

The point-lookup bypass (models.is_point_lookup, a text check on the SQL) already beats the router
once decision overhead is charged. These two rules use that check with no learned model at all:

    point rule        point lookups -> hot, everything else -> cold      (text check only)
    point + planner   point lookups -> hot, the rest by the planner-cost rule (text check + EXPLAIN)

They are scored in the same settings as the router, with the same labels and splits:
1. the fixed split of results.md, free and with decision overhead charged (overhead is re-measured
   in this run for every policy, so the charged comparison is like-for-like within the run);
2. the 10 re-drawn splits of robustness.py (seeds 1000-1009), with W/T/L from the paired bootstrap;
3. leave-one-shape-out (the rules need no training, so only the held-out queries matter);
4. zero-shot transfer to TPC-H and London (fixed test splits, as in results.md).

    python -m rqr.rule_baseline            # writes out/rule_baseline.json and out/rule_baseline.md
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from rqr.common import OUT, get_context
from rqr.data import load_dataset, routable
from rqr.evaluate import decision_overhead, frames, md
from rqr.models import (DualRouter, b_always_cold, b_planner_cost, b_static_recency, bypass_to_hot,
                        is_point_lookup, paired_bootstrap, point_mask, route_metrics)
from rqr.robustness import resplit
from rqr.splits import leave_one_shape_out

ROUTER, BYPASS = "router (dual LightGBM)", "router + point-lookup bypass"
POINT, POINT_PC = "point rule (point -> hot, rest -> cold)", "point + planner (point -> hot, rest by planner cost)"


def point_rule(R) -> np.ndarray:
    return point_mask(R)


def point_planner(Rtv, R):
    pc = b_planner_cost(Rtv, R)
    return None if pc is None else (point_mask(R) | np.asarray(pc, bool))


def fit_router(train, val):
    r = DualRouter.fit(train, val)
    r.tune_delta(routable(val))
    return r


def policies(train, val, R, router):
    Rtv = routable(pd.concat([train, val]))
    pol = {ROUTER: router.to_hot(R), BYPASS: bypass_to_hot(router, R), POINT: point_rule(R),
           "static recency rule": b_static_recency(R), "always cold": b_always_cold(R)}
    pc = b_planner_cost(Rtv, R)
    if pc is not None:
        pol["planner-cost rule"] = pc
        pol[POINT_PC] = point_planner(Rtv, R)
    return pol


def verdict(lo, hi, a="router better", b="rule better"):
    return a if hi < 0 else (b if lo > 0 else "no significant difference")


def text_check_ms(R, reps=3) -> np.ndarray:
    out = []
    for q in R.sql_pg:
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            is_point_lookup(q)
            ts.append((time.perf_counter() - t0) * 1000)
        out.append(np.median(ts))
    return np.array(out)


# ----------------------------------------------------------------------------
def fixed_split(tsbs, ctx):
    train, val, test = frames(tsbs)
    R = routable(test)
    router = fit_router(train, val)
    pol = policies(train, val, R, router)
    oh = decision_overhead(R, ctx, router)
    fast, pm = text_check_ms(R), point_mask(R)
    cost = {ROUTER: oh["model"], BYPASS: oh["bypass"], POINT: fast, "static recency rule": oh["none"],
            "always cold": oh["none"], "planner-cost rule": oh["explain"], POINT_PC: np.where(pm, fast, fast + oh["explain"])}
    rows = []
    for name, th in pol.items():
        m0, m1 = route_metrics(R, th), route_metrics(R, th, cost[name])
        row = dict(policy=name, median_oh_ms=float(np.median(cost[name])), ratio_free=m0["latency_ratio"],
                   ratio_charged=m1["latency_ratio"], hot_share=m0["hot_share"])
        for c, k in (("point", pm), ("scan", ~pm)):
            row[f"ratio_charged_{c}"] = route_metrics(R[k], np.asarray(th)[k], cost[name][k])["latency_ratio"]
        rows.append(row)
    boot = []
    for ref in (ROUTER, BYPASS):
        for rule in (POINT, POINT_PC):
            if rule not in pol:
                continue
            for charged in (False, True):
                kw = dict(oh_a=cost[ref], oh_b=cost[rule]) if charged else {}
                d, lo, hi = paired_bootstrap(R, pol[ref], pol[rule], **kw)
                boot.append(dict(learned=ref, rule=rule, overhead="charged" if charged else "free",
                                 diff=d, lo=lo, hi=hi, verdict=verdict(lo, hi)))
    return pd.DataFrame(rows), pd.DataFrame(boot), len(R), int(pm.sum())


def split_variation(tsbs, seeds):
    ratios, wtl = {}, {}
    for i, s in enumerate(seeds):
        train, val, test = frames(resplit(tsbs, s))
        R = routable(test)
        pol = policies(train, val, R, fit_router(train, val))
        for name, th in pol.items():
            ratios.setdefault(name, []).append(route_metrics(R, th)["latency_ratio"])
        for ref in (ROUTER, BYPASS):
            for rule in (POINT, POINT_PC):
                if rule in pol:
                    _, lo, hi = paired_bootstrap(R, pol[ref], pol[rule])
                    wtl.setdefault((ref, rule), []).append("win" if hi < 0 else ("loss" if lo > 0 else "tie"))
        print(f"  split {i + 1}/{len(seeds)}: router {ratios[ROUTER][-1]:.3f}  bypass {ratios[BYPASS][-1]:.3f}  "
              f"point rule {ratios[POINT][-1]:.3f}", flush=True)
    t = pd.DataFrame([dict(policy=k, mean=np.mean(v), sd=np.std(v), min=np.min(v), max=np.max(v)) for k, v in ratios.items()])
    w = pd.DataFrame([dict(learned=a, rule=b, **{"W/T/L (learned vs rule)": f"{v.count('win')}/{v.count('tie')}/{v.count('loss')}"})
                      for (a, b), v in wtl.items()])
    return t.sort_values("mean").reset_index(drop=True), w, {k: list(map(float, v)) for k, v in ratios.items()}


def loso(tsbs):
    main = tsbs[tsbs.pool == "main"].reset_index(drop=True)
    rows = []
    for shape, tr, va, te in leave_one_shape_out(main):
        R = routable(main.loc[te])
        if len(R) < 5:
            continue
        train, val = main.loc[tr], main.loc[va]
        router = fit_router(train, val)
        row = dict(held_out_shape=shape, n=len(R), router=route_metrics(R, router.to_hot(R))["latency_ratio"],
                   router_bypass=route_metrics(R, bypass_to_hot(router, R))["latency_ratio"],
                   point_rule=route_metrics(R, point_rule(R))["latency_ratio"])
        pp = point_planner(routable(pd.concat([train, val])), R)
        if pp is not None:
            row["point_planner"] = route_metrics(R, pp)["latency_ratio"]
        rows.append(row)
    return pd.DataFrame(rows)


def transfer(tsbs, target):
    t_tr, t_va, _ = frames(tsbs)
    R = routable(frames(target)[2])
    if len(R) < 10:
        return None
    base = fit_router(t_tr, t_va)
    Rtv = routable(pd.concat([t_tr, t_va]))
    pol = {"zero-shot router (trained on TSBS)": base.to_hot(R), "zero-shot router + bypass": bypass_to_hot(base, R),
           POINT: point_rule(R), "static recency rule": b_static_recency(R), "always cold": b_always_cold(R)}
    pp = point_planner(Rtv, R)
    if pp is not None:
        pol[POINT_PC + " (tuned on TSBS)"] = pp
    return pd.DataFrame([dict(setting=k, latency_ratio=route_metrics(R, v)["latency_ratio"],
                              hot_share=route_metrics(R, v)["hot_share"]) for k, v in pol.items()]), len(R)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=10)
    a = ap.parse_args()
    tsbs = load_dataset("tsbs")
    res, out = {}, ["# Model-free hybrid rules vs the learned router\n",
                    f"`{POINT}` and `{POINT_PC}` use the text check of the point-lookup bypass and no learned model. "
                    "latency ratio = total chosen latency / oracle (lower is better).\n"]

    print("1. fixed split", flush=True)
    t, b, n, n_point = fixed_split(tsbs, get_context("tsbs"))
    res["fixed"] = dict(table=t.to_dict("records"), bootstrap=b.to_dict("records"), n_test=n, n_point=n_point)
    out += [f"## 1. Fixed split of results.md ({n} routable test queries, {n_point} point lookups)\n",
            "Decision overhead re-measured in this run for every policy (so the charged columns compare like with like, "
            "but differ in level from results.md section 1b, measured on another day).\n", md(t),
            "\nPaired bootstrap (1,000 resamples, seed 0), learned policy minus rule; negative favours the learned policy:\n", md(b)]

    print("2. split variation", flush=True)
    seeds = [1000 + i for i in range(a.splits)]
    t, w, raw = split_variation(tsbs, seeds)
    res["split_variation"] = dict(table=t.to_dict("records"), wtl=w.to_dict("records"), ratios=raw, split_seeds=seeds)
    out += [f"\n## 2. Over {a.splits} re-drawn splits (seeds as in robustness.md; overhead not charged)\n", md(t), "\n", md(w)]

    print("3. leave-one-shape-out", flush=True)
    t = loso(tsbs)
    res["loso"] = t.to_dict("records")
    out += ["\n## 3. Leave-one-shape-out (overhead not charged)\n", md(t)]

    for ds in ("tpch", "london"):
        print(f"4. transfer {ds}", flush=True)
        try:
            r = transfer(tsbs, load_dataset(ds, pools=("main",)))
        except Exception as e:
            out.append(f"\n## 4. Transfer to {ds}: skipped ({e})\n")
            continue
        if r is None:
            continue
        t, n = r
        res[f"transfer_{ds}"] = dict(table=t.to_dict("records"), n_test=n)
        out += [f"\n## 4. Zero-shot transfer to {ds} ({n} routable test queries)\n", md(t)]

    (OUT / "rule_baseline.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "rule_baseline.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
