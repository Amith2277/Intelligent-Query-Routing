"""Robustness checks on the routing results (no new labels; reads the existing pools and labels).

1. Split variation. evaluate.py varies only the model seed, on one fixed train/val/test split
   (seed 42, made when the pools were built). Here the TSBS main pool is re-split with K other
   seeds, and every policy is retrained and scored on each split. For each baseline the router's
   win / tie / loss count over the splits comes from the paired bootstrap on that split.
2. Transfer with uncertainty. The TPC-H and London test sets are small (~70-90 routable queries),
   and the few-shot rows came from one random draw of the labeled queries. Here the target pool is
   re-split K times, few-shot draws are repeated, and each setting gets a paired bootstrap against
   the static rule.
3. Out-of-range queries. The drift replay changes the shape mix, but every burst query is drawn
   from the same generator ranges the router was trained on. Here the router is trained only on
   queries inside a feature range (e.g. window span <= its 75th percentile) and tested on queries
   outside it. A reference router of the same training size that has seen part of the outside
   range is scored on the same test queries, so the gap between the two is the cost of
   extrapolating.

Decision overhead is not charged here (section 1b of results.md does that on the fixed split).

    python -m rqr.robustness --splits 10 --transfer-splits 5 --draws 5 --reps 5
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from rqr.common import OUT
from rqr.data import load_dataset, routable
from rqr.evaluate import all_policies, frames, md
from rqr.models import (DualRouter, b_always_cold, b_planner_cost, b_rows_threshold, b_shape_rule,
                        b_static_recency, bypass_to_hot, paired_bootstrap, point_mask, route_metrics)
from rqr.splits import stratified_split

ROUTER, BYPASS, STATIC = "router (dual LightGBM)", "router + point-lookup bypass", "static recency rule"
ABLATION = "router: plain LightGBM (ablation)"


def resplit(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    df = df.copy()
    m = df.pool == "main"
    df.loc[m, "split"] = stratified_split(df[m], seed=seed)
    return df


def fit_router(train, val, seed=42, variant=None):
    r = DualRouter.fit(train, val, seed=seed, variant=variant)
    r.tune_delta(routable(val))
    return r


def verdict(lo, hi):
    return "win" if hi < 0 else ("loss" if lo > 0 else "tie")


# ----------------------------------------------------------------------------
# 1. split variation
# ----------------------------------------------------------------------------
def split_variation(tsbs, split_seeds):
    ratios, verdicts = {}, {}
    for i, s in enumerate(split_seeds):
        train, val, test = frames(resplit(tsbs, s))
        R = routable(test)
        router = fit_router(train, val)
        pol = all_policies(train, val, R, router, 0)
        pol[ABLATION] = fit_router(train, val, variant="gbm").to_hot(R)
        for name, th in pol.items():
            ratios.setdefault(name, []).append(route_metrics(R, th)["latency_ratio"])
            for ref in (ROUTER, BYPASS):
                if name != ref:
                    _, lo, hi = paired_bootstrap(R, pol[ref], th)
                    verdicts.setdefault((ref, name), []).append(verdict(lo, hi))
        print(f"  split {i + 1}/{len(split_seeds)} (seed {s}): router {ratios[ROUTER][-1]:.3f}, "
              f"bypass {ratios[BYPASS][-1]:.3f}, static {ratios[STATIC][-1]:.3f}", flush=True)
    rows = []
    for name, v in ratios.items():
        v = np.array(v)
        row = dict(policy=name, mean=v.mean(), sd=v.std(), min=v.min(), max=v.max())
        for ref, tag in ((ROUTER, "router"), (BYPASS, "bypass")):
            vs = verdicts.get((ref, name))
            row[f"{tag} W/T/L"] = "-" if vs is None else f"{vs.count('win')}/{vs.count('tie')}/{vs.count('loss')}"
        rows.append(row)
    t = pd.DataFrame(rows).sort_values("mean").reset_index(drop=True)
    return t, {k: list(map(float, v)) for k, v in ratios.items()}


# ----------------------------------------------------------------------------
# 2. transfer with uncertainty
# ----------------------------------------------------------------------------
def transfer_uncertainty(tsbs, target, name, split_seeds, ks=(25, 50, 100), draws=5):
    t_tr, t_va, _ = frames(tsbs)
    base = fit_router(t_tr, t_va)
    Rtv = routable(pd.concat([t_tr, t_va]))
    rec = {}                        # setting -> list of (ratio, verdict vs static or None)

    def add(label, R, th, static_th, test_vs_static=True):
        r = route_metrics(R, th)["latency_ratio"]
        v = None
        if test_vs_static:
            _, lo, hi = paired_bootstrap(R, th, static_th)
            v = verdict(lo, hi)
        rec.setdefault(label, []).append((r, v))

    n_test = []
    for i, s in enumerate(split_seeds):
        g_tr, g_va, g_te = frames(resplit(target, s))
        R = routable(g_te)
        n_test.append(len(R))
        st = b_static_recency(R)
        add("static recency rule", R, st, st, test_vs_static=False)
        add("zero-shot router (trained on TSBS)", R, base.to_hot(R), st)
        add("zero-shot router + point-lookup bypass", R, bypass_to_hot(base, R), st)
        add("rows-threshold rule (tuned on TSBS)", R, b_rows_threshold(Rtv, R), st)
        pc = b_planner_cost(Rtv, R)
        if pc is not None:
            add("planner-cost rule (tuned on TSBS)", R, pc, st)
        add("shape rule (untuned)", R, b_shape_rule(R), st)
        add("always cold", R, b_always_cold(R), st)
        rng = np.random.default_rng(1000 + s)
        pool = g_tr.index.to_numpy()
        for k in ks:
            for d in range(draws):
                pick = target.loc[rng.choice(pool, size=min(k, len(pool)), replace=False)]
                r = fit_router(pd.concat([t_tr, pick]), t_va)
                add(f"few-shot router (+{k} {name} labels)", R, r.to_hot(R), st)
        ind = fit_router(g_tr, g_va)
        add(f"in-domain router (trained on {name})", R, ind.to_hot(R), st)
        add("in-domain router + point-lookup bypass", R, bypass_to_hot(ind, R), st)
        print(f"  {name} split {i + 1}/{len(split_seeds)}: {len(R)} test queries", flush=True)
    rows = []
    for label, v in rec.items():
        r = np.array([x[0] for x in v])
        vs = [x[1] for x in v if x[1] is not None]
        rows.append(dict(setting=label, runs=len(r), mean=r.mean(), sd=r.std(), min=r.min(), max=r.max(),
                         **{"vs static W/T/L": f"{vs.count('win')}/{vs.count('tie')}/{vs.count('loss')}" if vs else "-"}))
    return pd.DataFrame(rows), dict(n_test=n_test)


# ----------------------------------------------------------------------------
# 3. out-of-range queries
# ----------------------------------------------------------------------------
RANGES = [("time_range_span_hours", "high"), ("time_range_span_hours", "low"),
          ("window_end_age_hours", "high"), ("log_est_rows_scanned", "high"), ("log_est_rows_scanned", "low")]


def out_of_range(tsbs, q=0.25, reps=5):
    M = tsbs[(tsbs.pool == "main") & (tsbs.y_hot.notna() | tsbs.y_cold.notna())].copy()
    rows, raw = [], {}
    for feat, side in RANGES:
        cut = M[feat].quantile(1 - q if side == "high" else q)
        outside = (M[feat] > cut) if side == "high" else (M[feat] < cut)
        IN, OUTS = M[~outside], M[outside]
        if len(routable(OUTS)) < 40:
            print(f"  {feat} {side}: only {len(routable(OUTS))} routable queries outside the range, skipped", flush=True)
            continue
        res = {k: [] for k in ("extrapolating router", "extrapolating router + bypass", "reference router",
                               "static recency rule", "planner-cost rule (in-range)", "rows-threshold rule (in-range)",
                               "shape rule")}
        vs = {"extrapolating router vs static": [], "extrapolating router + bypass vs static": [],
              "extrapolating router vs reference": [], "reference vs static": []}
        point_share = []
        n_test = 0
        for rep in range(reps):
            rng = np.random.default_rng(rep)
            o = rng.permutation(OUTS.index.to_numpy())
            o_tr, o_te = o[: len(o) // 2], o[len(o) // 2:]
            R = routable(M.loc[o_te])
            n_test = len(R)
            i_idx = rng.permutation(IN.index.to_numpy())
            n_va = int(0.15 * len(i_idx))
            ex_va, ex_tr = M.loc[i_idx[:n_va]], M.loc[i_idx[n_va:]]
            ex = fit_router(ex_tr, ex_va, seed=42 + rep)
            # reference: same training size, part of it from the outside range
            keep = i_idx[n_va + len(o_tr):]
            ref_tr = pd.concat([M.loc[keep], M.loc[o_tr]])
            ref = fit_router(ref_tr, ex_va, seed=42 + rep)
            th_ex, th_ref, th_st = ex.to_hot(R), ref.to_hot(R), b_static_recency(R)
            th_bp = bypass_to_hot(ex, R)
            point_share.append(float(point_mask(R).mean()))
            Rtv_in = routable(pd.concat([ex_tr, ex_va]))
            res["extrapolating router"].append(route_metrics(R, th_ex)["latency_ratio"])
            res["extrapolating router + bypass"].append(route_metrics(R, th_bp)["latency_ratio"])
            res["reference router"].append(route_metrics(R, th_ref)["latency_ratio"])
            res["static recency rule"].append(route_metrics(R, th_st)["latency_ratio"])
            pc = b_planner_cost(Rtv_in, R)
            if pc is not None:
                res["planner-cost rule (in-range)"].append(route_metrics(R, pc)["latency_ratio"])
            res["rows-threshold rule (in-range)"].append(route_metrics(R, b_rows_threshold(Rtv_in, R))["latency_ratio"])
            res["shape rule"].append(route_metrics(R, b_shape_rule(R))["latency_ratio"])
            for key, a, b in (("extrapolating router vs static", th_ex, th_st),
                              ("extrapolating router + bypass vs static", th_bp, th_st),
                              ("extrapolating router vs reference", th_ex, th_ref),
                              ("reference vs static", th_ref, th_st)):
                _, lo, hi = paired_bootstrap(R, a, b, seed=rep)
                vs[key].append(verdict(lo, hi))
        row = dict(held_out=f"{feat} {'>' if side == 'high' else '<'} {cut:.3g}", n_test=n_test,
                   n_train_in_range=len(IN), point_lookup_share=f"{np.mean(point_share):.0%}")
        for k, v in res.items():
            row[k] = f"{np.mean(v):.3f} ± {np.std(v):.3f}" if v else "-"
        for k, v in vs.items():
            row[k + " (W/T/L)"] = f"{v.count('win')}/{v.count('tie')}/{v.count('loss')}"
        rows.append(row)
        raw[f"{feat}_{side}"] = res
        print(f"  {feat} {side}: extrapolating {row['extrapolating router']}, reference {row['reference router']}, "
              f"static {row['static recency rule']}", flush=True)
    return pd.DataFrame(rows), raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--transfer-splits", type=int, default=5)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    out, res = ["# Robustness checks\n",
                "No new labels. Decision overhead is not charged here. W/T/L = the paired bootstrap "
                "(1,000 resamples, 95%) on each split says the first policy is better / not different / worse.\n"], {}

    tsbs = load_dataset("tsbs")
    print("1. split variation", flush=True)
    seeds = [1000 + i for i in range(a.splits)]
    t, raw = split_variation(tsbs, seeds)
    res["split_variation"] = dict(table=t.to_dict("records"), ratios=raw, split_seeds=seeds)
    out += [f"## 1. TSBS steady state over {a.splits} re-drawn train/val/test splits\n",
            "latency ratio (total chosen / oracle) per split: mean, sd, min, max. "
            "`router W/T/L`: router vs this policy; `bypass W/T/L`: router + point-lookup bypass vs this policy.\n",
            md(t)]

    print("2. transfer", flush=True)
    for ds in ("tpch", "london"):
        try:
            tgt = load_dataset(ds, pools=("main",))
        except Exception as e:
            out.append(f"\n## 2. Transfer to {ds}: skipped ({e})\n")
            continue
        tt, info = transfer_uncertainty(tsbs, tgt, ds, [2000 + i for i in range(a.transfer_splits)], draws=a.draws)
        res[f"transfer_{ds}"] = dict(table=tt.to_dict("records"), **info)
        out += [f"\n## 2. Transfer TSBS -> {ds}: {a.transfer_splits} target splits "
                f"({min(info['n_test'])}-{max(info['n_test'])} routable test queries each), "
                f"{a.draws} few-shot draws per split\n",
                "`vs static W/T/L` counts runs (splits x draws) where the setting beats / ties / loses to the static rule.\n",
                md(tt)]

    print("3. out-of-range", flush=True)
    to, raw3 = out_of_range(tsbs, reps=a.reps)
    res["out_of_range"] = dict(table=to.to_dict("records"), ratios=raw3)
    out += [f"\n## 3. Out-of-range queries ({a.reps} random halvings of the outside range)\n",
            "For each row, the outside range is the top (or bottom) quartile of one feature. The extrapolating router "
            "trains only on the other 75% of queries and is tested on half of the outside queries. The reference router has the same "
            "training size but includes the other half of the outside queries. Rules are tuned on in-range queries only.\n",
            md(to)]

    (OUT / "robustness.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "robustness.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
