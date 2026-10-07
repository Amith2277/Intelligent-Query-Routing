"""Generate, featurize and split the query pools (spec Sections 3, 4, 6).

    python -m rqr.build_pools --dataset tsbs   --n-main 2500 --n-burst 700 --n-recov 600
    python -m rqr.build_pools --dataset london --n-main 500
    python -m rqr.build_pools --dataset tpch   --n-main 400

Output: out/pools/<dataset>_<pool>.jsonl, one row per query with SQL for both engines, the
19 features, template hash, predicates, eligibility and (for main pools) the split.
Eligible = the query's lower time bound is inside the data actually present on the hot tier.
Ineligible queries go to cold by rule and are never part of the router's decision.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from rqr.common import POOLS, get_context, open_cold, SPEC
from rqr.features import FEATURE_NAMES, canonicalize, extract_features
from rqr.querygen import GenConfig, SHAPES, TsbsQueryGenerator
from rqr.querygen_other import LondonQueryGenerator, TpchQueryGenerator
from rqr.scheduler import BURST, RECOVERY, shape_probabilities
from rqr.splits import dedupe, stratified_split


def featurize(rows: list[dict], ctx) -> pd.DataFrame:
    out = []
    for r in rows:
        f = extract_features(r["sql_pg"], ctx, "postgres")
        t = canonicalize(r["sql_pg"], "postgres")
        lb, ub = f.pop("_lower_bound"), f.pop("_upper_bound")
        rec = dict(r)
        rec.update(f)
        rec["template_hash"] = t.template_hash
        rec["predicates"] = [list(p) for p in t.predicates]
        rec["lo_feat"], rec["hi_feat"] = lb.isoformat(), ub.isoformat()
        rec["eligible"] = bool(f["has_time_filter"] and not f["extraction_fallback_used"]
                               and ctx.hot_min_time is not None and lb >= ctx.hot_min_time)
        out.append(rec)
    return pd.DataFrame(out)


def save(df: pd.DataFrame, dataset: str, pool: str):
    p = POOLS / f"{dataset}_{pool}.jsonl"
    df.to_json(p, orient="records", lines=True)
    print(f"  wrote {p.name}: {len(df)} queries, eligible {df.eligible.mean():.0%}, "
          f"median span {df.time_range_span_hours.median():.1f} h")
    return p


def tsbs_pools(ctx, n_main, n_burst, n_recov, seed):
    base = dict(data_start=ctx.data_start, simulated_now=ctx.simulated_now, n_hosts=ctx.total_entities)
    # the main pool draws the point/scan mix from the steady phase so training matches steady state
    names, p = shape_probabilities({"point": 0.5, "scan": 0.5})
    g = TsbsQueryGenerator(GenConfig(**base, qid_prefix="tsbs-main"), seed=seed)
    main = [g.sample().to_row() for _ in range(n_main)]
    rng = np.random.default_rng(seed)
    hosts = [f"host_{i}" for i in range(ctx.total_entities)]
    incident = sorted(rng.choice(hosts, size=min(6, len(hosts)), replace=False).tolist())
    pools = {"main": main}
    for name, ph, n, sd in (("burst", BURST, n_burst, seed + 1), ("recov", RECOVERY, n_recov, seed + 2)):
        names, p = shape_probabilities(ph["class_mass"])
        cfg = GenConfig(**base, end_age_mean_h=ph["end_age_mean_h"], max_width_s=ph["max_width_s"],
                        shape_weights=dict(zip(names, p)), incident_hosts=incident,
                        incident_share=ph["hot_hosts_share"], qid_prefix=f"tsbs-{name}")
        g2 = TsbsQueryGenerator(cfg, seed=sd)
        pools[name] = [g2.sample().to_row() for _ in range(n)]
    for rows_ in pools.values():
        for r in rows_:
            r["dataset"] = "tsbs"
            r["entities"] = r.pop("hosts")
    return pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["tsbs", "london", "tpch"])
    ap.add_argument("--n-main", type=int, default=2500)
    ap.add_argument("--n-burst", type=int, default=700)
    ap.add_argument("--n-recov", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    ctx = get_context(a.dataset)
    print(f"{a.dataset}: data {ctx.data_start:%Y-%m-%d} .. {ctx.simulated_now:%Y-%m-%d}, hot_min {ctx.hot_min_time}")

    if a.dataset == "tsbs":
        raw = tsbs_pools(ctx, a.n_main, a.n_burst, a.n_recov, a.seed)
    elif a.dataset == "london":
        cold = open_cold()
        meters = [r[0] for r in cold.execute("SELECT meter_id FROM meter_info ORDER BY 1").fetchall()]
        g = LondonQueryGenerator(ctx.data_start, ctx.simulated_now, meters, seed=a.seed)
        raw = {"main": [g.sample() for _ in range(a.n_main)]}
    else:
        g = TpchQueryGenerator(ctx.data_start, ctx.simulated_now, ctx.table_rows["customer"], seed=a.seed)
        raw = {"main": [g.sample() for _ in range(a.n_main)]}

    for pool, rows in raw.items():
        df = featurize(rows, ctx)
        if pool == "main":
            df = dedupe(df)
            df["split"] = stratified_split(df, seed=a.seed)
        else:
            df["split"] = "drift"
        save(df, a.dataset, pool)
        print("   shapes:", dict(df.shape_id.value_counts()), "| fallback:", int(df.extraction_fallback_used.sum()))


if __name__ == "__main__":
    main()
