"""Measure per-tier latency labels (spec Section 5, 8.1). Resumable: re-running continues.

    python -m rqr.label --dataset tsbs --pools main --budget-hours 2.5
    python -m rqr.label --dataset tsbs --pools burst,recov --budget-hours 1
    python -m rqr.label --dataset tsbs --pools main,burst,recov --index C1 --budget-hours 0.3
    python -m rqr.label --dataset tsbs --pools main,burst,recov --plan-costs

Output: out/labels_<dataset>.jsonl (one JSON line per query x tier x index config).
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from rqr.candidates import CANDIDATES, ddl, drop_ddl, matches
from rqr.common import OUT, POOLS, PG_DSN, TIMEOUT_S, get_context, open_cold
from rqr.harness import DuckTier, HarnessConfig, PostgresTier, measure, run_labels


def load_pools(dataset: str, names: list[str]) -> pd.DataFrame:
    dfs = [pd.read_json(POOLS / f"{dataset}_{n}.jsonl", lines=True, dtype=False) for n in names]
    df = pd.concat(dfs, ignore_index=True)
    return df.drop_duplicates("qid")


def pick_canaries(hot, df: pd.DataFrame, dataset: str, k: int = 3) -> list[dict]:
    """Three eligible queries that run 10-800 ms with low variance on the hot tier. Fixed per
    dataset (saved) so every night is compared against the same baseline queries."""
    p = OUT / f"canaries_{dataset}.json"
    if p.exists():
        ids = json.loads(p.read_text())
        return df[df.qid.isin(ids)][["qid", "sql_pg", "sql_duck"]].to_dict("records")
    stable = []
    for r in df[df.eligible].head(80).itertuples():
        m = measure(hot, r.qid, r.sql_pg, "canary")
        if m.status == "STABLE" and m.latency_ms:
            stable.append((r.qid, m.latency_ms))
    ideal = [q for q, ms in stable if 10 <= ms <= 800]
    rest = [q for q, ms in sorted(stable, key=lambda t: -t[1]) if q not in ideal]   # slowest first
    chosen = (ideal + rest)[:k]
    if len(ideal) < k:
        print(f"note: only {len(ideal)} canaries in the 10-800 ms range; filled with the slowest stable queries")
    p.write_text(json.dumps(chosen))
    return df[df.qid.isin(chosen)][["qid", "sql_pg", "sql_duck"]].to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pools", default="main")
    ap.add_argument("--budget-hours", type=float, default=2.0)
    ap.add_argument("--index", default="base", help="base or one of C1,C2,C3 (hot tier only, matching queries)")
    ap.add_argument("--plan-costs", action="store_true")
    ap.add_argument("--no-canary", action="store_true")
    a = ap.parse_args()

    ctx = get_context(a.dataset)
    df = load_pools(a.dataset, a.pools.split(","))
    hot = PostgresTier(PG_DSN, TIMEOUT_S)

    if a.plan_costs:
        out = OUT / f"plan_costs_{a.dataset}.jsonl"
        with out.open("w") as f:
            for r in df[df.eligible].itertuples():
                t0 = time.perf_counter()
                c = hot.explain_cost(r.sql_pg)
                f.write(json.dumps(dict(qid=r.qid, plan_cost=c, explain_ms=(time.perf_counter() - t0) * 1000)) + "\n")
        print("wrote", out)
        return

    cold = DuckTier(open_cold(), TIMEOUT_S)
    canaries = [] if a.no_canary else pick_canaries(hot, df, a.dataset)
    cfg = HarnessConfig(out_path=OUT / f"labels_{a.dataset}.jsonl", deadline=time.time() + a.budget_hours * 3600)
    print(f"{len(df)} queries ({int(df.eligible.sum())} eligible), budget {a.budget_hours} h, "
          f"timeout {TIMEOUT_S}s, canaries {[c['qid'] for c in canaries]}")

    if a.index == "base":
        qs = df[["qid", "sql_pg", "sql_duck", "eligible"]].to_dict("records")
        print(run_labels(qs, hot, cold, cfg, canaries, "base"))
        return

    assert a.index in CANDIDATES
    sel = df[df.apply(lambda r: matches(a.index, r, ctx), axis=1)]
    print(f"{a.index}: {len(sel)} matching queries; building index...")
    t0 = time.time()
    for stmt in ddl(a.index, ctx):
        hot.execute(stmt)
    hot.execute("ANALYZE")
    build_s = time.time() - t0
    (OUT / f"index_build_{a.index}.json").write_text(json.dumps({"build_seconds": build_s}))
    print(f"built in {build_s:.1f}s")
    try:
        cfg.only_tiers = ("hot",)
        qs = sel[["qid", "sql_pg", "sql_duck", "eligible"]].to_dict("records")
        print(run_labels(qs, hot, cold, cfg, canaries, a.index))
    finally:
        hot.execute(drop_ddl(a.index))
        hot.execute("ANALYZE")


if __name__ == "__main__":
    main()
