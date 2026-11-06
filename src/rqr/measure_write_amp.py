"""Write amplification of the candidate indexes (spec Section 8.4).

Loads the last simulated day of cpu rows (read from the cold Parquet) into a scratch table that
already holds the day before, under 0 / 1 / 2 / 3 candidate indexes, and reports the ingest
slowdown each index causes. Output: out/write_amp.json, which drift.py reads as the index cost term.

Design (the first version gave C3 = 3.4% one run and 40% the next):
  * warm-up passes over every configuration are run and discarded;
  * each measured repetition runs all configurations in a fresh random order, so machine drift
    (page cache, WSL memory, background autovacuum) is spread over configurations instead of
    landing on whichever block ran first;
  * a CHECKPOINT precedes every timed COPY, so no run pays for an earlier run's dirty pages;
  * the slowdown is paired: each configuration is compared with the `none` run of the same
    repetition, and reported as the median over repetitions with a bootstrap 95% CI;
  * WAL bytes written by the timed COPY and the final index sizes are recorded too: they do not
    depend on timing noise, so they show whether a change in the time slowdown is real.

    python -m rqr.measure_write_amp --reps 8 --warmup 1
"""
from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import time
from datetime import timedelta

import numpy as np

from rqr.candidates import CANDIDATES, ddl
from rqr.common import OUT, TIMESCALE, get_context, open_cold, open_pg

COLS = ["time", "hostname", "usage_user", "usage_system", "usage_idle", "usage_nice", "usage_iowait",
        "usage_irq", "usage_softirq", "usage_steal", "usage_guest", "usage_guest_nice"]
CONFIGS = [(), ("C1",), ("C2",), ("C3",), ("C1", "C2"), ("C1", "C2", "C3")]
NAME = lambda cands: "+".join(cands) or "none"


def csv_of(cold, lo, hi) -> tuple[bytes, int]:
    f = io.BytesIO()
    rows = cold.execute(
        f"SELECT {', '.join(COLS)} FROM cpu WHERE time >= TIMESTAMPTZ '{lo:%Y-%m-%d %H:%M:%S}+00' "
        f"AND time < TIMESTAMPTZ '{hi:%Y-%m-%d %H:%M:%S}+00' AND dt BETWEEN DATE '{lo:%Y-%m-%d}' AND DATE '{hi:%Y-%m-%d}' "
        f"ORDER BY time").fetchall()
    for r in rows:
        f.write((",".join("" if v is None else (f"{v:%Y-%m-%d %H:%M:%S}+00" if hasattr(v, "year") else str(v)) for v in r) + "\n").encode())
    return f.getvalue(), len(rows)


def checkpoint(c) -> bool:
    try:
        c.execute("CHECKPOINT")
        return True
    except Exception:          # needs superuser / pg_checkpoint; the run is still valid without it
        return False


def index_bytes(c) -> dict:
    """Bytes of each scratch index, summed over hypertable chunks."""
    c.execute("""SELECT CASE WHEN i.relname LIKE '%scratch_adv_c1%' THEN 'C1'
                             WHEN i.relname LIKE '%scratch_adv_c2%' THEN 'C2'
                             WHEN i.relname LIKE '%scratch_adv_c3%' THEN 'C3' ELSE 'base' END,
                        sum(pg_relation_size(i.oid))
                 FROM pg_class i WHERE i.relkind = 'i'
                   AND (i.relname LIKE '%scratch_adv_%' OR i.relname LIKE '%scratch_time%' OR i.relname LIKE '%scratch_host_time%')
                 GROUP BY 1""")
    return {k: int(v) for k, v in c.fetchall()}


def run_once(pg, ctx, day1: bytes, day2: bytes, n2: int, cands) -> dict:
    with pg.cursor() as c:
        c.execute("DROP TABLE IF EXISTS scratch_cpu CASCADE")
        c.execute("CREATE TABLE scratch_cpu (LIKE cpu INCLUDING DEFAULTS)")
        if TIMESCALE:
            c.execute("SELECT create_hypertable('scratch_cpu','time',chunk_time_interval=>INTERVAL '12 hours', create_default_indexes=>false)")
        c.execute("CREATE INDEX scratch_time ON scratch_cpu (time DESC)")
        c.execute("CREATE INDEX scratch_host_time ON scratch_cpu (hostname, time DESC)")   # TSBS baseline indexes
        c.copy_expert(f"COPY scratch_cpu ({', '.join(COLS)}) FROM STDIN WITH (FORMAT csv)", io.BytesIO(day1))
        for cand in cands:
            for stmt in ddl(cand, ctx):
                c.execute(stmt.replace(" ON cpu ", " ON scratch_cpu ").replace("adv_", "scratch_adv_"))
        c.execute("ANALYZE scratch_cpu")
        ckpt = checkpoint(c)
        c.execute("SELECT pg_current_wal_lsn()")
        lsn0 = c.fetchone()[0]
        t0 = time.perf_counter()
        c.copy_expert(f"COPY scratch_cpu ({', '.join(COLS)}) FROM STDIN WITH (FORMAT csv)", io.BytesIO(day2))
        dt = time.perf_counter() - t0                      # autocommit: includes the commit's WAL flush
        c.execute("SELECT pg_wal_lsn_diff(pg_current_wal_lsn(), %s)", (lsn0,))
        wal = int(c.fetchone()[0])
        sizes = index_bytes(c)
    return dict(rows_per_s=n2 / dt, seconds=dt, wal_bytes=wal, index_bytes=sizes, checkpointed=ckpt)


def boot_ci(x, n=5000, seed=0) -> list[float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return [float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ctx = get_context("tsbs")
    cold, pg = open_cold(), open_pg()
    end = ctx.simulated_now + timedelta(seconds=1)
    d2_lo, d1_lo = end - timedelta(hours=24), end - timedelta(hours=48)
    day1, n1 = csv_of(cold, d1_lo, d2_lo)
    day2, n2 = csv_of(cold, d2_lo, end)
    print(f"preload {n1:,} rows, timed load {n2:,} rows; {a.warmup} warm-up + {a.reps} measured passes", flush=True)

    try:
        rng = random.Random(a.seed)
        for w in range(a.warmup):
            for cands in rng.sample(CONFIGS, len(CONFIGS)):
                run_once(pg, ctx, day1, day2, n2, cands)
            print(f"  warm-up pass {w + 1} done", flush=True)

        runs = {NAME(c): [] for c in CONFIGS}
        orders = []
        for rep in range(a.reps):
            order = rng.sample(CONFIGS, len(CONFIGS))
            orders.append([NAME(c) for c in order])
            for cands in order:
                runs[NAME(cands)].append(run_once(pg, ctx, day1, day2, n2, cands))
            print(f"  pass {rep + 1}/{a.reps}: " + "  ".join(
                f"{NAME(c)} {runs[NAME(c)][-1]['rows_per_s']:,.0f}" for c in CONFIGS), flush=True)
    finally:                                  # a failed run must not leave the scratch hypertable behind
        try:
            pg.rollback()
        except Exception:
            pass
        with pg.cursor() as c:
            c.execute("DROP TABLE IF EXISTS scratch_cpu CASCADE")

    base = runs["none"]
    paired = {k: [(1 - r["rows_per_s"] / b["rows_per_s"]) * 100 for r, b in zip(v, base)] for k, v in runs.items() if k != "none"}
    wal_extra = {k: [(r["wal_bytes"] / b["wal_bytes"] - 1) * 100 for r, b in zip(v, base)] for k, v in runs.items() if k != "none"}
    med = {k: statistics.median(v) for k, v in paired.items()}
    rate = {k: [r["rows_per_s"] for r in v] for k, v in runs.items()}
    cv = {k: float(np.std(v) / np.mean(v)) for k, v in rate.items()}
    out = dict(
        method=dict(reps=a.reps, warmup=a.warmup, seed=a.seed, order="randomized per pass", paired=True,
                    checkpoint_before_timed_copy=all(r["checkpointed"] for v in runs.values() for r in v),
                    preload_rows=n1, timed_rows=n2),
        rows_per_s=rate,
        rate_cv=cv,
        slowdown_pct={c: max(0.0, med[c]) for c in CANDIDATES},          # what drift.py reads
        slowdown_pct_raw=med,
        slowdown_ci95={k: boot_ci(v, seed=a.seed) for k, v in paired.items()},
        slowdown_runs=paired,
        slowdown_pct_all=med["C1+C2+C3"],
        wal_bytes_median={k: statistics.median(r["wal_bytes"] for r in v) for k, v in runs.items()},
        wal_extra_pct_median={k: statistics.median(v) for k, v in wal_extra.items()},
        index_bytes=runs["C1+C2+C3"][-1]["index_bytes"],
        orders=orders,
    )
    (OUT / "write_amp.json").write_text(json.dumps(out, indent=1))
    lines = ["# Write amplification of the candidate indexes\n",
             f"{a.reps} measured passes (+{a.warmup} warm-up), configurations in random order each pass, "
             f"CHECKPOINT before each timed COPY: {out['method']['checkpoint_before_timed_copy']}. "
             f"Timed load {n2:,} rows into a table preloaded with {n1:,}.\n",
             "| config | median rows/s | CV | slowdown % (median, paired) | 95% CI | extra WAL % |",
             "|---|---|---|---|---|---|",
             f"| none | {statistics.median(rate['none']):,.0f} | {cv['none']:.2f} | – | – | – |"]
    for k in paired:
        lo, hi = out["slowdown_ci95"][k]
        lines.append(f"| {k} | {statistics.median(rate[k]):,.0f} | {cv[k]:.2f} | {med[k]:.1f} | [{lo:.1f}, {hi:.1f}] | "
                     f"{out['wal_extra_pct_median'][k]:.1f} |")
    lines.append(f"\nIndex sizes after the load (bytes): {out['index_bytes']}\n")
    (OUT / "write_amp.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
