"""Write amplification of the candidate indexes (spec Section 8.4).

Loads the last simulated day of cpu rows (read from the cold Parquet) into a scratch table that
already holds the day before, under 0 / 1 / 2 / 3 candidate indexes, 3 repeats each, and reports
rows/s and the slowdown per configuration. Output: out/write_amp.json, which drift.py reads as
the index cost term. Takes a few minutes.

    python -m rqr.measure_write_amp
"""
from __future__ import annotations

import io
import json
import statistics
import time
from datetime import timedelta

from rqr.candidates import CANDIDATES, ddl
from rqr.common import OUT, TIMESCALE, get_context, open_cold, open_pg

COLS = ["time", "hostname", "usage_user", "usage_system", "usage_idle", "usage_nice", "usage_iowait",
        "usage_irq", "usage_softirq", "usage_steal", "usage_guest", "usage_guest_nice"]
CONFIGS = [(), ("C1",), ("C2",), ("C3",), ("C1", "C2"), ("C1", "C2", "C3")]


def csv_of(cold, lo, hi) -> bytes:
    f = io.BytesIO()
    rows = cold.execute(
        f"SELECT {', '.join(COLS)} FROM cpu WHERE time >= TIMESTAMPTZ '{lo:%Y-%m-%d %H:%M:%S}+00' "
        f"AND time < TIMESTAMPTZ '{hi:%Y-%m-%d %H:%M:%S}+00' AND dt BETWEEN DATE '{lo:%Y-%m-%d}' AND DATE '{hi:%Y-%m-%d}' "
        f"ORDER BY time").fetchall()
    for r in rows:
        f.write((",".join("" if v is None else (f"{v:%Y-%m-%d %H:%M:%S}+00" if hasattr(v, "year") else str(v)) for v in r) + "\n").encode())
    return f.getvalue(), len(rows)


def run_once(pg, ctx, day1: bytes, day2: bytes, n2: int, cands) -> float:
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
        t0 = time.perf_counter()
        c.copy_expert(f"COPY scratch_cpu ({', '.join(COLS)}) FROM STDIN WITH (FORMAT csv)", io.BytesIO(day2))
        dt = time.perf_counter() - t0
    return n2 / dt


def main():
    ctx = get_context("tsbs")
    cold, pg = open_cold(), open_pg()
    end = ctx.simulated_now + timedelta(seconds=1)
    d2_lo, d1_lo = end - timedelta(hours=24), end - timedelta(hours=48)
    day1, n1 = csv_of(cold, d1_lo, d2_lo)
    day2, n2 = csv_of(cold, d2_lo, end)
    print(f"preload {n1:,} rows, timed load {n2:,} rows")
    res = {}
    for cands in CONFIGS:
        rates = [run_once(pg, ctx, day1, day2, n2, cands) for _ in range(3)]
        res["+".join(cands) or "none"] = rates
        print(f"{'+'.join(cands) or 'none':12s} median {statistics.median(rates):,.0f} rows/s  runs {[f'{r:,.0f}' for r in rates]}")
    base = statistics.median(res["none"])
    slow = {c: max(0.0, (1 - statistics.median(res[c]) / base) * 100) for c in CANDIDATES}
    with pg.cursor() as c:
        c.execute("DROP TABLE IF EXISTS scratch_cpu CASCADE")
    out = dict(rows_per_s=res, slowdown_pct=slow, slowdown_pct_all=(1 - statistics.median(res["C1+C2+C3"]) / base) * 100)
    (OUT / "write_amp.json").write_text(json.dumps(out, indent=1))
    print("slowdown per index (%):", {k: round(v, 1) for k, v in slow.items()}, "| all three:", round(out["slowdown_pct_all"], 1))


if __name__ == "__main__":
    main()
