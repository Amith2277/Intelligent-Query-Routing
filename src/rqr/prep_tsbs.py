"""Finish the TSBS hot/cold build AFTER tsbs_load_timescaledb has filled Postgres.

    python -m rqr.prep_tsbs            # export to Parquet, verify parity, trim hot tier, save context

Steps (spec Section 2.1 / 2.4 / 2.5):
  1. make sure cpu has a hostname column (denormalise from tags if the loader did not)
  2. export cpu (partitioned by dt) and tags to Parquet
  3. parity check, full data, hot vs cold
  4. trim the hot tier to the last 7 days, parity check again on the retained window
  5. record SIMULATED_NOW and hot_min_time in out/ctx_tsbs.json
"""
from __future__ import annotations

import shutil
import sys
from datetime import timedelta

import duckdb

from rqr.common import COLD, DATA, build_context, open_cold, open_pg, save_context, SPEC
from rqr.prep_common import pg_to_csv, trim_hot, verify_parity

METRICS = ["usage_user", "usage_system", "usage_idle", "usage_nice", "usage_iowait",
           "usage_irq", "usage_softirq", "usage_steal", "usage_guest", "usage_guest_nice"]


def ensure_hostname(conn):
    with conn.cursor() as c:
        c.execute("SELECT 1 FROM information_schema.columns WHERE table_name='cpu' AND column_name='hostname'")
        if c.fetchone():
            return
        print("cpu has no hostname column: denormalising from tags (a few minutes)...", flush=True)
        c.execute("ALTER TABLE cpu ADD COLUMN hostname text")
        c.execute("UPDATE cpu SET hostname = t.hostname FROM tags t WHERE cpu.tags_id = t.id")
        c.execute("CREATE INDEX IF NOT EXISTS cpu_hostname_time ON cpu (hostname, time DESC)")


def export_parquet(hot_days: int = 7):
    conn = open_pg()
    ensure_hostname(conn)
    out = COLD / "cpu"
    if out.exists():
        shutil.rmtree(out)
    shutil.rmtree(COLD / "tags", ignore_errors=True)
    (COLD / "tags").mkdir(parents=True, exist_ok=True)
    d = duckdb.connect(":memory:")
    d.execute("SET memory_limit='3GB'; SET threads=4; SET TimeZone='UTC'")
    d.execute(f"SET temp_directory='{DATA / '_spill'}'")
    cols = ", ".join(["time", "hostname"] + METRICS)
    tmp = DATA / "tsbs_export.csv"
    print("streaming cpu out of Postgres...", flush=True)
    pg_to_csv(conn, f"SELECT {cols} FROM cpu", tmp)
    print("writing Parquet (partitioned by day)...", flush=True)
    types = "{'time': 'TIMESTAMPTZ', 'hostname': 'VARCHAR', " + ", ".join(f"'{m}': 'DOUBLE'" for m in METRICS) + "}"
    d.execute(f"""COPY (SELECT *, CAST(time AS DATE) AS dt FROM read_csv('{tmp}', header=false, columns={types})
                        ORDER BY time)
                  TO '{out}' (FORMAT PARQUET, PARTITION_BY (dt), COMPRESSION ZSTD, OVERWRITE_OR_IGNORE)""")
    tags_csv = DATA / "tags_export.csv"
    pg_to_csv(conn, "SELECT id, hostname, region, datacenter, rack, os, arch, team, service, "
                    "service_version, service_environment FROM tags", tags_csv)
    d.execute(f"""COPY (SELECT * FROM read_csv('{tags_csv}', header=false, all_varchar=true,
                        columns={{'id':'VARCHAR','hostname':'VARCHAR','region':'VARCHAR','datacenter':'VARCHAR','rack':'VARCHAR',
                                 'os':'VARCHAR','arch':'VARCHAR','team':'VARCHAR','service':'VARCHAR',
                                 'service_version':'VARCHAR','service_environment':'VARCHAR'}}))
                  TO '{COLD / "tags" / "tags.parquet"}' (FORMAT PARQUET)""")
    tmp.unlink(missing_ok=True)
    tags_csv.unlink(missing_ok=True)
    d.close()
    return conn


def main():
    conn = export_parquet()
    cold = open_cold()
    with conn.cursor() as cur:
        print("parity on the full data (before trimming)...")
        verify_parity(cur, cold, "cpu", "time", "hostname", "usage_user", "'-infinity'::timestamptz",
                      "'-infinity'::timestamptz")
        cur.execute("SELECT max(time) FROM cpu")
        now = cur.fetchone()[0]
    cutoff = (now - timedelta(days=SPEC["tsbs"]["hot_days"])).strftime("%Y-%m-%d %H:%M:%S+00")
    print(f"SIMULATED_NOW = {now}; trimming hot tier to data newer than {cutoff}")
    trim_hot(conn, "cpu", "time", cutoff)
    with conn.cursor() as cur:
        cur.execute("SELECT min(time) FROM cpu")
        hot_min = cur.fetchone()[0]
        print(f"hot_min_time = {hot_min}")
        verify_parity(cur, cold, "cpu", "time", "hostname", "usage_user",
                      f"TIMESTAMPTZ '{hot_min:%Y-%m-%d %H:%M:%S}+00'", f"TIMESTAMPTZ '{hot_min:%Y-%m-%d %H:%M:%S}+00'")
    ctx = build_context("tsbs", cold, conn)
    print("saved", save_context(ctx), "| rows:", ctx.table_rows, "| entities:", ctx.total_entities)


if __name__ == "__main__":
    sys.exit(main())
