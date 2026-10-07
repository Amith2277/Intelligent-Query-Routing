"""London Smart Meter: clean the raw CSVs in DuckDB, choose a fixed household subset, export
Parquet (cold, partitioned by day), load the last 30 days into Postgres (hot). Spec Section 2.3.

    python -m rqr.prep_london --csv-dir ~/rqr/data/london/raw --households 1000 --days 365
"""
from __future__ import annotations

import argparse
import shutil
from datetime import timedelta

import duckdb

from rqr.common import COLD, DATA, SPEC, TIMESCALE, build_context, open_cold, open_pg, save_context
from rqr.prep_common import duck_to_pg, verify_parity

RAW_COLS = ["LCLid", "stdorToU", "DateTime", "kwh_raw"]   # the partitioned release has these 4 columns only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--households", type=int, default=1000)
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    hot_days = SPEC["london"]["hot_days"]

    d = duckdb.connect(str(DATA / "london_work.duckdb"))
    d.execute("SET memory_limit='3GB'; SET threads=4; SET TimeZone='UTC'")
    d.execute(f"SET temp_directory='{DATA / '_spill'}'")
    names = ", ".join(f"'{c}'" for c in RAW_COLS)
    # header=false + filtering handles files with or without a header row; every column read as text
    d.execute(f"""CREATE OR REPLACE TABLE raw AS
        SELECT * FROM read_csv('{args.csv_dir}/*.csv', header=false, all_varchar=true,
                               names=[{names}], ignore_errors=true)
        WHERE LCLid <> 'LCLid' """)
    # the raw file has 'Null' strings, a trailing space in the kWh header, 7-digit fractional seconds
    d.execute("""CREATE OR REPLACE TABLE clean AS
        SELECT LCLid AS meter_id, stdorToU AS tariff,
               (TRY_CAST(substr(DateTime, 1, 19) AS TIMESTAMP)) AT TIME ZONE 'UTC' AS ts,
               TRY_CAST(trim(kwh_raw) AS DOUBLE) AS kwh
        FROM raw WHERE TRY_CAST(substr(DateTime, 1, 19) AS TIMESTAMP) IS NOT NULL""")
    max_ts = d.execute("SELECT max(ts) FROM clean").fetchone()[0]
    since = max_ts - timedelta(days=args.days)
    print("raw rows:", d.execute("SELECT count(*) FROM raw").fetchone()[0],
          "| clean:", d.execute("SELECT count(*) FROM clean").fetchone()[0], "| max ts:", max_ts)

    # households with readings in the final window, then a seeded sample
    d.execute(f"""CREATE OR REPLACE TABLE chosen AS
        SELECT meter_id FROM (SELECT DISTINCT meter_id FROM clean WHERE ts >= TIMESTAMPTZ '{since}')
        ORDER BY hash(meter_id || '{args.seed}') LIMIT {args.households}""")
    d.execute(f"""CREATE OR REPLACE TABLE meter AS
        SELECT meter_id, ts, kwh FROM clean WHERE ts >= TIMESTAMPTZ '{since}'
          AND meter_id IN (SELECT meter_id FROM chosen)""")
    d.execute("""CREATE OR REPLACE TABLE meter_info AS
        SELECT meter_id, any_value(tariff) AS tariff
        FROM clean WHERE meter_id IN (SELECT meter_id FROM chosen) GROUP BY meter_id""")
    n = d.execute("SELECT count(*), count(DISTINCT meter_id) FROM meter").fetchone()
    print(f"subset: {n[0]:,} readings from {n[1]} households since {since}")

    root = COLD / "meter"
    shutil.rmtree(root, ignore_errors=True)
    shutil.rmtree(COLD / "meter_info", ignore_errors=True)
    (COLD / "meter_info").mkdir(parents=True)
    d.execute(f"""COPY (SELECT *, CAST(ts AS DATE) AS dt FROM meter ORDER BY ts)
                  TO '{root}' (FORMAT PARQUET, PARTITION_BY (dt), COMPRESSION ZSTD, OVERWRITE_OR_IGNORE)""")
    d.execute(f"COPY meter_info TO '{COLD / 'meter_info' / 'meter_info.parquet'}' (FORMAT PARQUET)")

    now = d.execute("SELECT max(ts) FROM meter").fetchone()[0]
    cut = now - timedelta(days=hot_days)
    pg = open_pg()
    with pg.cursor() as c:
        c.execute("DROP TABLE IF EXISTS meter CASCADE")
        c.execute("DROP TABLE IF EXISTS meter_info CASCADE")
        c.execute("CREATE TABLE meter (meter_id text NOT NULL, ts timestamptz NOT NULL, kwh double precision)")
        c.execute("CREATE TABLE meter_info (meter_id text, tariff text)")
    tmp = DATA / "london_hot.csv"
    n_hot = duck_to_pg(d, pg, f"SELECT meter_id, ts, kwh FROM meter WHERE ts >= TIMESTAMPTZ '{cut}' ORDER BY ts", "meter", tmp)
    duck_to_pg(d, pg, "SELECT meter_id, tariff FROM meter_info", "meter_info", tmp)
    tmp.unlink(missing_ok=True)
    print(f"hot tier: {n_hot:,} readings (last {hot_days} days)")
    d.close()
    with pg.cursor() as c:
        if TIMESCALE:
            c.execute("SELECT create_hypertable('meter', 'ts', chunk_time_interval => INTERVAL '7 days', migrate_data => true, create_default_indexes => false)")
        c.execute("CREATE INDEX meter_ts ON meter (ts DESC)")
        c.execute("CREATE INDEX meter_id_ts ON meter (meter_id, ts DESC)")
        c.execute("ALTER TABLE meter_info ADD PRIMARY KEY (meter_id)")
        c.execute("ANALYZE")

    cold = open_cold()
    with pg.cursor() as cur:
        cur.execute("SELECT min(ts) FROM meter")
        hot_min = cur.fetchone()[0]
        lit = f"TIMESTAMPTZ '{hot_min:%Y-%m-%d %H:%M:%S}+00'"
        verify_parity(cur, cold, "meter", "ts", "meter_id", "coalesce(kwh, 0)", lit, lit)
    ctx = build_context("london", cold, pg)
    print("saved", save_context(ctx), "| rows:", ctx.table_rows)


if __name__ == "__main__":
    main()
