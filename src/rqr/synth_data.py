"""SMOKE-TEST data: tiny synthetic versions of the three datasets so the whole pipeline
(prep -> pools -> labels -> models -> advisor -> replay) can be validated in minutes before the
real 12-hour run. Not used for any reported result.

    RQR_TIMESCALE=0 python -m rqr.synth_data          # on plain Postgres
    RQR_TIMESCALE=1 python -m rqr.synth_data          # on TimescaleDB
"""
from __future__ import annotations

import io
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

from rqr.common import DATA, TIMESCALE, open_pg
from rqr import prep_tsbs

METRICS = prep_tsbs.METRICS


def make_tsbs(days=30, step_s=600, hosts=100, seed=1):
    rng = np.random.default_rng(seed)
    pg = open_pg()
    t0 = datetime(2026, 8, 2, tzinfo=timezone.utc)
    n_t = days * 86400 // step_s
    times = [t0 + timedelta(seconds=i * step_s) for i in range(n_t)]
    with pg.cursor() as c:
        c.execute("DROP TABLE IF EXISTS cpu CASCADE; DROP TABLE IF EXISTS tags CASCADE")
        c.execute("""CREATE TABLE tags (id int primary key, hostname text, region text, datacenter text, rack text,
                     os text, arch text, team text, service text, service_version text, service_environment text)""")
        c.execute("CREATE TABLE cpu (time timestamptz NOT NULL, hostname text, " +
                  ", ".join(f"{m} double precision" for m in METRICS) + ")")
        regions = ["us-east-1", "us-west-1", "eu-west-1", "ap-south-1"]
        for h in range(hosts):
            c.execute("INSERT INTO tags VALUES (%s,%s,%s,'dc','r','Ubuntu16.04LTS','x64','SF','1','1','production')",
                      (h, f"host_{h}", regions[h % 4]))
        if not TIMESCALE:
            c.execute("""CREATE OR REPLACE FUNCTION time_bucket(interval, timestamptz) RETURNS timestamptz AS
                      $$ SELECT date_bin($1, $2, TIMESTAMPTZ '2000-01-03 00:00:00+00') $$ LANGUAGE sql IMMUTABLE""")
        else:
            c.execute("SELECT create_hypertable('cpu','time',chunk_time_interval=>INTERVAL '12 hours', create_default_indexes=>false)")
    buf = io.StringIO()
    for h in range(hosts):
        base = rng.uniform(10, 60)
        walk = np.clip(base + np.cumsum(rng.normal(0, 3, n_t)), 0, 100)
        spike = rng.random(n_t) < 0.01
        walk = np.where(spike, rng.uniform(85, 100, n_t), walk)
        cols = [walk] + [np.clip(rng.normal(30, 15, n_t), 0, 100) for _ in METRICS[1:]]
        for i, t in enumerate(times):
            buf.write(f"{t:%Y-%m-%d %H:%M:%S}+00,host_{h}," + ",".join(f"{col[i]:.6f}" for col in cols) + "\n")
    buf.seek(0)
    with pg.cursor() as c:
        c.copy_expert("COPY cpu FROM STDIN WITH (FORMAT csv)", buf)
        c.execute("CREATE INDEX cpu_time ON cpu (time DESC)")
        c.execute("CREATE INDEX cpu_host_time ON cpu (hostname, time DESC)")
        c.execute("ANALYZE cpu")
    print(f"tsbs-like: {hosts} hosts x {n_t} steps = {hosts * n_t:,} rows")


def make_london_csv(meters=150, days=90, seed=2):
    rng = np.random.default_rng(seed)
    raw = DATA / "london" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in raw.glob("*.csv"):
        f.unlink()
    end = datetime(2014, 2, 28, 0, 0, tzinfo=timezone.utc)
    n = days * 48
    for part in range(3):
        lines = []
        for m in range(part * meters // 3, (part + 1) * meters // 3):
            tariff = "ToU" if m % 3 == 0 else "Std"
            use = rng.gamma(2.0, 0.15, n)
            for i in range(n):
                t = end - timedelta(minutes=30 * (n - 1 - i))
                v = "Null" if rng.random() < 0.002 else f"{use[i]:.3f}"
                lines.append(f"MAC{m:06d},{tariff},{t:%Y-%m-%d %H:%M:%S}.0000000, {v}")
        header = "LCLid,stdorToU,DateTime,KWH/hh (per half hour)\n" if part == 0 else ""
        (raw / f"part_{part}.csv").write_text(header + "\n".join(lines) + "\n")
    print(f"london-like CSVs in {raw}")


def make_tpch_src(n_orders=40_000, seed=3):
    """Tiny TPC-H-shaped tables (same columns/types as dbgen) for smoke tests when the DuckDB
    tpch extension cannot be downloaded."""
    import duckdb
    rng = np.random.default_rng(seed)
    src = DATA / "tpch_src.duckdb"
    src.unlink(missing_ok=True)
    d = duckdb.connect(str(src))
    ncust = 1500
    d.execute("CREATE TABLE region AS SELECT i AS r_regionkey, 'R'||i AS r_name, 'c' AS r_comment FROM range(5) t(i)")
    d.execute("CREATE TABLE nation AS SELECT i AS n_nationkey, 'N'||i AS n_name, i%5 AS n_regionkey, 'c' AS n_comment FROM range(25) t(i)")
    d.execute("CREATE TABLE supplier AS SELECT i AS s_suppkey, 'S'||i AS s_name, 'a' AS s_address, i%25 AS s_nationkey, 'p' AS s_phone, CAST(100.5 AS DECIMAL(15,2)) AS s_acctbal, 'c' AS s_comment FROM range(1,101) t(i)")
    d.execute(f"CREATE TABLE customer AS SELECT i AS c_custkey, 'C'||i AS c_name, 'a' AS c_address, i%25 AS c_nationkey, 'p' AS c_phone, CAST(10.5 AS DECIMAL(15,2)) AS c_acctbal, 'm' AS c_mktsegment, 'c' AS c_comment FROM range(1,{ncust+1}) t(i)")
    d.execute("CREATE TABLE part AS SELECT i AS p_partkey, 'P'||i AS p_name, 'm' AS p_mfgr, 'b' AS p_brand, 't' AS p_type, i%50 AS p_size, 'c' AS p_container, CAST(9.5 AS DECIMAL(15,2)) AS p_retailprice, 'c' AS p_comment FROM range(1,501) t(i)")
    d.execute("CREATE TABLE partsupp AS SELECT i AS ps_partkey, 1 AS ps_suppkey, 10 AS ps_availqty, CAST(5.5 AS DECIMAL(15,2)) AS ps_supplycost, 'c' AS ps_comment FROM range(1,501) t(i)")
    days = (datetime(1998, 8, 2) - datetime(1992, 1, 1)).days
    od = [datetime(1992, 1, 1) + timedelta(days=int(x)) for x in rng.integers(0, days + 1, n_orders)]
    od[0] = datetime(1998, 8, 2)
    import pandas as pd
    orders = pd.DataFrame({"o_orderkey": np.arange(1, n_orders + 1), "o_custkey": rng.integers(1, ncust + 1, n_orders),
                           "o_orderstatus": "O", "o_totalprice": np.round(rng.uniform(1000, 400000, n_orders), 2),
                           "o_orderdate": pd.to_datetime(od), "o_orderpriority": rng.choice(["1-URGENT", "2-HIGH", "3-MEDIUM"], n_orders),
                           "o_clerk": "k", "o_shippriority": 0, "o_comment": "c"})
    n_li = n_orders * 4
    ok = rng.integers(1, n_orders + 1, n_li)
    ship = pd.to_datetime(od)[ok - 1] + pd.to_timedelta(rng.integers(1, 120, n_li), unit="D")
    li = pd.DataFrame({"l_orderkey": ok, "l_partkey": rng.integers(1, 501, n_li), "l_suppkey": 1, "l_linenumber": 1,
                       "l_quantity": np.round(rng.uniform(1, 50, n_li), 2), "l_extendedprice": np.round(rng.uniform(900, 90000, n_li), 2),
                       "l_discount": np.round(rng.uniform(0, 0.1, n_li), 2), "l_tax": 0.05, "l_returnflag": "N", "l_linestatus": "O",
                       "l_shipdate": ship, "l_commitdate": ship - pd.to_timedelta(rng.integers(-10, 10, n_li), unit="D"),
                       "l_receiptdate": ship + pd.to_timedelta(rng.integers(1, 30, n_li), unit="D"),
                       "l_shipinstruct": "x", "l_shipmode": "AIR", "l_comment": "c"})
    d.register("o_df", orders); d.register("l_df", li)
    d.execute("CREATE TABLE orders AS SELECT o_orderkey::BIGINT o_orderkey, o_custkey::INTEGER o_custkey, o_orderstatus, o_totalprice::DECIMAL(15,2) o_totalprice, CAST(o_orderdate AS DATE) o_orderdate, o_orderpriority, o_clerk, o_shippriority::INTEGER o_shippriority, o_comment FROM o_df")
    d.execute("CREATE TABLE lineitem AS SELECT l_orderkey::BIGINT l_orderkey, l_partkey::INTEGER l_partkey, l_suppkey::INTEGER l_suppkey, l_linenumber::INTEGER l_linenumber, l_quantity::DECIMAL(15,2) l_quantity, l_extendedprice::DECIMAL(15,2) l_extendedprice, l_discount::DECIMAL(15,2) l_discount, l_tax::DECIMAL(15,2) l_tax, l_returnflag, l_linestatus, CAST(l_shipdate AS DATE) l_shipdate, CAST(l_commitdate AS DATE) l_commitdate, CAST(l_receiptdate AS DATE) l_receiptdate, l_shipinstruct, l_shipmode, l_comment FROM l_df")
    return d


if __name__ == "__main__":
    make_tsbs()
    prep_tsbs.main()
    make_london_csv()
    from rqr import prep_london, prep_tpch
    sys.argv = ["prep_london", "--csv-dir", str(DATA / "london" / "raw"), "--households", "100", "--days", "90"]
    prep_london.main()
    prep_tpch.build(make_tpch_src())
