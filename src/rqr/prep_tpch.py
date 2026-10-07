"""TPC-H: generate with DuckDB's built-in dbgen, export Parquet (cold), load the 90-day
window into Postgres (hot). Spec Section 2.2.

    python -m rqr.prep_tpch --sf 1          # the 12-hour plan (SF10 = pass --sf 10 if you have time)

DuckDB's tpch extension embeds the official TPC-H dbgen code, so no separate tool download
or registration is needed.
"""
from __future__ import annotations

import argparse
import shutil
from datetime import timedelta

import duckdb

from rqr.common import COLD, DATA, SPEC, build_context, open_cold, open_pg, save_context
from rqr.prep_common import duck_to_pg, verify_parity

TABLES = ["region", "nation", "supplier", "customer", "part", "partsupp", "orders", "lineitem"]
SORT = {"orders": "o_orderdate", "lineitem": "l_shipdate"}


DDL = {
 "region": "r_regionkey int, r_name text, r_comment text",
 "nation": "n_nationkey int, n_name text, n_regionkey int, n_comment text",
 "supplier": "s_suppkey int, s_name text, s_address text, s_nationkey int, s_phone text, s_acctbal numeric(15,2), s_comment text",
 "customer": "c_custkey int, c_name text, c_address text, c_nationkey int, c_phone text, c_acctbal numeric(15,2), c_mktsegment text, c_comment text",
 "part": "p_partkey int, p_name text, p_mfgr text, p_brand text, p_type text, p_size int, p_container text, p_retailprice numeric(15,2), p_comment text",
 "partsupp": "ps_partkey int, ps_suppkey int, ps_availqty int, ps_supplycost numeric(15,2), ps_comment text",
 "orders": "o_orderkey bigint, o_custkey int, o_orderstatus text, o_totalprice numeric(15,2), o_orderdate date, o_orderpriority text, o_clerk text, o_shippriority int, o_comment text",
 "lineitem": "l_orderkey bigint, l_partkey int, l_suppkey int, l_linenumber int, l_quantity numeric(15,2), l_extendedprice numeric(15,2), l_discount numeric(15,2), l_tax numeric(15,2), l_returnflag text, l_linestatus text, l_shipdate date, l_commitdate date, l_receiptdate date, l_shipinstruct text, l_shipmode text, l_comment text",
}


def generate(sf: float, tbl_dir: str | None):
    """Fill data/tpch_src.duckdb with the 8 TPC-H tables: via DuckDB's built-in dbgen, or from
    the .tbl files written by the official dbgen binary (--tbl-dir)."""
    src = DATA / "tpch_src.duckdb"
    src.unlink(missing_ok=True)
    d = duckdb.connect(str(src))
    d.execute("SET memory_limit='3GB'; SET threads=4")
    d.execute(f"SET temp_directory='{DATA / '_spill'}'")
    if tbl_dir:
        types = {"int": "INTEGER", "bigint": "BIGINT", "text": "VARCHAR", "date": "DATE", "numeric(15,2)": "DECIMAL(15,2)"}
        for t in TABLES:     # official dbgen: pipe-delimited, one trailing '|' on every line
            cols = [c.split(" ", 1) for c in DDL[t].split(", ")]
            spec = ", ".join(f"'{n}': '{types[ty]}'" for n, ty in cols)
            d.execute(f"CREATE TABLE {t} AS SELECT {', '.join(n for n, _ in cols)} FROM read_csv("
                      f"'{tbl_dir}/{t}.tbl', delim='|', header=false, columns={{{spec}, 'trailing': 'VARCHAR'}})")
    else:
        d.execute("INSTALL tpch; LOAD tpch;")
        print(f"dbgen sf={sf} ...", flush=True)
        d.execute(f"CALL dbgen(sf={sf})")
    return d


def build(d):
    hot_days = SPEC["tpch"]["hot_days"]
    root = COLD / "tpch"
    shutil.rmtree(root, ignore_errors=True)
    for t in TABLES:
        (root / t).mkdir(parents=True)
        order = f"ORDER BY {SORT[t]}" if t in SORT else ""
        d.execute(f"COPY (SELECT * FROM {t} {order}) TO '{root / t / 'data.parquet'}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        print("  cold:", t, d.execute(f"SELECT count(*) FROM {t}").fetchone()[0], "rows", flush=True)

    now = d.execute("SELECT max(o_orderdate) FROM orders").fetchone()[0]
    cut = now - timedelta(days=hot_days)
    print(f"SIMULATED_NOW = {now}; hot window = o_orderdate >= {cut}")

    pg = open_pg()
    with pg.cursor() as c:
        for t in TABLES:
            c.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
            c.execute(f"CREATE TABLE {t} ({DDL[t]})")
    tmp = DATA / "tpch_hot.csv"
    sel = {t: f"SELECT * FROM {t}" for t in TABLES}
    sel["orders"] = f"SELECT * FROM orders WHERE o_orderdate >= DATE '{cut}'"
    sel["lineitem"] = (f"SELECT * FROM lineitem WHERE l_orderkey IN "
                       f"(SELECT o_orderkey FROM orders WHERE o_orderdate >= DATE '{cut}')")
    for t in TABLES:
        n = duck_to_pg(d, pg, sel[t], t, tmp)
        print("  hot:", t, f"{n:,}", "rows", flush=True)
    tmp.unlink(missing_ok=True)
    d.close()

    # hot tier baseline physical design (the advisor-free reference)
    with pg.cursor() as c:
        for ddl in ["ALTER TABLE customer ADD PRIMARY KEY (c_custkey)",
                    "ALTER TABLE orders ADD PRIMARY KEY (o_orderkey)",
                    "CREATE INDEX orders_orderdate ON orders (o_orderdate)",
                    "CREATE INDEX orders_custkey ON orders (o_custkey, o_orderdate DESC)",
                    "CREATE INDEX lineitem_orderkey ON lineitem (l_orderkey)"]:
            c.execute(ddl)
        c.execute("ANALYZE")

    cold = open_cold()
    with pg.cursor() as cur:
        cur.execute("SELECT min(o_orderdate) FROM orders")
        hot_min = cur.fetchone()[0]
        verify_parity(cur, cold, "orders", "o_orderdate", "o_custkey", "o_totalprice",
                      f"DATE '{hot_min}'", f"DATE '{hot_min}'")
    ctx = build_context("tpch", cold, pg)
    print("saved", save_context(ctx), "| rows:", ctx.table_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sf", type=float, default=1.0)
    ap.add_argument("--tbl-dir", default=None, help="use .tbl files from the official dbgen instead of DuckDB's")
    args = ap.parse_args()
    build(generate(args.sf, args.tbl_dir))


if __name__ == "__main__":
    main()
