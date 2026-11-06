"""Shared configuration, connections and dataset contexts for the whole pipeline.

Everything path- or server-specific is read from environment variables so the same code
runs on the laptop (WSL2, native Postgres) and in a smoke-test sandbox.

    RQR_ROOT      project root (default ~/rqr); data/ and out/ live under it
    RQR_PG_DSN    libpq DSN of the hot tier
    RQR_TIMEOUT_S per-query timeout used by the harness (default 15 s for the 12-hour plan)
    RQR_TIMESCALE 1 if the hot tier has TimescaleDB (default 1)
"""
from __future__ import annotations

import json
import os
from datetime import date, datetime, timezone
from pathlib import Path

from rqr.features import DatasetContext

UTC = timezone.utc
ROOT = Path(os.environ.get("RQR_ROOT", str(Path.home() / "rqr")))
DATA = ROOT / "data"
COLD = DATA / "cold"
OUT = ROOT / "out"
POOLS = OUT / "pools"
PG_DSN = os.environ.get("RQR_PG_DSN", "host=localhost port=5432 dbname=rqr user=postgres password=password")
TIMEOUT_S = float(os.environ.get("RQR_TIMEOUT_S", "15"))
TIMESCALE = os.environ.get("RQR_TIMESCALE", "1") == "1"

for _d in (DATA, COLD, OUT, POOLS):
    _d.mkdir(parents=True, exist_ok=True)

DATASETS = ("tsbs", "tpch", "london")

# per dataset: time columns, entity columns, window used for the hot tier
SPEC = {
    "tsbs":   dict(time_cols={"time"}, entity_cols={"hostname"}, hot_days=7,
                   main_table="cpu", time_col="time", entity_col="hostname"),
    "tpch":   dict(time_cols={"o_orderdate", "l_shipdate"}, entity_cols={"o_custkey", "c_custkey"}, hot_days=90,
                   main_table="orders", time_col="o_orderdate", entity_col="o_custkey"),
    "london": dict(time_cols={"ts"}, entity_cols={"meter_id"}, hot_days=30,
                   main_table="meter", time_col="ts", entity_col="meter_id"),
}


# ----------------------------------------------------------------------------
# Connections
# ----------------------------------------------------------------------------
def open_cold(threads: int = 4, memory: str = "3GB", cold_dir: Path | None = None):
    """In-memory DuckDB with a view per Parquet dataset found on disk."""
    import duckdb
    cold_dir = Path(cold_dir or COLD)
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {threads}")
    con.execute(f"SET memory_limit = '{memory}'")
    con.execute("SET TimeZone = 'UTC'")
    spill = DATA / "_spill"
    spill.mkdir(exist_ok=True)
    con.execute(f"SET temp_directory = '{spill}'")
    con.execute("SET preserve_insertion_order = false")
    if (cold_dir / "cpu").exists():
        con.execute(f"CREATE VIEW cpu AS SELECT * FROM read_parquet('{cold_dir}/cpu/*/*.parquet', hive_partitioning=true)")
        con.execute(f"CREATE VIEW tags AS SELECT * FROM read_parquet('{cold_dir}/tags/*.parquet')")
    if (cold_dir / "meter").exists():
        con.execute(f"CREATE VIEW meter AS SELECT * FROM read_parquet('{cold_dir}/meter/*/*.parquet', hive_partitioning=true)")
        con.execute(f"CREATE VIEW meter_info AS SELECT * FROM read_parquet('{cold_dir}/meter_info/*.parquet')")
    if (cold_dir / "tpch").exists():
        for t in ("orders", "lineitem", "customer", "nation", "region", "part", "partsupp", "supplier"):
            f = cold_dir / "tpch" / t
            if f.exists():
                con.execute(f"CREATE VIEW {t} AS SELECT * FROM read_parquet('{f}/*.parquet')")
    return con


def open_pg(autocommit: bool = True):
    import psycopg2
    conn = psycopg2.connect(PG_DSN)
    conn.autocommit = autocommit
    with conn.cursor() as c:
        c.execute("SET TimeZone = 'UTC'")
    return conn


# ----------------------------------------------------------------------------
# Dataset contexts (the extractor needs data bounds, entity counts, row counts)
# ----------------------------------------------------------------------------
def _as_dt(v) -> datetime:
    if isinstance(v, datetime):
        return v.astimezone(UTC) if v.tzinfo else v.replace(tzinfo=UTC)
    if isinstance(v, date):
        return datetime(v.year, v.month, v.day, tzinfo=UTC)
    raise TypeError(type(v))


def build_context(dataset: str, cold, pg) -> DatasetContext:
    s = SPEC[dataset]
    t, c, tab = s["time_col"], s["entity_col"], s["main_table"]
    lo, hi = cold.execute(f"SELECT min({t}), max({t}) FROM {tab}").fetchone()
    rows = {tab: cold.execute(f"SELECT count(*) FROM {tab}").fetchone()[0]}
    if dataset == "tsbs":
        n_ent = cold.execute("SELECT count(DISTINCT hostname) FROM tags").fetchone()[0]
        rows["tags"] = n_ent
    elif dataset == "london":
        n_ent = cold.execute("SELECT count(DISTINCT meter_id) FROM meter_info").fetchone()[0]
        rows["meter_info"] = n_ent
    else:
        n_ent = cold.execute("SELECT count(*) FROM customer").fetchone()[0]
        rows["lineitem"] = cold.execute("SELECT count(*) FROM lineitem").fetchone()[0]
        rows["customer"] = n_ent
    with pg.cursor() as cur:
        cur.execute(f"SELECT min({t}) FROM {tab}")
        hot_min = cur.fetchone()[0]
    return DatasetContext(
        name=dataset, time_cols=frozenset(s["time_cols"]), entity_cols=frozenset(s["entity_cols"]),
        data_start=_as_dt(lo), simulated_now=_as_dt(hi), total_entities=int(n_ent),
        table_rows=rows, hot_min_time=_as_dt(hot_min))


def save_context(ctx: DatasetContext) -> Path:
    d = dict(name=ctx.name, time_cols=sorted(ctx.time_cols), entity_cols=sorted(ctx.entity_cols),
             data_start=ctx.data_start.isoformat(), simulated_now=ctx.simulated_now.isoformat(),
             total_entities=ctx.total_entities, table_rows=ctx.table_rows,
             hot_min_time=ctx.hot_min_time.isoformat() if ctx.hot_min_time else None)
    p = OUT / f"ctx_{ctx.name}.json"
    p.write_text(json.dumps(d, indent=1))
    return p


def load_context(dataset: str) -> DatasetContext:
    d = json.loads((OUT / f"ctx_{dataset}.json").read_text())
    return DatasetContext(
        name=d["name"], time_cols=frozenset(d["time_cols"]), entity_cols=frozenset(d["entity_cols"]),
        data_start=datetime.fromisoformat(d["data_start"]), simulated_now=datetime.fromisoformat(d["simulated_now"]),
        total_entities=d["total_entities"], table_rows=d["table_rows"],
        hot_min_time=datetime.fromisoformat(d["hot_min_time"]) if d["hot_min_time"] else None)


def _cold_bounds(dataset: str):
    """(min time, max time, main-table rows) from the cold tier, or None if it cannot be read."""
    s = SPEC[dataset]
    try:
        cold = open_cold()
        lo, hi = cold.execute(f"SELECT min({s['time_col']}), max({s['time_col']}) FROM {s['main_table']}").fetchone()
        n = cold.execute(f"SELECT count(*) FROM {s['main_table']}").fetchone()[0]
        return _as_dt(lo), _as_dt(hi), int(n)
    except Exception:
        return None


def get_context(dataset: str, verify: bool = True) -> DatasetContext:
    """Cached context. Computed from the live tiers if missing, and rebuilt if the cold tier no longer
    matches it (data reloaded since). If the cold tier cannot be read, the cache is used as is."""
    p = OUT / f"ctx_{dataset}.json"
    if p.exists():
        ctx = load_context(dataset)
        live = _cold_bounds(dataset) if verify else None
        if live is None or live == (ctx.data_start, ctx.simulated_now, ctx.table_rows.get(SPEC[dataset]["main_table"])):
            return ctx
        print(f"[context] {p.name} is stale (cache {ctx.data_start}..{ctx.simulated_now}, "
              f"cold tier {live[0]}..{live[1]}); rebuilding", flush=True)
    save_context(build_context(dataset, open_cold(), open_pg()))
    return load_context(dataset)
