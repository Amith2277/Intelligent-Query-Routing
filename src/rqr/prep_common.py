"""Helpers shared by the three dataset loaders: DuckDB<->Postgres attach, parity, trimming."""
from __future__ import annotations

import re

from rqr.common import PG_DSN, TIMESCALE


def pg_to_csv(conn, select_sql: str, path) -> None:
    """Stream a Postgres query to a CSV file with COPY (fast, constant memory). Used instead of
    DuckDB's postgres extension so the pipeline has no extension-download dependency."""
    with conn.cursor() as c, open(path, "wb") as f:
        c.copy_expert(f"COPY ({select_sql}) TO STDOUT WITH (FORMAT csv)", f)


def csv_to_pg(conn, table: str, path, columns: str = "") -> None:
    with conn.cursor() as c, open(path, "rb") as f:
        c.copy_expert(f"COPY {table} {columns} FROM STDIN WITH (FORMAT csv)", f)


def duck_to_pg(duck, conn, select_sql: str, table: str, tmp) -> int:
    """DuckDB query -> CSV -> Postgres COPY into an existing table. Returns rows loaded."""
    duck.execute(f"COPY ({select_sql}) TO '{tmp}' (FORMAT csv, HEADER false)")
    csv_to_pg(conn, table, tmp)
    with conn.cursor() as c:
        c.execute(f"SELECT count(*) FROM {table}")
        return c.fetchone()[0]


PARITY_SQL = """
SELECT CAST({tcol} AS DATE)                              AS d,
       COUNT(*)                                          AS n,
       COUNT(DISTINCT {entity})                          AS n_entities,
       CAST(EXTRACT(EPOCH FROM MIN({tcol})) AS BIGINT)   AS t_min,
       CAST(EXTRACT(EPOCH FROM MAX({tcol})) AS BIGINT)   AS t_max,
       SUM(CAST(FLOOR({metric} * 1000000) AS BIGINT))    AS checksum
FROM {table}
WHERE {tcol} >= {since}
GROUP BY 1 ORDER BY 1
"""


def verify_parity(pg_cur, duck, table, tcol, entity, metric, since_pg, since_duck):
    """Per-day row count, entity count, time bounds and an exact integer checksum must match."""
    qp = PARITY_SQL.format(table=table, tcol=tcol, entity=entity, metric=metric, since=since_pg)
    qd = PARITY_SQL.format(table=table, tcol=tcol, entity=entity, metric=metric, since=since_duck)
    pg_cur.execute(qp)
    hot = [tuple(map(str, r)) for r in pg_cur.fetchall()]
    cold = [tuple(map(str, r)) for r in duck.execute(qd).fetchall()]
    if hot != cold:
        diff = sorted(set(hot) ^ set(cold))[:6]
        raise RuntimeError(f"Parity FAILED on {table}: first differing rows {diff}")
    print(f"parity ok: {table}, {len(hot)} days, {sum(int(r[1]) for r in hot):,} rows")


def trim_hot(conn, table: str, tcol: str, cutoff_iso: str):
    """Drop everything older than cutoff from the hot tier. Never uses a retention policy
    (its job compares against the wall clock, and the data's clock is in the past)."""
    with conn.cursor() as c:
        if TIMESCALE:
            c.execute(f"SELECT drop_chunks('{table}', older_than => TIMESTAMPTZ '{cutoff_iso}')")
        else:
            c.execute(f"DELETE FROM {table} WHERE {tcol} < TIMESTAMPTZ '{cutoff_iso}'")
    old = conn.autocommit
    conn.autocommit = True
    with conn.cursor() as c:
        c.execute(f"VACUUM ANALYZE {table}")
    conn.autocommit = old


def safe_ident(s: str) -> str:
    assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s), s
    return s
