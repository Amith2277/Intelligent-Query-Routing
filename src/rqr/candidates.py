"""Candidate partial indexes (spec Section 8.1) and the match rule that says which queries a
candidate can serve. Rules read only features/predicates, so the router and advisor can apply
them to any incoming query without knowing which generator produced it."""
from __future__ import annotations

import re
from datetime import datetime, timedelta

from rqr.common import TIMESCALE

INCLUDE_C1 = ["usage_user", "usage_system", "usage_idle"]
CANDIDATES = ("C1", "C2", "C3")


def cutoff(ctx, hours: float = 24.0) -> datetime:
    return ctx.simulated_now - timedelta(hours=hours)


def _lit(dt: datetime) -> str:
    return f"TIMESTAMPTZ '{dt:%Y-%m-%d %H:%M:%S}+00'"


def ddl(cand: str, ctx) -> list[str]:
    """CREATE statements (TimescaleDB: one transaction per chunk, no CONCURRENTLY on hypertables)."""
    w = " WITH (timescaledb.transaction_per_chunk)" if TIMESCALE else ""
    cut = _lit(cutoff(ctx))
    if cand == "C1":
        return [f"CREATE INDEX adv_c1 ON cpu (hostname, time DESC) INCLUDE ({', '.join(INCLUDE_C1)}){w} WHERE time >= {cut}"]
    if cand == "C2":
        return [f"CREATE INDEX adv_c2 ON cpu (time DESC){w} WHERE usage_user > 80"]
    if cand == "C3":
        return [f"CREATE INDEX adv_c3 ON cpu (time DESC) INCLUDE (hostname, usage_user){w} WHERE time >= {cut}"]
    raise ValueError(cand)


def drop_ddl(cand: str) -> str:
    return f"DROP INDEX IF EXISTS adv_{cand.lower()}"


_THR = re.compile(r"usage_user\s*>\s*(\d+(?:\.\d+)?)")


def matches(cand: str, row, ctx) -> bool:
    """True if the candidate index can serve this query (row = pool row with features).
    Postgres uses a partial index only when the query's WHERE implies the index predicate,
    which holds for literal timestamps/thresholds (NOW()-based predicates would not)."""
    if row["dataset"] != "tsbs" or not row["eligible"]:
        return False
    recent = datetime.fromisoformat(row["lo_feat"]) >= cutoff(ctx)
    if cand == "C1":
        return bool(row["has_entity_filter"]) and recent
    if cand == "C2":
        m = _THR.search(row["sql_pg"])
        return bool(m) and float(m.group(1)) >= 80
    if cand == "C3":
        return (not row["has_entity_filter"]) and bool(row["has_limit"]) and bool(row["has_order_by"]) \
            and row["num_joins"] == 0 and recent
    raise ValueError(cand)


def matching(row, ctx) -> list[str]:
    return [c for c in CANDIDATES if matches(c, row, ctx)]
