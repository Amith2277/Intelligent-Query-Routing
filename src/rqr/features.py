"""Feature extraction + canonicalization for the query router (spec v3, Section 4).

Tested against sqlglot 30.x. Pure AST work: no database round trips.
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import sqlglot
from sqlglot import exp


# ----------------------------------------------------------------------------
# Per-dataset context. Every value here comes from the loaded data (Section 2),
# never from hardcoded guesses.
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetContext:
    name: str
    time_cols: frozenset[str]          # e.g. {"time"}; TPC-H: {"o_orderdate", "l_shipdate"}
    entity_cols: frozenset[str]        # e.g. {"hostname"}; London: {"meter_id"}
    data_start: datetime               # MIN(time) over the full (cold) dataset, UTC-aware
    simulated_now: datetime            # MAX(time) over the full dataset, UTC-aware
    total_entities: int
    table_rows: dict[str, int]         # catalog row counts, refreshed at startup
    hot_min_time: datetime | None = None  # MIN(time) actually present on the hot tier

    @property
    def span_hours(self) -> float:
        return (self.simulated_now - self.data_start).total_seconds() / 3600.0


FEATURE_NAMES = [
    "time_range_span_hours",      # 1
    "window_end_age_hours",       # 2  SIMULATED_NOW - upper bound
    "has_time_filter",            # 3
    "has_aggregation",            # 4
    "num_aggregates",             # 5
    "has_group_by",               # 6
    "num_group_keys",             # 7
    "has_time_bucket",            # 8
    "has_entity_filter",          # 9
    "entities_filtered",          # 10
    "projected_columns_count",    # 11
    "num_joins",                  # 12
    "has_order_by",               # 13
    "has_limit",                  # 14
    "limit_clause_value",         # 15 (-1.0 when no LIMIT)
    "estimated_selectivity",      # 16
    "log_est_rows_scanned",       # 17
    "has_supporting_index",       # 18 (filled by the router from advisor state)
    "extraction_fallback_used",   # 19
]

AGG_TYPES = (exp.Count, exp.Avg, exp.Sum, exp.Min, exp.Max, exp.Quantile,
             exp.PercentileCont, exp.PercentileDisc, exp.Stddev, exp.Variance)

_UNIT_SECONDS = {
    "second": 1, "minute": 60, "hour": 3600, "day": 86400,
    "week": 7 * 86400, "month": 30 * 86400, "year": 365 * 86400,
}


def _utc(dt: datetime) -> datetime:
    """Every timestamp in the pipeline is tz-aware UTC. Naive input is treated as UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _interval_seconds(node: exp.Interval) -> float | None:
    """Handles INTERVAL '3 day', INTERVAL '3' DAY, INTERVAL 3 DAYS, INTERVAL '2 weeks'."""
    raw = node.this.name if isinstance(node.this, exp.Literal) else node.this.sql()
    unit_node = node.args.get("unit")
    unit = unit_node.name if unit_node is not None else ""
    if not unit:  # unit inside the string: '3 day'
        m = re.fullmatch(r"\s*([\d.]+)\s*([a-zA-Z]+)\s*", raw)
        if not m:
            return None
        raw, unit = m.group(1), m.group(2)
    unit = unit.lower().rstrip("s")
    if unit not in _UNIT_SECONDS:
        return None
    try:
        return float(raw) * _UNIT_SECONDS[unit]
    except ValueError:
        return None


class _Resolver:
    """Turns the right-hand side of a time comparison into a UTC datetime, or None."""

    def __init__(self, ctx: DatasetContext):
        self.ctx = ctx

    def __call__(self, node: exp.Expression) -> datetime | None:
        if isinstance(node, exp.Paren):
            return self(node.this)
        if isinstance(node, (exp.CurrentTimestamp, exp.CurrentDate)) or (
            isinstance(node, exp.Anonymous) and node.name.lower() == "now"
        ):
            # NOW() means the dataset's simulated clock, never the wall clock.
            return self.ctx.simulated_now
        if isinstance(node, (exp.Sub, exp.Add)) and isinstance(node.expression, exp.Interval):
            base = self(node.this)
            secs = _interval_seconds(node.expression)
            if base is None or secs is None:
                return None
            delta = timedelta(seconds=secs)
            return base - delta if isinstance(node, exp.Sub) else base + delta
        if isinstance(node, (exp.Cast, exp.TryCast, exp.TsOrDsToTimestamp, exp.TsOrDsToDate)):
            return self(node.this)
        if isinstance(node, exp.Literal) and node.is_string:
            try:
                return _utc(datetime.fromisoformat(node.this.strip().replace("Z", "+00:00")))
            except ValueError:
                return None
        return None


_FLIP = {exp.GT: exp.LT, exp.GTE: exp.LTE, exp.LT: exp.GT, exp.LTE: exp.GTE}


def extract_temporal(where: exp.Where | None, ctx: DatasetContext):
    """Returns (lower, upper, has_time_filter, fallback_used).

    No WHERE / no time predicate  -> full-range scan, has_time_filter=0, fallback=0.
    Time predicate we cannot read -> full-range scan, has_time_filter=1, fallback=1.
    """
    lower, upper = ctx.data_start, ctx.simulated_now
    if where is None:
        return lower, upper, 0, 0
    resolve = _Resolver(ctx)
    found, fallback = False, False
    tcols = {c.lower() for c in ctx.time_cols}

    def is_time_col(n):
        return isinstance(n, exp.Column) and n.name.lower() in tcols

    # Predicates under OR/NOT make the range a union; we do not model that.
    def under_or(n):
        p = n.parent
        while p is not None and p is not where:
            if isinstance(p, (exp.Or, exp.Not)):
                return True
            p = p.parent
        return False

    for cond in list(where.find_all(exp.Between, exp.GT, exp.GTE, exp.LT, exp.LTE)):
        if isinstance(cond, exp.Between):
            if not is_time_col(cond.this):
                continue
            lo, hi = resolve(cond.args["low"]), resolve(cond.args["high"])
            if lo is None or hi is None or under_or(cond):
                fallback = True
                continue
            lower, upper, found = max(lower, lo), min(upper, hi), True
            continue

        left, right, kind = cond.this, cond.expression, type(cond)
        if is_time_col(right) and not is_time_col(left):  # '2026-08-01' <= time
            left, right, kind = right, left, _FLIP[kind]
        if not is_time_col(left):
            continue
        bound = resolve(right)
        if bound is None or under_or(cond):
            fallback = True
            continue
        found = True
        if kind in (exp.GT, exp.GTE):
            lower = max(lower, bound)
        else:
            upper = min(upper, bound)

    if fallback and not found:
        return ctx.data_start, ctx.simulated_now, 1, 1
    return lower, upper, int(found or fallback), int(fallback)


def _entity_count(where: exp.Where | None, ctx: DatasetContext) -> int:
    """Number of distinct entity values pinned by = or IN on an entity column (0 = no filter)."""
    if where is None:
        return 0
    ecols = {c.lower() for c in ctx.entity_cols}
    values: set[str] = set()
    unknown = False
    for node in where.find_all(exp.EQ, exp.In):
        col = node.this
        if not (isinstance(col, exp.Column) and col.name.lower() in ecols):
            continue
        if isinstance(node, exp.EQ):
            values.add(node.expression.sql())
        elif node.args.get("query") is not None:
            unknown = True  # IN (subquery): count unknown
        else:
            values.update(e.sql() for e in node.expressions)
    if unknown and not values:
        return ctx.total_entities
    return min(len(values), ctx.total_entities)


def _scanned_rows(ast: exp.Expression, ctx: DatasetContext) -> int:
    names = {t.name.lower() for t in ast.find_all(exp.Table)}
    return sum(ctx.table_rows.get(n, 0) for n in names) or max(ctx.table_rows.values(), default=1)


_MAYBE_NESTED = re.compile(r"\b(?:with|union|intersect|except)\b|\(\s*select\b", re.IGNORECASE)


def _nested(ast: exp.Expression, sql: str) -> bool:
    """Shapes the generators never produce, whose filters may sit outside the outermost WHERE.
    A text pre-check keeps this off the hot path: the tree is walked only if the SQL could nest."""
    if not isinstance(ast, exp.Select):
        return True
    if _MAYBE_NESTED.search(sql) is None:
        return False
    return ast.find(exp.With, exp.Subquery, exp.Union) is not None or \
        any(i.args.get("query") is not None for i in ast.find_all(exp.In))


def extract_features(sql: str, ctx: DatasetContext, dialect: str = "postgres",
                     has_supporting_index: int = 0) -> dict:
    """Parse once, read the ORIGINAL AST (canonicalize works on a copy)."""
    ast = sqlglot.parse_one(sql, read=dialect)
    select = ast if isinstance(ast, exp.Select) else ast.find(exp.Select)
    where = select.args.get("where") if select is not None else ast.find(exp.Where)

    lower, upper, has_tf, fallback = extract_temporal(where, ctx)
    if _nested(ast, sql):
        fallback = 1   # CTE / subquery / UNION: only the outermost WHERE is read, so the window may be wrong
    lower = max(lower, ctx.data_start)
    upper = min(upper, ctx.simulated_now)
    span_h = max(0.0, (upper - lower).total_seconds() / 3600.0)
    end_age_h = max(0.0, (ctx.simulated_now - upper).total_seconds() / 3600.0)

    n_ent = _entity_count(where, ctx)
    ent_frac = (n_ent / ctx.total_entities) if n_ent else 1.0
    time_frac = min(1.0, span_h / ctx.span_hours) if ctx.span_hours > 0 else 1.0
    selectivity = min(1.0, max(0.0, time_frac * ent_frac))
    est_rows = selectivity * _scanned_rows(ast, ctx)

    group = select.args.get("group") if select is not None else None
    limit = ast.args.get("limit") or (select.args.get("limit") if select is not None else None)
    limit_val = -1.0
    if limit is not None:
        lit = limit.expression if isinstance(limit, exp.Limit) else limit
        try:
            limit_val = float(lit.name)
        except (ValueError, AttributeError):
            limit_val = -1.0

    bucket_fns = {"time_bucket", "date_trunc", "date_bin"}
    has_bucket = any(
        (isinstance(f, exp.Anonymous) and f.name.lower() in bucket_fns)
        or isinstance(f, (exp.TimestampTrunc, exp.DateTrunc))
        for f in ast.find_all(exp.Func)
    )

    return {
        "time_range_span_hours": span_h,
        "window_end_age_hours": end_age_h,
        "has_time_filter": has_tf,
        "has_aggregation": int(any(True for _ in ast.find_all(*AGG_TYPES))),
        "num_aggregates": sum(1 for _ in ast.find_all(*AGG_TYPES)),
        "has_group_by": int(group is not None),
        "num_group_keys": len(group.expressions) if group is not None else 0,
        "has_time_bucket": int(has_bucket),
        "has_entity_filter": int(n_ent > 0),
        "entities_filtered": n_ent,
        "projected_columns_count": len(select.expressions) if select is not None else 0,
        "num_joins": sum(1 for _ in ast.find_all(exp.Join)),
        "has_order_by": int(ast.find(exp.Order) is not None),
        "has_limit": int(limit is not None),
        "limit_clause_value": limit_val,
        "estimated_selectivity": selectivity,
        "log_est_rows_scanned": math.log1p(est_rows),
        "has_supporting_index": int(has_supporting_index),
        "extraction_fallback_used": fallback,
        # not model features; used by the eligibility rule and the advisor
        "_lower_bound": lower,
        "_upper_bound": upper,
    }


# ----------------------------------------------------------------------------
# Canonicalization (Section 4.4)
# ----------------------------------------------------------------------------
@dataclass
class Template:
    template_hash: str
    template_sql: str
    predicates: list[tuple[str, str]] = field(default_factory=list)  # (column, op) for the advisor


_PRED_TYPES = (exp.EQ, exp.In, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between)


def canonicalize(sql: str, dialect: str = "postgres") -> Template:
    ast = sqlglot.parse_one(sql, read=dialect).copy()  # never mutate the caller's AST

    preds = set()
    for p in ast.find_all(*_PRED_TYPES):
        col = p.this
        other = p.args.get("expression")
        if not isinstance(col, exp.Column) and isinstance(other, exp.Column):
            col = other
        if isinstance(col, exp.Column):
            op = {exp.EQ: "eq", exp.In: "in", exp.Between: "range"}.get(type(p), "range")
            preds.add((col.name.lower(), op))

    # Materialize node lists before mutating: replacing while iterating a
    # find_all generator can skip nodes.
    for in_expr in list(ast.find_all(exp.In)):
        if in_expr.args.get("query") is None:
            in_expr.set("expressions", [exp.Placeholder()])
    for lit in list(ast.find_all(exp.Literal)):
        if isinstance(lit.parent, exp.Interval) and lit.arg_key == "unit":
            continue
        lit.replace(exp.Placeholder())

    template_sql = ast.sql(dialect=dialect, normalize=True)
    h = hashlib.sha256(template_sql.encode()).hexdigest()[:16]
    return Template(h, template_sql, sorted(preds))
