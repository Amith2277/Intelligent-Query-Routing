"""Query generators for London Smart Meter and TPC-H (spec v3, Section 3.5).

Both emit dict rows in the same format as querygen.QuerySpec.to_row() plus `dataset`,
so build_pools.py treats all three datasets identically.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np

from rqr.querygen import duck_bucket

# ----------------------------------------------------------------------------
# London Smart Meter: TSBS shapes with meter_id / kwh
# ----------------------------------------------------------------------------
LONDON_SHAPES = {
    "lastpoint": "point", "raw_window": "point", "high_kwh": "point",
    "single_groupby": "scan", "double_groupby": "scan", "groupby_orderby_limit": "scan",
    "topk_meters": "scan", "region_rollup": "scan",
}
L_BUCKETS = [("30 minutes", 1800), ("1 hour", 3600), ("6 hours", 21600), ("1 day", 86400)]


def _lit(v) -> str:
    """SQL string literal with quotes doubled, never an identifier."""
    return "'" + str(v).replace("'", "''") + "'"


def _ts(dt: datetime) -> str:
    return f"TIMESTAMPTZ '{dt.astimezone(timezone.utc):%Y-%m-%d %H:%M:%S}+00'"


class LondonQueryGenerator:
    def __init__(self, data_start, simulated_now, meters, seed=42, end_age_mean_h=72.0,
                 max_width_s=30 * 86400, min_width_s=1800, shape_weights=None, prefix="london"):
        self.t0, self.now, self.meters = data_start, simulated_now, list(meters)
        self.rng = np.random.default_rng(seed)
        self.end_age_mean_h, self.max_w, self.min_w = end_age_mean_h, max_width_s, min_width_s
        self.weights, self.prefix, self._n = shape_weights or {}, prefix, 0

    def _window(self):
        r = self.rng
        width = math.exp(r.uniform(math.log(self.min_w), math.log(self.max_w)))
        hi = self.now - timedelta(hours=float(r.exponential(self.end_age_mean_h)))
        hi = max(hi, self.t0 + timedelta(seconds=self.min_w))
        lo = max(self.t0, hi - timedelta(seconds=width))
        return lo.replace(microsecond=0), hi.replace(microsecond=0)

    def _entities(self, allow_all=True):
        n, u = len(self.meters), self.rng.random()
        if u < 0.40:
            k = 1
        elif u < 0.70:
            k = int(round(math.exp(self.rng.uniform(math.log(2), math.log(10)))))
        elif u < 0.85 or not allow_all:
            k = int(self.rng.integers(10, max(11, n // 4)))
        else:
            return []
        return sorted(self.rng.choice(self.meters, size=min(k, n), replace=False).tolist())

    @staticmethod
    def _where(lo, hi, ents, dialect, thr=None, alias=""):
        p = f"{alias}." if alias else ""
        parts = [f"{p}ts >= {_ts(lo)}", f"{p}ts < {_ts(hi)}"]
        if dialect == "duckdb":
            parts.append(f"{p}dt BETWEEN DATE '{lo:%Y-%m-%d}' AND DATE '{hi:%Y-%m-%d}'")
        if ents:
            parts.append(f"{p}meter_id IN ({', '.join(_lit(e) for e in ents)})")
        if thr is not None:
            parts.append(f"{p}kwh > {thr}")
        return " AND ".join(parts)

    @staticmethod
    def _b(bucket, dialect):
        return duck_bucket(dict(L_BUCKETS)[bucket], "ts") if dialect == "duckdb" else f"time_bucket('{bucket}', ts)"

    def _render(self, shape, lo, hi, ents, bucket, limit, thr, dialect):
        w = self._where(lo, hi, ents, dialect, thr)
        if shape == "lastpoint":
            return f"SELECT ts, meter_id, kwh FROM meter WHERE {w} ORDER BY ts DESC, meter_id LIMIT {limit}"
        if shape in ("raw_window", "high_kwh"):
            return f"SELECT ts, meter_id, kwh FROM meter WHERE {w} ORDER BY ts, meter_id LIMIT {limit}"
        b = self._b(bucket, dialect) if bucket else None
        if shape == "single_groupby":
            return f"SELECT {b} AS bucket, max(kwh) AS max_kwh, avg(kwh) AS avg_kwh FROM meter WHERE {w} GROUP BY bucket ORDER BY bucket"
        if shape == "double_groupby":
            return (f"SELECT {b} AS bucket, meter_id, avg(kwh) AS avg_kwh FROM meter WHERE {w} "
                    f"GROUP BY bucket, meter_id ORDER BY bucket, meter_id")
        if shape == "groupby_orderby_limit":
            return f"SELECT {b} AS bucket, max(kwh) AS max_kwh FROM meter WHERE {w} GROUP BY bucket ORDER BY bucket DESC LIMIT {limit}"
        if shape == "topk_meters":
            return (f"SELECT meter_id, sum(kwh) AS total_kwh FROM meter WHERE {w} "
                    f"GROUP BY meter_id ORDER BY total_kwh DESC NULLS LAST, meter_id LIMIT {limit}")
        if shape == "region_rollup":
            wa = self._where(lo, hi, ents, dialect, thr, alias="m")
            return (f"SELECT i.tariff, avg(m.kwh) AS avg_kwh, count(*) AS n FROM meter m "
                    f"JOIN meter_info i ON i.meter_id = m.meter_id WHERE {wa} GROUP BY i.tariff ORDER BY i.tariff")
        raise ValueError(shape)

    def sample(self, shape=None) -> dict:
        r = self.rng
        names = list(LONDON_SHAPES)
        if shape is None:
            w = np.array([self.weights.get(n, 1.0) for n in names], float)
            shape = names[int(r.choice(len(names), p=w / w.sum()))]
        lo, hi = self._window()
        point = LONDON_SHAPES[shape] == "point"
        ents = self._entities(allow_all=not point) if shape != "topk_meters" else []
        limit = thr = bucket = None
        if shape == "lastpoint":
            limit = int(r.choice([1, 10, 100]))
        elif shape in ("raw_window", "high_kwh"):
            limit = int(r.choice([100, 1000, 10000]))
            if shape == "high_kwh":
                thr = float(r.choice([0.5, 1.0, 1.5]))
        elif shape in ("groupby_orderby_limit", "topk_meters"):
            limit = int(r.choice([5, 10, 20]))
        if shape in ("single_groupby", "double_groupby", "groupby_orderby_limit"):
            span = (hi - lo).total_seconds()
            series = (len(ents) or len(self.meters)) if shape == "double_groupby" else 1
            ok = [b for b in L_BUCKETS if span / b[1] * series <= 10_000]
            bucket = (ok[int(r.integers(0, len(ok)))] if ok else L_BUCKETS[-1])[0]
        self._n += 1
        row = dict(qid=f"{self.prefix}-{self._n:06d}", dataset="london", shape_id=shape, qclass=LONDON_SHAPES[shape],
                   lo=lo.isoformat(), hi=hi.isoformat(), entities=ents)
        row["sql_pg"] = self._render(shape, lo, hi, ents, bucket, limit, thr, "postgres")
        row["sql_duck"] = self._render(shape, lo, hi, ents, bucket, limit, thr, "duckdb")
        return row


# ----------------------------------------------------------------------------
# TPC-H: five shapes built around the hot window (Section 2.2 eligibility on o_orderdate)
# ----------------------------------------------------------------------------
TPCH_SHAPES = {
    "daily_revenue": "scan", "pricing_summary": "scan", "top_customers": "scan",
    "order_priority": "scan", "customer_recent_orders": "point",
}


class TpchQueryGenerator:
    def __init__(self, data_start, simulated_now, n_customers, seed=42, end_age_mean_days=25.0,
                 wide_share=0.15, prefix="tpch", shape_weights=None):
        self.t0, self.now, self.n_cust = data_start, simulated_now, n_customers
        self.rng = np.random.default_rng(seed)
        self.end_age, self.wide, self.prefix = end_age_mean_days, wide_share, prefix
        self.weights, self._n = shape_weights or {}, 0

    def _window(self):
        r = self.rng
        if r.random() < self.wide:
            width = math.exp(r.uniform(math.log(90), math.log(730)))      # reaches past the hot window
        else:
            width = math.exp(r.uniform(math.log(1), math.log(90)))
        hi = (self.now + timedelta(days=1)) - timedelta(days=float(r.exponential(self.end_age)))
        lo = max(self.t0, hi - timedelta(days=width))
        lo, hi = lo.replace(hour=0, minute=0, second=0, microsecond=0), hi.replace(hour=0, minute=0, second=0, microsecond=0)
        if hi <= lo:
            hi = lo + timedelta(days=1)
        return lo, hi

    def sample(self, shape=None) -> dict:
        r = self.rng
        names = list(TPCH_SHAPES)
        if shape is None:
            w = np.array([self.weights.get(n, 1.0) for n in names], float)
            shape = names[int(r.choice(len(names), p=w / w.sum()))]
        lo, hi = self._window()
        d = f"o_orderdate >= DATE '{lo:%Y-%m-%d}' AND o_orderdate < DATE '{hi:%Y-%m-%d}'"
        ents, limit = [], int(r.choice([5, 10, 20]))
        if shape == "daily_revenue":
            sql = (f"SELECT o_orderdate, sum(l_extendedprice * (1 - l_discount)) AS revenue "
                   f"FROM orders JOIN lineitem ON l_orderkey = o_orderkey WHERE {d} GROUP BY o_orderdate ORDER BY o_orderdate")
        elif shape == "pricing_summary":
            sql = (f"SELECT l_returnflag, l_linestatus, sum(l_quantity) AS sum_qty, sum(l_extendedprice) AS sum_price, "
                   f"avg(l_discount) AS avg_disc, count(*) AS n FROM lineitem JOIN orders ON l_orderkey = o_orderkey "
                   f"WHERE {d} GROUP BY l_returnflag, l_linestatus ORDER BY l_returnflag, l_linestatus")
        elif shape == "top_customers":
            sql = (f"SELECT c_custkey, c_name, sum(l_extendedprice * (1 - l_discount)) AS revenue FROM customer "
                   f"JOIN orders ON c_custkey = o_custkey JOIN lineitem ON l_orderkey = o_orderkey WHERE {d} "
                   f"GROUP BY c_custkey, c_name ORDER BY revenue DESC, c_custkey LIMIT {limit}")
        elif shape == "order_priority":
            sql = (f"SELECT o_orderpriority, count(*) AS order_count FROM orders WHERE {d} AND EXISTS "
                   f"(SELECT 1 FROM lineitem WHERE l_orderkey = o_orderkey AND l_commitdate < l_receiptdate) "
                   f"GROUP BY o_orderpriority ORDER BY o_orderpriority")
        else:
            cust = int(r.integers(1, self.n_cust + 1))
            ents = [str(cust)]
            sql = (f"SELECT o_orderkey, o_orderdate, o_totalprice, o_orderstatus FROM orders WHERE o_custkey = {cust} "
                   f"AND {d} ORDER BY o_orderdate DESC, o_orderkey LIMIT 20")
        self._n += 1
        return dict(qid=f"{self.prefix}-{self._n:06d}", dataset="tpch", shape_id=shape, qclass=TPCH_SHAPES[shape],
                    lo=lo.isoformat(), hi=hi.isoformat(), entities=ents, sql_pg=sql, sql_duck=sql)
