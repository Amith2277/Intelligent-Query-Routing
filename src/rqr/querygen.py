"""Parametric TSBS-style query generator (spec v3, Section 3).

Emits each query once per dialect from the same parameters, with literal
timestamps only (never NOW()). Every query carries its shape_id, which is the
unit for leave-one-shape-out evaluation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone

import numpy as np

METRICS = ["usage_user", "usage_system", "usage_idle", "usage_nice", "usage_iowait",
           "usage_irq", "usage_softirq", "usage_steal", "usage_guest", "usage_guest_nice"]
BUCKETS = [("1 minute", 60), ("5 minutes", 300), ("15 minutes", 900),
           ("1 hour", 3600), ("1 day", 86400)]


def duck_bucket(width_s: int, col: str) -> str:
    """DuckDB bucket expression. Not time_bucket(INTERVAL, col): on a TIMESTAMPTZ column that runs
    time-zone-aware calendar logic per row and was up to 147x slower (out/bucket_test.md), which made
    the cold tier look slow for reasons unrelated to the storage design. Integer floor division on
    the epoch gives the same buckets (every width divides a day, and time_bucket's default origin
    2000-01-03 is a whole number of days after the epoch) and still returns TIMESTAMPTZ, so the
    cross-engine result fingerprint keeps matching the hot tier."""
    assert 86400 % width_s == 0, width_s
    return f"to_timestamp((epoch_us({col}) // {width_s * 1_000_000}) * {width_s})"

# shape_id -> class used by the drift scheduler
SHAPES = {
    "lastpoint":        "point",   # newest readings for a few hosts
    "raw_window":       "point",   # raw rows, bounded LIMIT
    "high_cpu":         "point",   # threshold filter, few hosts
    "single_groupby":   "scan",    # bucketed metrics for k hosts
    "double_groupby":   "scan",    # bucket x host over many hosts
    "groupby_orderby_limit": "scan",
    "topk_hosts":       "scan",    # per-host aggregate, ranked
    "region_rollup":    "scan",    # join with tags dimension table
}


@dataclass
class QuerySpec:
    qid: str
    shape_id: str
    qclass: str
    lo: datetime
    hi: datetime
    hosts: list[str]          # empty = all hosts
    metrics: list[str]
    bucket: str | None
    limit: int | None
    threshold: float | None
    sql_pg: str = ""
    sql_duck: str = ""

    def to_row(self) -> dict:
        d = asdict(self)
        d["lo"], d["hi"] = self.lo.isoformat(), self.hi.isoformat()
        return d


@dataclass
class GenConfig:
    data_start: datetime
    simulated_now: datetime
    n_hosts: int = 100
    min_width_s: float = 300            # 5 minutes
    max_width_s: float = 30 * 86400     # 30 days
    end_age_mean_h: float = 24.0        # recency decay of the window END
    max_result_rows: int = 10_000       # dashboards do not pull millions of raw rows
    shape_weights: dict | None = None   # default: uniform over SHAPES
    incident_hosts: list | None = None  # drift: hosts that dominate filters during an incident
    incident_share: float = 0.0         # probability a host filter is drawn from incident_hosts
    qid_prefix: str = "tsbs"


def _ts(dt: datetime) -> str:
    return f"TIMESTAMPTZ '{dt.astimezone(timezone.utc):%Y-%m-%d %H:%M:%S}+00'"


def _host_list(hosts):
    return ", ".join("'" + str(h).replace("'", "''") + "'" for h in hosts)


class TsbsQueryGenerator:
    def __init__(self, cfg: GenConfig, seed: int = 42):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.hosts = [f"host_{i}" for i in range(cfg.n_hosts)]
        self._n = 0

    # ---------------- parameter sampling ----------------
    def _window(self, recent_bias: float = 1.0):
        c, r = self.cfg, self.rng
        width = math.exp(r.uniform(math.log(c.min_width_s), math.log(c.max_width_s)))
        end_age_h = r.exponential(c.end_age_mean_h * recent_bias)
        hi = c.simulated_now - timedelta(hours=end_age_h)
        hi = max(hi, c.data_start + timedelta(seconds=c.min_width_s))
        lo = max(c.data_start, hi - timedelta(seconds=width))
        # align to whole seconds so both engines see identical literals
        return lo.replace(microsecond=0), hi.replace(microsecond=0)

    def _hosts(self, allow_all=True):
        c = self.cfg
        if c.incident_hosts and self.rng.random() < c.incident_share:
            k = int(self.rng.integers(1, min(len(c.incident_hosts), 10) + 1))
            return sorted(self.rng.choice(c.incident_hosts, size=k, replace=False).tolist())
        u = self.rng.random()
        if u < 0.40:
            k = 1
        elif u < 0.70:
            k = int(round(math.exp(self.rng.uniform(math.log(2), math.log(10)))))
        elif u < 0.85 or not allow_all:
            k = int(self.rng.integers(10, self.cfg.n_hosts + 1))
        else:
            return []
        return sorted(self.rng.choice(self.hosts, size=k, replace=False).tolist())

    def _metrics(self, max_k=10):
        k = int(self.rng.integers(1, max_k + 1))
        return sorted(self.rng.choice(METRICS, size=k, replace=False).tolist(), key=METRICS.index)

    def _bucket(self, lo, hi, n_series=1):
        span = (hi - lo).total_seconds()
        ok = [b for b in BUCKETS if span / b[1] * n_series <= self.cfg.max_result_rows]
        return ok[int(self.rng.integers(0, len(ok)))][0] if ok else BUCKETS[-1][0]

    # ---------------- rendering ----------------
    @staticmethod
    def _where(spec: QuerySpec, dialect: str, alias: str = "") -> str:
        p = f"{alias}." if alias else ""
        parts = [f"{p}time >= {_ts(spec.lo)}", f"{p}time < {_ts(spec.hi)}"]
        if dialect == "duckdb":  # partition pruning on the hive key (Section 2.4)
            parts.append(f"{p}dt BETWEEN DATE '{spec.lo:%Y-%m-%d}' AND DATE '{spec.hi:%Y-%m-%d}'")
        if spec.hosts:
            parts.append(f"{p}hostname IN ({_host_list(spec.hosts)})")
        if spec.threshold is not None:
            parts.append(f"{p}usage_user > {spec.threshold:.1f}")
        return " AND ".join(parts)

    @staticmethod
    def _bucket_expr(bucket: str, dialect: str, alias: str = "") -> str:
        col = f"{alias}.time" if alias else "time"
        if dialect == "duckdb":
            return duck_bucket(dict(BUCKETS)[bucket], col)
        return f"time_bucket('{bucket}', {col})"

    def render(self, s: QuerySpec, dialect: str) -> str:
        w = self._where(s, dialect)
        cols = ", ".join(s.metrics)
        if s.shape_id == "lastpoint":
            return (f"SELECT time, hostname, {cols} FROM cpu WHERE {w} "
                    f"ORDER BY time DESC, hostname LIMIT {s.limit}")
        if s.shape_id == "raw_window":
            return f"SELECT time, hostname, {cols} FROM cpu WHERE {w} ORDER BY time, hostname LIMIT {s.limit}"
        if s.shape_id == "high_cpu":
            return f"SELECT time, hostname, {cols} FROM cpu WHERE {w} ORDER BY time, hostname LIMIT {s.limit}"
        b = self._bucket_expr(s.bucket, dialect) if s.bucket else None
        if s.shape_id == "single_groupby":
            aggs = ", ".join(f"max({m}) AS max_{m}" for m in s.metrics)
            return f"SELECT {b} AS bucket, {aggs} FROM cpu WHERE {w} GROUP BY bucket ORDER BY bucket"
        if s.shape_id == "double_groupby":
            aggs = ", ".join(f"avg({m}) AS avg_{m}" for m in s.metrics)
            return (f"SELECT {b} AS bucket, hostname, {aggs} FROM cpu WHERE {w} "
                    f"GROUP BY bucket, hostname ORDER BY bucket, hostname")
        if s.shape_id == "groupby_orderby_limit":
            return (f"SELECT {b} AS bucket, max(usage_user) AS max_usage_user FROM cpu WHERE {w} "
                    f"GROUP BY bucket ORDER BY bucket DESC LIMIT {s.limit}")
        if s.shape_id == "topk_hosts":
            return (f"SELECT hostname, avg({s.metrics[0]}) AS score FROM cpu WHERE {w} "
                    f"GROUP BY hostname ORDER BY score DESC, hostname LIMIT {s.limit}")
        if s.shape_id == "region_rollup":
            wa = self._where(s, dialect, alias="c")
            aggs = ", ".join(f"avg(c.{m}) AS avg_{m}" for m in s.metrics)
            return (f"SELECT t.region, {aggs} FROM cpu c JOIN tags t ON t.hostname = c.hostname "
                    f"WHERE {wa} GROUP BY t.region ORDER BY t.region")
        raise ValueError(s.shape_id)

    # ---------------- public API ----------------
    def sample(self, shape_id: str | None = None, recent_bias: float = 1.0) -> QuerySpec:
        r = self.rng
        if shape_id is None:
            names = list(SHAPES)
            w = np.array([(self.cfg.shape_weights or {}).get(n, 1.0) for n in names], float)
            shape_id = names[int(r.choice(len(names), p=w / w.sum()))]
        lo, hi = self._window(recent_bias)
        point = SHAPES[shape_id] == "point"
        hosts = self._hosts(allow_all=not point) if shape_id != "topk_hosts" else []
        metrics = self._metrics(3 if point else 10)
        limit = threshold = bucket = None
        if shape_id in ("lastpoint",):
            limit = int(r.choice([1, 10, 100]))
        elif shape_id in ("raw_window", "high_cpu"):
            limit = int(r.choice([100, 1000, self.cfg.max_result_rows]))
            if shape_id == "high_cpu":
                threshold = float(r.choice([80.0, 90.0, 95.0]))
        elif shape_id in ("groupby_orderby_limit", "topk_hosts"):
            limit = int(r.choice([5, 10, 20]))
        if shape_id in ("single_groupby", "double_groupby", "groupby_orderby_limit"):
            n_series = (len(hosts) or self.cfg.n_hosts) if shape_id == "double_groupby" else 1
            bucket = self._bucket(lo, hi, n_series)
        self._n += 1
        s = QuerySpec(f"{self.cfg.qid_prefix}-{self._n:06d}", shape_id, SHAPES[shape_id], lo, hi,
                      hosts, metrics, bucket, limit, threshold)
        s.sql_pg, s.sql_duck = self.render(s, "postgres"), self.render(s, "duckdb")
        return s
