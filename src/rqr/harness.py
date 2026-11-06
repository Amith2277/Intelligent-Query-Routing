"""Label-generation harness (spec v3, Section 5).

Runs inside the cold container. Resumable: every finished (qid, tier, index_config)
is appended to a JSONL file, and a restart skips what is already there.
"""
from __future__ import annotations

import gc
import datetime as _dt
import hashlib
import json
import math
import os
import random
import threading
import time
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import numpy as np

TIMEOUT_S = 60.0
ABS_NOISE_FLOOR_MS = 0.2
CV_THRESHOLD = 0.15
LONG_QUERY_MS = 5_000       # above this, 2 warm runs are enough (relative noise is small)
MIN_WARM, MAX_WARM = 3, 8


# ----------------------------------------------------------------------------
# Engine adapters: one interface, engine-specific timeout + error handling
# ----------------------------------------------------------------------------
class Timeout(Exception):
    pass


class PostgresTier:
    name = "hot"

    def __init__(self, dsn: str, timeout_s: float = TIMEOUT_S):
        import psycopg2
        import psycopg2.errors
        self.timeout_s = timeout_s
        self._errors = psycopg2.errors
        self.conn = psycopg2.connect(dsn)
        self.conn.autocommit = True          # an error never leaves an aborted transaction
        with self.conn.cursor() as c:
            c.execute(f"SET statement_timeout = '{int(timeout_s * 1000)}ms'")
            c.execute("SET TimeZone = 'UTC'")

    def run(self, sql: str):
        try:
            with self.conn.cursor() as c:
                c.execute(sql)
                return c.fetchall()
        except self._errors.QueryCanceled as e:   # raised by statement_timeout
            raise Timeout(str(e)) from e

    def execute(self, sql: str) -> None:
        """DDL / maintenance (index builds): no timeout, no result."""
        with self.conn.cursor() as c:
            c.execute("SET statement_timeout = 0")
            try:
                c.execute(sql)
            finally:
                c.execute(f"SET statement_timeout = '{int(self.timeout_s * 1000)}ms'")

    def explain_cost(self, sql: str) -> float | None:
        """Planner's total cost estimate (no execution) for the planner-cost baseline."""
        try:
            with self.conn.cursor() as c:
                c.execute("EXPLAIN (FORMAT JSON) " + sql)
                return float(c.fetchone()[0][0]["Plan"]["Total Cost"])
        except Exception:
            return None


class DuckTier:
    name = "cold"

    def __init__(self, con, timeout_s: float = TIMEOUT_S):
        self.con, self.timeout_s = con, timeout_s

    def run(self, sql: str):
        import duckdb
        timer = threading.Timer(self.timeout_s, self.con.interrupt)
        timer.start()
        try:
            return self.con.execute(sql).fetchall()
        except duckdb.InterruptException as e:
            raise Timeout(str(e)) from e
        finally:
            timer.cancel()


# ----------------------------------------------------------------------------
# Result fingerprint: same rows on both tiers, regardless of float summation order
# ----------------------------------------------------------------------------
def _is_num(v) -> bool:
    return isinstance(v, (float, Decimal))


def fingerprint(rows) -> str:
    """'<n_rows>:<hash of the non-float cells>:<per-column sums of the float cells>'.

    Float cells are NOT hashed: an average of 3-decimal readings can land exactly on a rounding
    boundary, and 1e-16 of summation-order noise then flips a rounded digit. Row count, every
    non-float cell (keys, timestamps, integers, text) and per-column float sums are compared
    instead, with a relative tolerance (see fingerprints_match)."""
    lines, sums = [], {}
    for r in rows:
        cells = []
        for j, v in enumerate(r):
            if isinstance(v, Decimal) and v.is_finite() and v.as_tuple().exponent >= 0:
                cells.append(str(int(v)))          # NUMERIC with scale 0 (PG sum of integers) == an integer
            elif _is_num(v):
                x = float(v)
                sums[j] = sums.get(j, 0.0) + (0.0 if math.isnan(x) else x)
                cells.append("#")
            elif isinstance(v, _dt.datetime):     # the same instant hashes the same with or without a zone
                cells.append((v.replace(tzinfo=_dt.timezone.utc) if v.tzinfo is None
                              else v.astimezone(_dt.timezone.utc)).isoformat())
            elif hasattr(v, "isoformat"):
                cells.append(v.isoformat())
            else:
                cells.append(str(v))
        lines.append("|".join(cells))
    lines.sort()
    h = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
    return f"{len(rows)}:{h}:" + ",".join(f"{sums[j]:.12g}" for j in sorted(sums))


def fingerprints_match(a: str | None, b: str | None, rel: float = 1e-6) -> bool:
    if not a or not b:
        return True                      # nothing to compare (one tier missing or failed)
    na, ha, sa = a.split(":", 2)
    nb, hb, sb = b.split(":", 2)
    if na != nb or ha != hb:
        return False
    xa = [float(x) for x in sa.split(",") if x]
    xb = [float(x) for x in sb.split(",") if x]
    if len(xa) != len(xb):
        return False
    return all(abs(p - q) <= rel * max(abs(p), abs(q)) + 1e-9 for p, q in zip(xa, xb))


# ----------------------------------------------------------------------------
# One measurement
# ----------------------------------------------------------------------------
@dataclass
class Measurement:
    qid: str
    tier: str
    index_config: str
    status: str                       # STABLE | HIGH_VARIANCE | CENSORED_TIMEOUT | FAILED
    latency_ms: float | None          # median of warm runs; TIMEOUT for censored
    warm_ms: list[float] = field(default_factory=list)
    warmup_ms: float | None = None
    fingerprint: str | None = None
    error: str | None = None
    wall_clock: float = field(default_factory=time.time)
    canary_epoch: int = 0


def _stable(ts: list[float]) -> bool:
    if len(ts) < 2:
        return False
    sd = float(np.std(ts, ddof=1))
    mean = float(np.mean(ts))
    return sd < ABS_NOISE_FLOOR_MS or (mean > 0 and sd / mean <= CV_THRESHOLD)


def measure(tier, qid: str, sql: str, index_config: str = "base",
            timeout_s: float = TIMEOUT_S) -> Measurement:
    timeout_s = getattr(tier, "timeout_s", timeout_s)   # record censoring at the tier's real cap

    def timed():
        t0 = time.perf_counter()
        rows = tier.run(sql)
        return (time.perf_counter() - t0) * 1000.0, rows

    gc_was_enabled = gc.isenabled()
    gc.disable()                       # no collector pauses inside a timing
    try:
        try:
            warmup_ms, rows = timed()     # warm-up: discarded, but fingerprinted
        except Timeout:
            return Measurement(qid, tier.name, index_config, "CENSORED_TIMEOUT",
                               timeout_s * 1000.0, warmup_ms=timeout_s * 1000.0)
        fp = fingerprint(rows)
        del rows

        n_target = 2 if warmup_ms >= LONG_QUERY_MS else MIN_WARM
        warm: list[float] = []
        while True:
            try:
                ms, _ = timed()
            except Timeout:
                # timed out on a warm run after a successful warm-up: still censored
                return Measurement(qid, tier.name, index_config, "CENSORED_TIMEOUT",
                                   timeout_s * 1000.0, warm, warmup_ms, fp)
            warm.append(ms)
            if len(warm) >= n_target and _stable(warm):
                status = "STABLE"
                break
            if len(warm) >= (3 if warmup_ms >= LONG_QUERY_MS else MAX_WARM):
                status = "STABLE" if _stable(warm) else "HIGH_VARIANCE"
                break
        return Measurement(qid, tier.name, index_config, status,
                           float(np.median(warm)), warm, warmup_ms, fp)
    except Timeout:
        raise
    except Exception as e:             # any engine error: recorded, never fatal by itself
        return Measurement(qid, tier.name, index_config, "FAILED", None, error=repr(e)[:500])
    finally:
        if gc_was_enabled:
            gc.enable()


# ----------------------------------------------------------------------------
# Batch driver: resumable, interleaved, canary-monitored
# ----------------------------------------------------------------------------
@dataclass
class HarnessConfig:
    out_path: Path
    batch_size: int = 50
    cooldown_s: float = 2.0
    canary_every: int = 200          # queries between canary checks
    canary_tolerance: float = 0.35   # drift from baseline median that counts as a bad epoch
    canary_burn_in: int = 2          # first N checks only set the baseline (CPU reaches steady thermals)
    canary_retries: int = 3          # on drift: wait and re-check this many times, then carry on
    canary_wait_s: float = 120.0
    canary_tier: str = "hot"
    only_tiers: tuple = ("hot", "cold")
    deadline: float | None = None    # epoch seconds; stop cleanly after this time
    max_error_rate: float = 0.01
    min_errors_before_abort: int = 5
    seed: int = 42


def _done_keys(path: Path) -> set[tuple[str, str, str]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            keys.add((r["qid"], r["tier"], r["index_config"]))
    return keys


def _last_epoch(path: Path) -> int:
    """Highest canary epoch already in the file. A new run continues from it, so epoch numbers stay
    unique across runs and data.bad_epochs never confuses one run's throttled epoch with another's."""
    if not path.exists():
        return 0
    last = 0
    with path.open() as f:
        for line in f:
            last = max(last, int(json.loads(line).get("canary_epoch", 0)))
    return last


def run_labels(queries: list[dict], hot, cold, cfg: HarnessConfig,
               canaries: list[dict], index_config: str = "base",
               eligible_only_hot: bool = True):
    """queries: dicts with qid, sql_pg, sql_duck, eligible (bool)."""
    done = _done_keys(cfg.out_path)
    rng = random.Random(cfg.seed)
    todo = [q for q in queries]
    rng.shuffle(todo)                 # execution order independent of split / shape
    canary_base = {}
    epoch, since_canary, n_err, n_done = _last_epoch(cfg.out_path), 0, 0, 0

    def write(m: Measurement):
        with cfg.out_path.open("a") as f:
            f.write(json.dumps(m.__dict__) + "\n")
            f.flush()
            os.fsync(f.fileno())

    n_checks = [0]

    def canary_check():
        """Records a drift ratio per check. Never aborts an unattended night: on drift it
        waits and re-checks, then carries on. Labels measured in epochs next to a bad check
        are dropped by the loader (data.bad_epochs)."""
        nonlocal epoch
        tier, key = (hot, "sql_pg") if cfg.canary_tier == "hot" else (cold, "sql_duck")
        for attempt in range(cfg.canary_retries + 1):
            meds = {c["qid"]: measure(tier, c["qid"], c[key], "canary").latency_ms for c in canaries}
            meds = {k: v for k, v in meds.items() if v}
            epoch += 1
            n_checks[0] += 1
            if n_checks[0] <= cfg.canary_burn_in or not canary_base:
                canary_base.clear()
                canary_base.update(meds)
                drift = 1.0
            else:
                ratios = [meds[k] / canary_base[k] for k in meds if canary_base.get(k)]
                drift = float(np.median(ratios)) if ratios else 1.0
            write(Measurement("canary", cfg.canary_tier, "canary", "STABLE", drift, canary_epoch=epoch))
            if abs(drift - 1.0) <= cfg.canary_tolerance:
                return
            print(f"[canary] drift {drift:.2f}x (attempt {attempt + 1}); thermal throttle or background load?", flush=True)
            if attempt < cfg.canary_retries:
                time.sleep(cfg.canary_wait_s)

    if canaries:
        canary_check()

    stopped = "finished"
    for b in range(0, len(todo), cfg.batch_size):
        if cfg.deadline and time.time() > cfg.deadline:
            stopped = "deadline"
            break
        batch = todo[b:b + cfg.batch_size]
        tiers = [t for t in (("hot", hot, "sql_pg"), ("cold", cold, "sql_duck")) if t[0] in cfg.only_tiers]
        if rng.random() < 0.5:
            tiers.reverse()           # alternate which engine goes first
        for tname, tier, key in tiers:
            for q in batch:
                if tname == "hot" and eligible_only_hot and not q["eligible"]:
                    continue
                if (q["qid"], tname, index_config) in done:
                    continue
                m = measure(tier, q["qid"], q[key], index_config)
                m.canary_epoch = epoch
                write(m)
                n_done += 1
                if m.status == "FAILED":
                    n_err += 1
                    if n_err >= cfg.min_errors_before_abort and n_err / n_done > cfg.max_error_rate:
                        raise RuntimeError(f"{n_err} failures in {n_done} measurements; last: {m.error}")
            time.sleep(cfg.cooldown_s)
        since_canary += len(batch)
        if canaries and since_canary >= cfg.canary_every:
            canary_check()
            since_canary = 0
        if b // cfg.batch_size % 5 == 0:
            print(f"[labels] {n_done} measurements, {n_err} failures, batch {b // cfg.batch_size + 1}/"
                  f"{math.ceil(len(todo) / cfg.batch_size)}", flush=True)
    return {"measurements": n_done, "failures": n_err, "stopped": stopped}
