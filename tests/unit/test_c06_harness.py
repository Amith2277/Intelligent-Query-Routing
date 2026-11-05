"""C06 Measurement harness & labeling (rqr.harness), with fake in-memory tiers and a fake clock.

Threats: the cross-engine result check (fingerprint) passing different answers or failing equal ones;
a timeout recorded as a failure, or a failure aborting the run; the warm-up run leaking into the
label; the stability rule; garbage collection left disabled; a restarted run re-measuring finished
work; canary epochs restarting at 0 in a new run (the October bug that dropped good labels); the
error-rate abort; the deadline.
"""
from __future__ import annotations

import gc
import json
import types
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from rqr import harness
from rqr.harness import (HarnessConfig, Timeout, _done_keys, _last_epoch, fingerprint, fingerprints_match,
                         measure, run_labels)


# ----------------------------------------------------------------------------
# fakes
# ----------------------------------------------------------------------------
class Clock:
    def __init__(self):
        self.t = 0.0

    def perf_counter(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    import time as real
    monkeypatch.setattr(harness, "time", types.SimpleNamespace(perf_counter=c.perf_counter, sleep=lambda s: None,
                                                                time=real.time))
    return c


class FakeTier:
    """Each call to run() consumes the next scripted latency (ms) for that SQL, advancing the clock.
    A latency of 'T' raises Timeout, 'E' raises an engine error."""

    def __init__(self, name, clock, script, rows=(("a", 1.0),), timeout_s=10.0):
        self.name, self.clock, self.script, self.rows, self.timeout_s = name, clock, script, rows, timeout_s
        self.calls = {}

    def run(self, sql):
        seq = self.script[sql] if isinstance(self.script, dict) else self.script
        i = self.calls.get(sql, 0)
        self.calls[sql] = i + 1
        v = seq[min(i, len(seq) - 1)]
        if v == "T":
            raise Timeout("cancelled")
        if v == "E":
            raise RuntimeError("relation does not exist")
        self.clock.t += v / 1000.0
        return list(self.rows)


# ----------------------------------------------------------------------------
# fingerprint
# ----------------------------------------------------------------------------
def test_fingerprint_ignores_row_order_and_float_noise():
    a = [("h1", datetime(2026, 8, 1, tzinfo=timezone.utc), 0.1 + 0.2), ("h2", datetime(2026, 8, 2, tzinfo=timezone.utc), 1.5)]
    b = [("h2", datetime(2026, 8, 2, tzinfo=timezone.utc), 1.5), ("h1", datetime(2026, 8, 1, tzinfo=timezone.utc), 0.3)]
    assert fingerprints_match(fingerprint(a), fingerprint(b))


def test_fingerprint_detects_real_differences():
    base = [("h1", 1, 10.0), ("h2", 2, 20.0)]
    assert not fingerprints_match(fingerprint(base), fingerprint(base[:1]))                       # row count
    assert not fingerprints_match(fingerprint(base), fingerprint([("h1", 1, 10.0), ("h3", 2, 20.0)]))  # key
    assert not fingerprints_match(fingerprint(base), fingerprint([("h1", 1, 10.0), ("h2", 2, 20.1)]))  # value
    assert fingerprints_match(fingerprint([]), fingerprint([]))


def test_numeric_and_float_compare_equal():
    """PostgreSQL returns NUMERIC (Decimal) for avg/sum, DuckDB returns DOUBLE."""
    assert fingerprints_match(fingerprint([(Decimal("1.5"), "x")]), fingerprint([(1.5, "x")]))


@pytest.mark.threat
def test_integral_numeric_vs_integer_compare_equal():
    """sum() over an integer column is NUMERIC in PostgreSQL but an integer (HUGEINT) in DuckDB. Same answer,
    so the fingerprints must match; otherwise any future query summing integers is labelled a mismatch."""
    assert fingerprints_match(fingerprint([(Decimal("42"), "x")]), fingerprint([(42, "x")]))


@pytest.mark.threat
def test_timestamp_with_and_without_timezone_compare_equal():
    """The same instant as TIMESTAMPTZ (aware) and TIMESTAMP (naive UTC) should not be a mismatch."""
    aware = datetime(2026, 8, 1, 12, tzinfo=timezone.utc)
    assert fingerprints_match(fingerprint([(aware,)]), fingerprint([(aware.replace(tzinfo=None),)]))


def test_missing_fingerprint_is_not_a_mismatch_by_design():
    """Documented behaviour: if one tier failed or timed out there is nothing to compare."""
    assert fingerprints_match(None, fingerprint([(1,)])) and fingerprints_match(fingerprint([(1,)]), "")


# ----------------------------------------------------------------------------
# measure
# ----------------------------------------------------------------------------
def test_label_is_median_of_warm_runs_without_warmup(clock):
    t = FakeTier("hot", clock, [500, 10, 11, 12, 10])
    m = measure(t, "q", "SELECT 1")
    assert m.status == "STABLE" and m.warmup_ms == pytest.approx(500)
    assert m.latency_ms == pytest.approx(11) and len(m.warm_ms) == 3


def test_noisy_query_is_flagged_high_variance(clock):
    t = FakeTier("hot", clock, [10, 5, 50, 5, 50, 5, 50, 5, 50, 5])
    m = measure(t, "q", "SELECT 1")
    assert m.status == "HIGH_VARIANCE" and len(m.warm_ms) == harness.MAX_WARM


def test_long_query_needs_only_two_warm_runs(clock):
    t = FakeTier("cold", clock, [6000, 6000, 6100])
    m = measure(t, "q", "SELECT 1")
    assert len(m.warm_ms) == 2 and m.status == "STABLE"


@pytest.mark.parametrize("script", [["T"], [10, 10, "T"]])
def test_timeout_is_censored_at_the_tier_cap(clock, script):
    t = FakeTier("cold", clock, script, timeout_s=15)
    m = measure(t, "q", "SELECT 1")
    assert m.status == "CENSORED_TIMEOUT" and m.latency_ms == pytest.approx(15_000)


def test_engine_error_is_recorded_not_raised_and_gc_restored(clock):
    assert gc.isenabled()
    m = measure(FakeTier("hot", clock, ["E"]), "q", "SELECT broken")
    assert m.status == "FAILED" and m.latency_ms is None and "relation does not exist" in m.error
    assert gc.isenabled(), "measure() must re-enable the garbage collector"


# ----------------------------------------------------------------------------
# run_labels
# ----------------------------------------------------------------------------
def _queries(n, eligible=True):
    return [dict(qid=f"q{i}", sql_pg=f"SELECT {i}", sql_duck=f"SELECT {i}", eligible=eligible) for i in range(n)]


def _lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def test_resumes_without_remeasuring(clock, tmp_path):
    cfg = HarnessConfig(out_path=tmp_path / "labels.jsonl", batch_size=5, cooldown_s=0)
    hot, cold = FakeTier("hot", clock, [5]), FakeTier("cold", clock, [7])
    r1 = run_labels(_queries(12), hot, cold, cfg, canaries=[])
    r2 = run_labels(_queries(12), hot, cold, cfg, canaries=[])
    assert r1["measurements"] == 24 and r2["measurements"] == 0
    assert len(_done_keys(cfg.out_path)) == 24


def test_ineligible_queries_are_never_run_on_hot(clock, tmp_path):
    cfg = HarnessConfig(out_path=tmp_path / "l.jsonl", batch_size=4, cooldown_s=0)
    run_labels(_queries(6, eligible=False), FakeTier("hot", clock, [5]), FakeTier("cold", clock, [5]), cfg, [])
    assert {r["tier"] for r in _lines(cfg.out_path)} == {"cold"}


def test_canary_epochs_continue_across_runs(clock, tmp_path):
    """Regression (Oct): every run restarted canary_epoch at 0, so a bad epoch in one run dropped labels
    measured in another run's epoch with the same number."""
    cfg = HarnessConfig(out_path=tmp_path / "l.jsonl", batch_size=2, cooldown_s=0, canary_every=2, canary_burn_in=1)
    canary = [dict(qid="c1", sql_pg="SELECT c", sql_duck="SELECT c")]
    hot, cold = FakeTier("hot", clock, [5]), FakeTier("cold", clock, [5])
    run_labels(_queries(6), hot, cold, cfg, canary)
    first_max = _last_epoch(cfg.out_path)
    n1 = len(_lines(cfg.out_path))
    run_labels(_queries(6) + [dict(qid="new", sql_pg="SELECT n", sql_duck="SELECT n", eligible=True)], hot, cold, cfg, canary)
    later = [r["canary_epoch"] for r in _lines(cfg.out_path)[n1:]]
    assert first_max > 0 and min(later) > first_max


def test_drifting_canary_is_recorded_and_retried(clock, tmp_path):
    cfg = HarnessConfig(out_path=tmp_path / "l.jsonl", batch_size=2, cooldown_s=0, canary_every=2,
                        canary_burn_in=1, canary_retries=2, canary_wait_s=0)
    canary = [dict(qid="c1", sql_pg="SELECT c", sql_duck="SELECT c")]
    hot = FakeTier("hot", clock, {"SELECT c": [10] * 8 + [30] * 100, **{f"SELECT {i}": [5] for i in range(4)}})
    run_labels(_queries(4), hot, FakeTier("cold", clock, [5]), cfg, canary)
    drifts = [r["latency_ms"] for r in _lines(cfg.out_path) if r["qid"] == "canary"]
    assert any(abs(d - 1) > cfg.canary_tolerance for d in drifts), drifts
    assert len(drifts) >= 1 + cfg.canary_retries


def test_error_rate_abort(clock, tmp_path):
    cfg = HarnessConfig(out_path=tmp_path / "l.jsonl", batch_size=10, cooldown_s=0, min_errors_before_abort=3)
    with pytest.raises(RuntimeError, match="failures"):
        run_labels(_queries(10), FakeTier("hot", clock, ["E"]), FakeTier("cold", clock, ["E"]), cfg, [])


def test_deadline_stops_cleanly(clock, tmp_path):
    cfg = HarnessConfig(out_path=tmp_path / "l.jsonl", batch_size=2, cooldown_s=0, deadline=1.0)   # 1970: passed
    r = run_labels(_queries(4), FakeTier("hot", clock, [5]), FakeTier("cold", clock, [5]), cfg, [])
    assert r["stopped"] == "deadline" and r["measurements"] == 0


def test_every_line_is_valid_json_with_the_loader_fields(clock, tmp_path):
    cfg = HarnessConfig(out_path=tmp_path / "l.jsonl", batch_size=3, cooldown_s=0)
    run_labels(_queries(5), FakeTier("hot", clock, [5]), FakeTier("cold", clock, [7]), cfg, [])
    for r in _lines(cfg.out_path):
        assert {"qid", "tier", "index_config", "status", "latency_ms", "fingerprint", "canary_epoch"} <= set(r)
