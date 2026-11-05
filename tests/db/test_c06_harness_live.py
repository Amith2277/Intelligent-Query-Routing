"""C06 Measurement harness, live engines.

Threats: a timeout that does not fire or leaves the connection unusable; maintenance statements (index
builds) leaving statement_timeout disabled; a real query not producing a stable label and fingerprint.
"""
from __future__ import annotations

import time

import pytest

from rqr.common import PG_DSN, open_cold
from rqr.harness import DuckTier, PostgresTier, Timeout, measure


def test_postgres_timeout_fires_and_the_connection_survives():
    t = PostgresTier(PG_DSN, timeout_s=0.5)
    t0 = time.time()
    with pytest.raises(Timeout):
        t.run("SELECT pg_sleep(3)")
    assert time.time() - t0 < 2.5
    assert t.run("SELECT 1") == [(1,)]


def test_maintenance_restores_the_statement_timeout():
    t = PostgresTier(PG_DSN, timeout_s=0.5)
    t.execute("SELECT pg_sleep(0.7)")                   # allowed: maintenance has no timeout
    assert t.run("SHOW statement_timeout") == [("500ms",)]
    with pytest.raises(Timeout):
        t.run("SELECT pg_sleep(2)")


def test_duckdb_timeout_interrupts_and_the_connection_survives():
    t = DuckTier(open_cold(threads=1), timeout_s=0.5)
    t0 = time.time()
    with pytest.raises(Timeout):
        t.run("SELECT sum(a.range * b.range) FROM range(200000000) a, range(1000) b")
    assert time.time() - t0 < 5
    assert t.run("SELECT 42") == [(42,)]


def test_real_query_gives_a_stable_label(ctx):
    t = PostgresTier(PG_DSN, timeout_s=10)
    m = measure(t, "q", "SELECT hostname, max(usage_user) FROM cpu GROUP BY hostname ORDER BY hostname")
    assert m.status in ("STABLE", "HIGH_VARIANCE") and m.latency_ms > 0
    assert m.fingerprint.startswith("20:")
