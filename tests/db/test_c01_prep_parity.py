"""C01 Data prep & tier parity, live.

Threats: the parity check passing when the hot tier lost or changed a row; trimming the hot tier on the
wrong side of the cutoff (drop_chunks removes whole chunks, so a few rows before the cutoff may remain:
that is fine as long as hot_min_time records it and nothing at or after the cutoff is lost).
"""
from __future__ import annotations

from datetime import timedelta

import pytest

from rqr.common import open_pg
from rqr.prep_common import trim_hot, verify_parity


def _since(ctx):
    return f"TIMESTAMPTZ '{ctx.hot_min_time:%Y-%m-%d %H:%M:%S}+00'"


def test_parity_holds_after_preparation(ctx, cold, pg):
    with pg.cursor() as cur:
        verify_parity(cur, cold, "cpu", "time", "hostname", "usage_user", _since(ctx), _since(ctx))


@pytest.mark.parametrize("damage", [
    "DELETE FROM cpu WHERE ctid IN (SELECT ctid FROM cpu ORDER BY time DESC LIMIT 1)",
    "UPDATE cpu SET usage_user = usage_user + 0.000001 WHERE time = (SELECT max(time) FROM cpu) AND hostname = 'host_3'",
    "INSERT INTO cpu SELECT * FROM cpu ORDER BY time DESC LIMIT 1",
])
def test_parity_detects_damage(ctx, cold, damage):
    conn = open_pg(autocommit=False)
    try:
        with conn.cursor() as cur:
            cur.execute(damage)
            with pytest.raises(RuntimeError, match="Parity FAILED"):
                verify_parity(cur, cold, "cpu", "time", "hostname", "usage_user", _since(ctx), _since(ctx))
    finally:
        conn.rollback()
        conn.close()


def test_trim_keeps_everything_at_or_after_the_cutoff(ctx, pg):
    with pg.cursor() as c:
        c.execute("DROP TABLE IF EXISTS trim_t")
        c.execute("CREATE TABLE trim_t (LIKE cpu INCLUDING DEFAULTS)")
        c.execute("SELECT create_hypertable('trim_t','time',chunk_time_interval=>INTERVAL '12 hours', create_default_indexes=>false)")
        c.execute("INSERT INTO trim_t SELECT * FROM cpu")
        cutoff = ctx.simulated_now - timedelta(days=3)
        c.execute("SELECT count(*) FROM trim_t WHERE time >= %s", (cutoff,))
        keep = c.fetchone()[0]
    trim_hot(pg, "trim_t", "time", cutoff.strftime("%Y-%m-%d %H:%M:%S+00"))
    with pg.cursor() as c:
        c.execute("SELECT count(*) FROM trim_t WHERE time >= %s", (cutoff,))
        assert c.fetchone()[0] == keep
        c.execute("SELECT min(time) FROM trim_t")
        assert c.fetchone()[0] >= cutoff - timedelta(hours=12), "only the chunk straddling the cutoff may remain"
        c.execute("DROP TABLE trim_t")


def test_hot_window_matches_the_saved_context(ctx, pg):
    with pg.cursor() as c:
        c.execute("SELECT min(time), max(time) FROM cpu")
        lo, hi = c.fetchone()
    assert lo == ctx.hot_min_time and hi == ctx.simulated_now
    assert ctx.simulated_now - ctx.hot_min_time <= timedelta(days=7, hours=12)
