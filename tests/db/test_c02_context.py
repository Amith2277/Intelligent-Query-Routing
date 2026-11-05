"""C02 Dataset context, live.

Threats: the saved context disagreeing with the live tiers; a stale cached ctx_*.json being used after the
data was reloaded (every feature, eligibility decision and replay window depends on it).
"""
from __future__ import annotations

import json
from datetime import timedelta

import pytest

from rqr import common


def test_saved_context_matches_the_live_tiers(ctx, cold, pg):
    live = common.build_context("tsbs", cold, pg)
    assert live == ctx
    assert ctx.data_start.tzinfo is not None and ctx.total_entities > 0 and ctx.table_rows["cpu"] > 0


@pytest.mark.threat
def test_stale_cached_context_is_detected(ctx, cold, pg):
    """get_context() returns ctx_<dataset>.json whenever it exists, even if the data changed since. It should
    notice that the cache disagrees with the live tiers instead of silently featurizing with old bounds."""
    p = common.OUT / "ctx_tsbs.json"
    original = p.read_text()
    d = json.loads(original)
    d["simulated_now"] = (ctx.simulated_now - timedelta(days=2)).isoformat()
    p.write_text(json.dumps(d))
    try:
        got = common.get_context("tsbs")
        assert got.simulated_now == common.build_context("tsbs", cold, pg).simulated_now, \
            "a stale cached context was returned"
    finally:
        p.write_text(original)
