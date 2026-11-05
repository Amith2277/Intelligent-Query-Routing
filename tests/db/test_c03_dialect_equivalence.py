"""C03 Query generation, live: the PostgreSQL and DuckDB renderings of every generated query must return
the same answer on the two tiers (the property the whole routing comparison rests on).

Threats: a shape whose two renderings differ (bucket origin, ORDER/LIMIT ties, join, threshold); the
cross-engine fingerprint failing equal answers.
"""
from __future__ import annotations

import pytest

from rqr.common import PG_DSN, TIMEOUT_S, open_cold
from rqr.harness import DuckTier, PostgresTier, fingerprint, fingerprints_match
from rqr.querygen import SHAPES, GenConfig, TsbsQueryGenerator


@pytest.fixture(scope="module")
def tiers():
    return PostgresTier(PG_DSN, TIMEOUT_S), DuckTier(open_cold(), TIMEOUT_S)


@pytest.mark.parametrize("shape", list(SHAPES))
def test_both_renderings_return_the_same_answer(shape, ctx, tiers, n_hosts):
    hot, cold = tiers
    g = TsbsQueryGenerator(GenConfig(ctx.data_start, ctx.simulated_now, n_hosts=n_hosts, max_width_s=5 * 86400,
                                     end_age_mean_h=12.0), seed=list(SHAPES).index(shape))
    checked, bad = 0, []
    for _ in range(200):
        s = g.sample(shape)
        if s.lo < ctx.hot_min_time:
            continue                                   # ineligible: the hot tier does not hold that data
        a, b = hot.run(s.sql_pg), cold.run(s.sql_duck)
        if not fingerprints_match(fingerprint(a), fingerprint(b)):
            bad.append((s.qid, len(a), len(b), s.sql_pg[:160]))
        checked += 1
        if checked == 15:
            break
    assert checked >= 5, f"too few eligible {shape} queries generated"
    assert not bad, f"{len(bad)}/{checked} {shape} queries differ between engines, e.g. {bad[:2]}"
