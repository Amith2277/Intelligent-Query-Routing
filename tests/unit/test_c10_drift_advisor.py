"""C10 Drift replay & index advisor (rqr.drift, rqr.candidates).

Threats: the advisor creating an index before its benefit streak, exceeding MAX_ACTIVE, using an
index before it is built, never dropping one, or ignoring the decay; the replay using the wrong
latency once an index exists; the recovery metric misreporting edge cases; candidate matching
disagreeing with the partial-index predicates actually created.
"""
from __future__ import annotations

import math
import re
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from rqr import drift
from rqr.candidates import CANDIDATES, _lit, cutoff, ddl, matches
from rqr.drift import CREATE_RATIO, CYCLE, HALF_LIFE_CYCLES, MAX_ACTIVE, QPS, STREAK, Advisor, eff_hot, recovery, summarize


def advisor(lam=1.0, build_s=None, slow=None):
    slow = slow or {c: 1.0 for c in CANDIDATES}
    build_s = build_s or {c: 1.0 for c in CANDIDATES}
    return Advisor(lam, joint=False, slow=slow, build_s=build_s)


def feed(a, cand, gain):
    """Add `gain` ms of benefit to one candidate for this cycle."""
    a.observe({"match": [cand]}, math.log(gain + 1.0), 0.0, 0.0)   # exp(ph0) - exp(ph1) = gain


def test_creates_only_after_the_streak_and_activates_after_build():
    a = advisor(build_s={c: CYCLE / QPS * 2 for c in CANDIDATES})          # 2 cycles to build
    for cyc in range(1, STREAK + 1):
        feed(a, "C1", 10.0)
        a.cycle_end(cyc)
        created = any(x[1] == "create" for x in a.log)
        assert created == (cyc >= STREAK), cyc
    assert "C1" in a.pending and "C1" not in a.active
    a.cycle_end(STREAK + 1)
    assert "C1" not in a.active
    a.cycle_end(STREAK + 2)
    assert "C1" in a.active, "usable once the build cycles have passed"


def test_benefit_below_create_ratio_never_creates():
    """The benefit is a decayed running sum: a per-cycle gain g settles at g / (1 - decay) before each check.
    Keep that below CREATE_RATIO x cost and nothing may be created, however long it runs."""
    a = advisor()
    g = 0.9 * CREATE_RATIO * 1.0 * (1 - a.decay)
    for cyc in range(1, 60):
        feed(a, "C2", g)
        a.cycle_end(cyc)
    assert not a.log


def test_drops_after_sustained_low_benefit():
    a = advisor()
    cyc = 0
    for _ in range(STREAK):
        cyc += 1
        feed(a, "C3", 10.0)
        a.cycle_end(cyc)
    for _ in range(5):
        cyc += 1
        a.cycle_end(cyc)
    assert "C3" in a.active
    for _ in range(STREAK + 10):
        cyc += 1
        a.cycle_end(cyc)
    assert "C3" not in a.active and a.log[-1][1] == "drop"


def test_max_active_is_respected():
    extra = [f"C{i}" for i in range(4, 7)]
    import rqr.drift as d
    cands = tuple(CANDIDATES) + tuple(extra)
    old = d.CANDIDATES
    d.CANDIDATES = cands
    try:
        a = Advisor(1.0, False, {c: 1.0 for c in cands}, {c: 1.0 for c in cands})
        for cyc in range(1, 10):
            for c in cands:
                feed(a, c, 10.0)
            a.cycle_end(cyc)
            assert len(a.active) + len(a.pending) <= MAX_ACTIVE
    finally:
        d.CANDIDATES = old


def test_gain_decays_with_the_half_life():
    a = advisor(lam=1e9)
    feed(a, "C1", 100.0)
    for cyc in range(1, int(HALF_LIFE_CYCLES) + 1):
        a.cycle_end(cyc)
    assert a.gain["C1"] == pytest.approx(50.0)


def test_disabled_advisor_does_nothing():
    a = Advisor(1.0, False, {c: 1.0 for c in CANDIDATES}, {c: 1.0 for c in CANDIDATES}, enabled=False)
    for cyc in range(1, 10):
        feed(a, "C1", 1e6)
        a.cycle_end(cyc)
    assert not a.active and not a.pending and not a.log


def test_joint_gain_counts_only_what_survives_routing():
    a = Advisor(1.0, True, {c: 1.0 for c in CANDIDATES}, {c: 1.0 for c in CANDIDATES})
    a.observe({"match": ["C1"]}, math.log(100), math.log(50), math.log(10))   # query goes cold anyway
    assert a.gain["C1"] == pytest.approx(0.0)
    a.observe({"match": ["C1"]}, math.log(100), math.log(50), math.log(80))   # hot 100 -> 50, cold 80
    assert a.gain["C1"] == pytest.approx(80 - 50)


def test_effective_hot_latency_uses_ready_indexes_only():
    row = {"y_hot": 10.0, "match": ["C1", "C2"], "yh_C1": 4.0, "yh_C2": float("nan")}
    assert eff_hot(row, set()) == 10.0
    assert eff_hot(row, {"C1"}) == 4.0
    assert eff_hot(row, {"C2"}) == 10.0, "a missing with-index label falls back to the base label"
    assert eff_hot({**row, "yh_C1": 15.0}, {"C1"}) == 10.0, "never worse than without the index"


def _res(ratios):
    """phase timeline: 600 steady, 600 burst, 600 recovery; oracle 1 ms per query."""
    phase = np.array(["steady"] * 600 + ["incident_burst"] * 600 + ["recovery"] * 600)
    return dict(chosen=np.asarray(ratios, float), oracle=np.ones(1800), phase=phase)


def test_recovery_zero_when_never_degraded():
    r0, rec, _ = recovery(_res(np.full(1800, 1.05)))
    assert r0 == pytest.approx(1.05) and rec == 0


def test_recovery_counts_queries_until_back_in_band():
    """400 queries at 2x the oracle from the burst start. The 200-query rolling ratio is back within 10% once
    at most 20 of the last 200 queries are slow, i.e. at query 1179, which is 579 queries after onset."""
    c = np.full(1800, 1.0)
    c[600:1000] = 2.0
    _, rec, _ = recovery(_res(c))
    assert 578 <= rec <= 580


def test_recovery_none_when_it_never_recovers():
    c = np.full(1800, 1.0)
    c[600:] = 3.0
    assert recovery(_res(c))[1] is None


@pytest.mark.threat
def test_recovery_refuses_a_timeline_without_a_burst():
    """With no incident phase, 'recovery' is undefined; it must not silently measure from query 0."""
    res = dict(chosen=np.ones(1200), oracle=np.ones(1200), phase=np.array(["steady"] * 1200))
    try:
        out = recovery(res)
    except (ValueError, AssertionError):
        return
    assert out[1] is None, f"returned recovery={out[1]} for a timeline with no burst"


def test_summarize_burst_halves_only_when_long_enough():
    res = _res(np.ones(1800))
    s = summarize(res)
    assert s["steady"] == 1.0 and s["regret_s"] == 0.0 and "burst_first500" not in s
    long = dict(chosen=np.ones(2400), oracle=np.ones(2400),
                phase=np.array(["steady"] * 600 + ["incident_burst"] * 1200 + ["recovery"] * 600))
    assert "burst_first500" in summarize(long)


# ----------------------------------------------------------------------------
# candidates
# ----------------------------------------------------------------------------
def _row(ctx, **kw):
    base = dict(dataset="tsbs", eligible=True, lo_feat=(ctx.simulated_now - timedelta(hours=2)).isoformat(),
                has_entity_filter=1, has_limit=1, has_order_by=1, num_joins=0,
                sql_pg="SELECT * FROM cpu WHERE usage_user > 90.0")
    base.update(kw)
    return base


def test_candidate_matching_rules(tsbs_ctx):
    c = tsbs_ctx
    old = (c.simulated_now - timedelta(hours=30)).isoformat()
    assert matches("C1", _row(c), c) and not matches("C1", _row(c, has_entity_filter=0), c)
    assert not matches("C1", _row(c, lo_feat=old), c)
    assert matches("C2", _row(c), c) and matches("C2", _row(c, sql_pg="... usage_user > 80.0"), c)
    assert not matches("C2", _row(c, sql_pg="... usage_user > 79.9"), c)
    assert matches("C3", _row(c, has_entity_filter=0), c) and not matches("C3", _row(c, has_entity_filter=0, num_joins=1), c)
    for cand in CANDIDATES:
        assert not matches(cand, _row(c, dataset="london"), c) and not matches(cand, _row(c, eligible=False), c)


def test_partial_index_predicates_agree_with_matching(tsbs_ctx):
    """matches() promises the query can use the index; that holds only if it uses the same cutoff and
    threshold as the CREATE INDEX statement."""
    cut = _lit(cutoff(tsbs_ctx))
    assert cut in ddl("C1", tsbs_ctx)[0] and cut in ddl("C3", tsbs_ctx)[0]
    assert re.search(r"WHERE usage_user > 80\b", ddl("C2", tsbs_ctx)[0])
    edge = _row(tsbs_ctx, lo_feat=cutoff(tsbs_ctx).isoformat())
    assert matches("C1", edge, tsbs_ctx), "a window starting exactly at the cutoff satisfies time >= cutoff"
