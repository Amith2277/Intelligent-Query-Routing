"""C05 Pools & splits (rqr.build_pools.featurize, rqr.splits).

Threats: the same SQL text in two splits (train/test leakage); unstratified or seed-unstable splits;
leave-one-shape-out leaking the held-out shape into validation; the entity holdout leaking held-out
entities into training; the eligibility rule (a query is routable only if its window starts inside
the hot tier) drifting from its definition.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from rqr.build_pools import featurize
from rqr.querygen import SHAPES, GenConfig, TsbsQueryGenerator
from rqr.splits import dedupe, entity_holdout, leave_one_shape_out, stratified_split


@pytest.fixture
def pool(tsbs_ctx):
    g = TsbsQueryGenerator(GenConfig(tsbs_ctx.data_start, tsbs_ctx.simulated_now), seed=1)
    return featurize([g.sample().to_row() for _ in range(800)], tsbs_ctx)


def test_dedupe_removes_identical_sql(pool):
    dup = pd.concat([pool, pool.iloc[:50].assign(qid=lambda d: d.qid + "_copy")], ignore_index=True)
    out = dedupe(dup)
    assert len(out) == len(pool) and out.sql_pg.is_unique


def test_no_sql_text_in_two_splits(pool):
    p = dedupe(pool)
    split = stratified_split(p, seed=3)
    by_sql = p.assign(split=split).groupby("sql_pg").split.nunique()
    assert (by_sql == 1).all()


def test_split_is_stratified_complete_and_deterministic(pool):
    s1, s2, s3 = stratified_split(pool, seed=5), stratified_split(pool, seed=5), stratified_split(pool, seed=6)
    assert s1.notna().all() and set(s1) == {"train", "val", "test"}
    assert s1.equals(s2) and not s1.equals(s3)
    for shape, g in pool.assign(split=s1).groupby("shape_id"):
        n = len(g)
        assert abs((g.split == "train").sum() - round(0.70 * n)) <= 1, shape
        assert abs((g.split == "val").sum() - round(0.15 * n)) <= 1, shape


def test_leave_one_shape_out_never_leaks_the_held_out_shape(pool):
    seen = []
    for shape, tr, va, te in leave_one_shape_out(pool, seed=0):
        seen.append(shape)
        assert set(pool.loc[te, "shape_id"]) == {shape}
        assert shape not in set(pool.loc[tr, "shape_id"]) | set(pool.loc[va, "shape_id"])
        assert len(set(tr) & set(va)) == 0 and len(set(te) & (set(tr) | set(va))) == 0
    assert sorted(seen) == sorted(pool.shape_id.unique())


def test_entity_holdout_roles():
    df = pd.DataFrame({"entities": [["a"], ["b"], [], ["a", "z"], ["c", "d"], ["y"]]})
    ents = list("abcdefghijklmnopqrstuvwxyz")
    roles, held = entity_holdout(df, ents, frac=0.2, seed=0)
    for e, r in zip(df.entities, roles):
        if not e:
            assert r == "shared"
        else:
            assert r == ("heldout" if held & set(e) else "seen")
    seen = set().union(*df.entities[roles == "seen"].map(set))
    assert not (seen & held)


def test_eligibility_rule(tsbs_ctx):
    """Eligible = time-filtered, parsed without fallback, and lower bound inside the hot tier."""
    hm = tsbs_ctx.hot_min_time
    lit = lambda dt: dt.strftime("TIMESTAMPTZ '%Y-%m-%d %H:%M:%S+00'")
    rows = [dict(qid="in", sql_pg=f"SELECT * FROM cpu WHERE time >= {lit(hm)} LIMIT 5"),
            dict(qid="before", sql_pg=f"SELECT * FROM cpu WHERE time >= {lit(hm - timedelta(seconds=1))} LIMIT 5"),
            dict(qid="notime", sql_pg="SELECT * FROM cpu WHERE hostname = 'h1' LIMIT 5"),
            dict(qid="fallback", sql_pg=f"SELECT * FROM cpu WHERE time >= {lit(hm)} OR hostname = 'h1'")]
    F = featurize(rows, tsbs_ctx).set_index("qid")
    assert F.eligible.to_dict() == {"in": True, "before": False, "notime": False, "fallback": False}


def test_featurize_adds_template_and_bounds(pool):
    for col in ("template_hash", "predicates", "lo_feat", "hi_feat", "eligible"):
        assert col in pool
    assert pool.template_hash.str.len().eq(16).all()
    assert (pd.to_datetime(pool.lo_feat) <= pd.to_datetime(pool.hi_feat)).all()
    # every shape produces at least one routable (eligible) query in a realistic pool
    assert set(pool[pool.eligible].shape_id) == set(SHAPES)
