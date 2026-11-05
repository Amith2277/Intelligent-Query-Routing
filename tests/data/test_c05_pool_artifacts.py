"""C05 on the REAL pools in ~/rqr/out/pools (read-only).

Threats: pools that no longer match the code that featurizes them (a sqlglot upgrade or a feature
change after the pools were built means the stored features are not what the router computes live);
duplicate qids or SQL across splits; the DuckDB bucket migration not applied; broken schema.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rqr.common import POOLS, load_context
from rqr.data import read_jsonl
from rqr.features import FEATURE_NAMES, extract_features

DATASETS = {"tsbs": ("main", "burst", "recov"), "tpch": ("main",), "london": ("main",)}


@pytest.fixture(scope="module", params=list(DATASETS))
def pools(request):
    ds = request.param
    P = pd.concat([read_jsonl(POOLS / f"{ds}_{n}.jsonl").assign(pool=n) for n in DATASETS[ds]], ignore_index=True)
    assert len(P), f"no pools for {ds}"
    return ds, P


def test_schema(pools):
    ds, P = pools
    need = {"qid", "shape_id", "qclass", "sql_pg", "sql_duck", "eligible", "split", "template_hash"} | set(FEATURE_NAMES)
    assert need <= set(P.columns), need - set(P.columns)
    assert P.qid.is_unique
    assert set(P[P.pool == "main"].split) == {"train", "val", "test"}
    assert (P[P.pool != "main"].split == "drift").all()


def test_no_sql_text_in_two_splits(pools):
    _, P = pools
    M = P[P.pool == "main"]
    assert M.sql_pg.is_unique, "main pool must be deduplicated"


def test_duckdb_bucket_migration_applied(pools):
    _, P = pools
    bad = P[P.sql_duck.str.contains(r"time_bucket\(INTERVAL", regex=True)]
    assert bad.empty, f"{len(bad)} DuckDB queries still use the slow time_bucket form, e.g. {bad.qid.head(3).tolist()}"


def test_stored_features_match_the_current_extractor(pools):
    """Recompute features for a sample with today's code and libraries. A difference means the router would
    see different inputs live than it was trained on."""
    ds, P = pools
    ctx = load_context(ds)
    S = P.sample(min(300, len(P)), random_state=0)
    diffs = []
    for _, r in S.iterrows():
        f = extract_features(r.sql_pg, ctx, "postgres")
        for k in FEATURE_NAMES:
            if k == "has_supporting_index":
                continue
            if not np.isclose(float(f[k]), float(r[k]), rtol=1e-9, atol=1e-9):
                diffs.append((r.qid, k, r[k], f[k]))
    assert not diffs, f"{len(diffs)} stored feature values differ from a fresh extraction, e.g. {diffs[:3]}"


def test_eligibility_matches_the_hot_window(pools):
    ds, P = pools
    ctx = load_context(ds)
    lo = pd.to_datetime(P.lo_feat, utc=True)
    expect = (P.has_time_filter == 1) & (P.extraction_fallback_used == 0) & (lo >= pd.Timestamp(ctx.hot_min_time))
    assert (expect == P.eligible).all(), P.qid[expect != P.eligible].head().tolist()
