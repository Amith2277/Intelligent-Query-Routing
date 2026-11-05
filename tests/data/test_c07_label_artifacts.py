"""C07 on the REAL label files in ~/rqr/out (read-only).

Threats: labels for queries that are not in any pool; impossible latencies; unknown statuses;
canary epochs going backwards (the October restart bug) in files written after the fix;
cross-engine mismatches; label coverage too low for the routing results to mean much.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from rqr.common import OUT, POOLS
from rqr.data import load_labels, read_jsonl, routable, load_dataset

DATASETS = {"tsbs": ("main", "burst", "recov"), "tpch": ("main",), "london": ("main",)}
STATUSES = {"STABLE", "HIGH_VARIANCE", "CENSORED_TIMEOUT", "FAILED"}


@pytest.fixture(scope="module", params=list(DATASETS))
def labels(request):
    ds = request.param
    L = read_jsonl(OUT / f"labels_{ds}.jsonl")
    assert len(L), f"no labels for {ds}"
    return ds, L


def test_every_label_belongs_to_a_pool_query(labels):
    ds, L = labels
    qids = set(pd.concat([read_jsonl(POOLS / f"{ds}_{n}.jsonl") for n in DATASETS[ds]]).qid)
    stray = set(L[L.qid != "canary"].qid) - qids
    assert not stray, f"{len(stray)} labels for unknown qids, e.g. {sorted(stray)[:3]}"


def test_values_and_statuses_are_valid(labels):
    _, L = labels
    M = L[L.qid != "canary"]
    assert set(M.status) <= STATUSES
    ok = M[M.status != "FAILED"].latency_ms
    assert ok.notna().all() and (ok > 0).all() and np.isfinite(ok).all()
    assert set(M.tier) <= {"hot", "cold"}


def test_canary_epochs_never_go_backwards(labels):
    """Files written after the Nov 4 fix continue the epoch across runs. A decrease means two runs share
    epoch numbers again and the bad-epoch filter can drop the wrong labels."""
    _, L = labels
    e = L.canary_epoch.to_numpy()
    back = np.flatnonzero(e[1:] < e[:-1])
    assert back.size == 0, f"epoch decreases at lines {back[:5].tolist()}"


def test_no_cross_engine_mismatches_and_good_coverage(labels):
    ds, _ = labels
    W, info = load_labels(ds)
    assert info["result_mismatch"] == 0
    df = load_dataset(ds, pools=("main",))
    elig = df[df.eligible]
    cover = len(routable(elig)) / len(elig)
    assert cover >= 0.85, f"only {cover:.0%} of eligible main-pool queries have usable labels on both tiers"


def test_dropped_share_for_throttling_is_small(labels):
    ds, _ = labels
    _, info = load_labels(ds)
    share = info.get("dropped_for_bad_epochs", 0) / max(1, info["n_measurements"])
    assert share < 0.10, f"{share:.1%} of {ds} labels dropped for throttled epochs"
