"""C09-C11 on the REAL result files in ~/rqr/out (read-only).

Threats: result files missing fields the write-up quotes; numbers that are impossible (a policy beating
the oracle, a negative regret); the drift replay or advisor reading cost files with missing candidates;
the router variant file naming a variant that does not exist.
"""
from __future__ import annotations

import json

import pytest

from rqr.candidates import CANDIDATES
from rqr.common import OUT
from rqr.models import VARIANTS


def load(name):
    p = OUT / name
    assert p.exists(), f"missing {p}"
    return json.loads(p.read_text())


def test_router_variant_is_known():
    v = load("router_variant.json")
    assert v["variant"] in VARIANTS and {r["variant"] for r in v["cv"]} == set(VARIANTS)


@pytest.mark.threat
def test_results_json_holds_the_headline_table():
    """The steady-state policy table (router 1.111 vs static 3.535, ...) is what the write-up quotes. It is
    written to results.md only; results.json should carry it too so numbers can be checked by code."""
    s = load("results.json")["steady"]
    assert "table" in s, f"results.json['steady'] has only {sorted(s)}"


def test_results_are_physically_possible():
    r = load("results.json")
    for row in r["loso"]:
        for k, v in row.items():
            if isinstance(v, float):
                assert v >= 1.0 - 1e-9, (row["held_out_shape"], k, v)
    for ds in ("transfer_tpch", "transfer_london"):
        for row in r[ds]:
            assert row["latency_ratio"] >= 1.0 - 1e-9 and 0 <= row["hot_share"] <= 1, row
    assert r["steady"]["n_test"] > 200


def test_robustness_results():
    r = load("robustness.json")
    t = {row["policy"]: row for row in r["split_variation"]["table"]}
    assert len(r["split_variation"]["split_seeds"]) >= 10
    for name, row in t.items():
        assert 1.0 - 1e-9 <= row["min"] <= row["mean"] <= row["max"], name


def test_compression_results():
    r = load("compression_results.json")
    assert r["info"]["mismatches"] == 0
    rows = {x["policy"]: x for x in r["fixed"]}
    best = min(v["ratio"] for v in rows.values())
    assert best >= 1.0 - 1e-9, "nothing can beat the per-query best of all four configurations"


def test_write_amp_costs_cover_every_candidate():
    w = load("write_amp.json")
    assert set(w["slowdown_pct"]) == set(CANDIDATES)
    assert all(0 <= v < 100 for v in w["slowdown_pct"].values())
    assert w["method"]["reps"] >= 5 and w["method"]["order"].startswith("randomized")
    for c in CANDIDATES:
        lo, hi = w["slowdown_ci95"][c]
        assert lo <= w["slowdown_pct_raw"][c] <= hi


def test_drift_results():
    d = load("drift_results.json")
    assert {r["system"] for r in d} >= {"router frozen", "router adaptive", "static recency"}
    for r in d:
        assert r["regret_s"] >= 0 and r["ratio_steady"] >= 1.0 - 1e-9, r["system"]
