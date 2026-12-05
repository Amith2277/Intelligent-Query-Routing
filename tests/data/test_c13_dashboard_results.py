"""C13 Dashboard on the REAL result files in ~/rqr/out (read-only).

Threats: the results view showing a number that is not the one in the result files (a parsing or
merge error would put a wrong figure in front of an audience); a section silently missing because a
file's layout changed; a payload the browser cannot parse (NaN in JSON).
"""
from __future__ import annotations

import json

import pytest

from rqr import dashboard as d
from rqr.common import OUT


@pytest.fixture(scope="module")
def res():
    return d.load_results(OUT)


def test_every_section_is_present(res):
    for k in ("steady", "overhead_charged", "splits", "drift", "write_amp", "loso", "transfer",
              "object_storage", "compression", "headline"):
        assert res.get(k), f"results view is missing {k}"


def test_steady_numbers_equal_results_json(res):
    table = json.loads((OUT / "results.json").read_text())["steady"]["table"]
    by = {r["policy"]: r for r in res["steady"]["rows"]}
    for r in table:
        mean = float(r["latency_ratio"].split("±")[0])
        assert by[r["policy"]]["ratio"] == pytest.approx(mean, abs=5e-4), r["policy"]
    assert res["headline"]["router"] == pytest.approx(by["router (dual LightGBM)"]["ratio"])


def test_no_policy_beats_the_oracle(res):
    assert all(r["ratio"] >= 1.0 - 1e-9 for r in res["steady"]["rows"])
    assert all(min(r["values"]) >= 1.0 - 1e-9 for r in res["splits"] if r["values"])


def test_payload_is_strict_json(res):
    s = json.dumps(d._clean(res), default=d._json_default, allow_nan=False)
    assert json.loads(s)["headline"]
