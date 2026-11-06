"""C09 Evaluation & robustness (rqr.evaluate, rqr.robustness, rqr.rule_baseline, rqr.compression_baseline analysis helpers).

Threats: re-splitting that touches the drift pools or loses stratification; frames that mix pools;
decision overhead charged to the wrong policies or classes; win/tie/loss verdicts inverted;
the compression analysis keeping throttled or mismatched labels.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rqr import common
from rqr.evaluate import COST_CLASS, all_policies, charged, frames
from rqr.data import routable
from rqr.models import DualRouter, route_metrics
from rqr.robustness import resplit, verdict


def test_frames_take_only_the_main_pool(synth_frame):
    df = synth_frame(n=200, seed=2)
    df = pd.concat([df, df.head(30).assign(pool="burst", split="drift")], ignore_index=True)
    tr, va, te = frames(df)
    assert set(tr.pool) == set(va.pool) == set(te.pool) == {"main"}
    assert len(tr) + len(va) + len(te) == (df.pool == "main").sum()


def test_resplit_redraws_main_only_and_keeps_strata(synth_frame):
    df = synth_frame(n=400, seed=3)
    df = pd.concat([df, df.head(40).assign(pool="burst", split="drift", qid=lambda d: d.qid + "b")], ignore_index=True)
    before = df.copy()
    a, b = resplit(df, 1000), resplit(df, 1001)
    pd.testing.assert_frame_equal(df, before)                                    # input untouched
    assert (a[a.pool == "burst"].split == "drift").all()
    assert not a[a.pool == "main"].split.equals(b[b.pool == "main"].split)
    m = a[a.pool == "main"]
    for shape, g in m.groupby("shape_id"):
        assert abs((g.split == "train").mean() - 0.70) < 0.1, shape


@pytest.mark.parametrize("lo,hi,v", [(-0.3, -0.1, "win"), (0.1, 0.2, "loss"), (-0.1, 0.1, "tie"), (-0.1, 0.0, "tie")])
def test_verdicts(lo, hi, v):
    assert verdict(lo, hi) == v


def test_every_policy_has_a_cost_class_or_defaults_to_model(synth_frame):
    df = synth_frame(n=500, seed=4)
    tr, va, te = frames(df)
    R = routable(te)
    r = DualRouter.fit(tr, va, variant="gbm")
    pol = all_policies(tr, va, R, r, 0)
    assert "planner-cost rule" in pol and "router + point-lookup bypass" in pol
    for name, th in pol.items():
        assert len(th) == len(R) and np.asarray(th).dtype == bool, name
    assert set(COST_CLASS.values()) <= {"none", "features", "explain", "bypass"}


def test_charged_overhead_is_added_per_policy_and_class(synth_frame):
    df = synth_frame(n=400, seed=5)
    R = routable(frames(df)[2])
    n = len(R)
    oh = dict(none=np.zeros(n), features=np.full(n, 1.0), model=np.full(n, 2.0), explain=np.full(n, 0.5),
              bypass=np.full(n, 0.25))
    pol = {"static recency rule": np.ones(n, bool), "rows-threshold rule": np.ones(n, bool),
           "router (dual LightGBM)": np.ones(n, bool)}
    t, per = charged(R, pol, oh)
    t = t.set_index("policy")
    base = route_metrics(R, np.ones(n, bool))["total_s"]
    for name, ms in (("static recency rule", 0.0), ("rows-threshold rule", 1.0), ("router (dual LightGBM)", 2.0)):
        assert t.loc[name, "ratio_charged"] == pytest.approx(t.loc[name, "ratio_free"] * (base + ms * n / 1000) / base)
    for c in R.qclass.unique():
        assert f"ratio_charged_{c}" in t.columns


def test_compression_session_labels_drop_bad_epochs_and_flag_mismatches(monkeypatch):
    from rqr import compression_baseline as cb
    from rqr.harness import fingerprint
    p = common.OUT / "labels_tsbs_compression.jsonl"
    monkeypatch.setattr(cb, "LABELS", p)
    fp = lambda v: fingerprint([("x", v)])
    rows = [dict(qid="canary", index_config="canary", latency_ms=1.0, canary_epoch=1, status="STABLE", fingerprint=None)]
    for q, ep in (("a", 1), ("b", 1), ("z", 2)):
        for cfg, ms in (("plain", 5.0), ("comp_all", 2.0), ("comp_24h", 3.0), ("cold", 9.0)):
            rows.append(dict(qid=q, index_config=cfg, latency_ms=ms, canary_epoch=ep, status="STABLE",
                             fingerprint=fp(2.0 if (q == "b" and cfg == "cold") else 1.0)))
    rows.append(dict(qid="canary", index_config="canary", latency_ms=1.0, canary_epoch=2, status="STABLE", fingerprint=None))
    rows.append(dict(qid="canary", index_config="canary", latency_ms=1.9, canary_epoch=3, status="STABLE", fingerprint=None))
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    y, cens, mism, info = cb.session_labels()
    assert "z" not in y.index and info["dropped_bad_epochs"] == 4
    assert bool(mism["b"]) and not bool(mism["a"]) and info["mismatches"] == 1
    assert y.loc["a", "comp_all"] == 2.0


def test_compression_bootstrap_is_zero_for_identical_policies():
    from rqr.compression_baseline import boot
    a = np.arange(1.0, 101.0)
    assert boot(a, a, a) == (0.0, 0.0)


def test_point_rule_sends_only_point_lookups_hot():
    """Model-free hybrid baseline (rqr.rule_baseline): text check only, no features or model."""
    from rqr.rule_baseline import point_rule
    R = pd.DataFrame({"sql_pg": ["SELECT * FROM cpu WHERE hostname = 'h1' ORDER BY time DESC LIMIT 5",
                                 "SELECT max(usage_user) FROM cpu WHERE time > now() - interval '1 hour'",
                                 "SELECT hostname, avg(usage_user) FROM cpu GROUP BY hostname",
                                 "SELECT DISTINCT hostname FROM cpu"]})
    assert point_rule(R).tolist() == [True, False, False, False]
