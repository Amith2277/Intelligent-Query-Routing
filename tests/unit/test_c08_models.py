"""C08 Models & baselines (rqr.models).

Threats: non-deterministic training (results not reproducible); monotone constraints not actually
enforced (more rows scanned predicted faster); the routing margin tuned away from 0 on ties; metric
definitions drifting (oracle must score exactly 1.0); the bootstrap sign convention flipping; the
point-lookup text check misclassifying aggregating SQL it has never seen; and, most important, any
policy reading the TEST labels it is evaluated on (leakage).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rqr import models
from rqr.data import X_of, routable
from rqr.evaluate import frames
from rqr.features import FEATURE_NAMES
from rqr.models import (DualRouter, b_bandit, b_classifier, b_mlp, b_planner_cost, b_ridge, b_rows_threshold,
                        b_shape_rule, b_structure_lookup, is_point_lookup, paired_bootstrap, qerror, route_metrics)


@pytest.fixture
def split(synth_frame):
    df = synth_frame(n=700, seed=1)
    tr, va, te = frames(df)
    return df, tr, va, routable(te)


def _fit(tr, va, seed=42):
    r = DualRouter.fit(tr, va, seed=seed, variant="gbm")
    r.tune_delta(routable(va))
    return r


def test_training_is_deterministic(split):
    _, tr, va, R = split
    a, b = _fit(tr, va), _fit(tr, va)
    assert np.array_equal(a.predict(R)[0], b.predict(R)[0]) and np.array_equal(a.predict(R)[1], b.predict(R)[1])


def test_monotone_constraints_hold(split):
    """Hot and cold predictions must not fall as span or rows scanned grow; hot must not rise with an index."""
    _, tr, va, R = split
    r = _fit(tr, va)
    X = X_of(R.head(60))
    for feat in ("time_range_span_hours", "log_est_rows_scanned", "estimated_selectivity"):
        j = FEATURE_NAMES.index(feat)
        for model in (r.hot, r.cold):
            prev = None
            for scale in (0.5, 1.0, 1.5, 3.0):
                Xs = X.copy()
                Xs[:, j] = Xs[:, j] * scale
                p = model.predict(Xs)
                if prev is not None:
                    assert (p >= prev - 1e-9).all(), feat
                prev = p
    j = FEATURE_NAMES.index("has_supporting_index")
    X0, X1 = X.copy(), X.copy()
    X0[:, j], X1[:, j] = 0, 1
    assert (r.hot.predict(X1) <= r.hot.predict(X0) + 1e-9).all()


def test_tune_delta_prefers_zero_on_ties():
    class Flat:
        def __init__(self, v): self.v = v
        def predict(self, X, num_threads=None): return np.full(len(X), self.v)
    r = DualRouter(Flat(1.0), Flat(5.0))
    val = pd.DataFrame({k: [0.0] * 4 for k in FEATURE_NAMES}).assign(y_hot=[1.0] * 4, y_cold=[2.0] * 4)
    # the grid is np.arange(-1, 1.01, 0.1), whose "zero" is -2.2e-16: equivalent to 0 except on exact ties
    assert r.tune_delta(val) == pytest.approx(0.0, abs=1e-12)


def test_route_metrics_definitions():
    R = pd.DataFrame({"y_hot": [10.0, 300.0, 5.0], "y_cold": [20.0, 100.0, 5.0]})
    oracle = np.array([True, False, True])
    m = route_metrics(R, oracle)
    assert m["latency_ratio"] == pytest.approx(1.0) and m["acc_strict"] == 1.0 and m["costly_misroutes"] == 0
    worst = route_metrics(R, ~oracle)
    assert worst["latency_ratio"] == pytest.approx((20 + 300 + 5) / (10 + 100 + 5))
    assert worst["costly_misroutes"] == pytest.approx(1 / 3)          # 300 vs 100: > 2x and > 100 ms
    charged = route_metrics(R, oracle, overhead_ms=1.0)
    assert charged["latency_ratio"] == pytest.approx((10 + 100 + 5 + 3) / 115)
    assert charged["costly_misroutes"] == 0, "overhead must not count as a misroute"


def test_paired_bootstrap_sign_convention():
    rng = np.random.default_rng(0)
    R = pd.DataFrame({"y_hot": rng.uniform(1, 10, 300), "y_cold": rng.uniform(1, 10, 300)})
    good = (R.y_hot < R.y_cold).to_numpy()
    m, lo, hi = paired_bootstrap(R, good, ~good)
    assert m < 0 and hi < 0, "a negative difference must mean the first policy is better"
    m, lo, hi = paired_bootstrap(R, good, good)
    assert m == lo == hi == 0


def test_qerror():
    q = qerror(np.log([10.0, 20.0]), [10.0, 10.0])
    assert q["q50"] == pytest.approx(1.5) and q["n"] == 2


@pytest.mark.parametrize("sql,point", [
    ("SELECT time, hostname, usage_user FROM cpu WHERE time > '2026-08-30' ORDER BY time DESC LIMIT 10", True),
    ("SELECT max(usage_user) FROM cpu", False),
    ("select AVG (usage_user) from cpu", False),
    ("SELECT hostname FROM cpu GROUP\n BY hostname", False),
    ("SELECT count(*) FROM cpu", False),
    ("SELECT sum(x) OVER (PARTITION BY h) FROM cpu", False),
    ("SELECT count_hosts, max_usage FROM summary LIMIT 5", True),           # names containing count/max
    ("SELECT stddev_samp(usage_user) FROM cpu", False),
    ("SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY usage_user) FROM cpu", False),
])
def test_point_lookup_check_known_forms(sql, point):
    assert is_point_lookup(sql) is point


@pytest.mark.threat
@pytest.mark.parametrize("sql", [
    "SELECT approx_count_distinct(hostname) FROM cpu",
    "SELECT string_agg(hostname, ',') FROM cpu",
    "SELECT array_agg(usage_user) FROM cpu",
    "SELECT first(usage_user, time) FROM cpu",              # TimescaleDB
    "SELECT median(usage_user) FROM cpu",                   # DuckDB
    "SELECT DISTINCT hostname FROM cpu WHERE time > '2026-08-01'",
])
def test_point_lookup_check_catches_other_aggregates(sql):
    """Aggregating SQL outside today's workload must not be sent straight to hot as a 'point lookup'."""
    assert not is_point_lookup(sql)


def test_no_policy_reads_the_test_labels(split):
    """Leakage check: scramble the labels of the evaluation set; every policy's decisions must not change."""
    _, tr, va, R = split
    tv = routable(pd.concat([tr, va]))
    rng = np.random.default_rng(9)
    R2 = R.copy()
    R2["y_hot"], R2["y_cold"] = rng.permutation(R.y_hot.to_numpy()), rng.permutation(R.y_cold.to_numpy())
    router = _fit(tr, va)
    policies = {
        "router": lambda X: router.to_hot(X),
        "rows": lambda X: b_rows_threshold(tv, X),
        "planner": lambda X: b_planner_cost(tv, X),
        "shape": lambda X: b_shape_rule(X),
        "structure": lambda X: b_structure_lookup(tv, X),
        "ridge": lambda X: b_ridge(tr, va, X),
        "mlp": lambda X: b_mlp(tr, va, X, 0),
        "classifier": lambda X: b_classifier(routable(tr), routable(va), X, 0),
        "bandit": lambda X: b_bandit(routable(tr), routable(va), X, 0, epochs=1),
    }
    leaks = [n for n, fn in policies.items() if not np.array_equal(np.asarray(fn(R)), np.asarray(fn(R2)))]
    assert not leaks, f"policies whose decisions depend on test labels: {leaks}"
