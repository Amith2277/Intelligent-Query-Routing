"""C12 End to end (formerly tests/test_synthetic.py; the two tests are unchanged).

Logic test with SYNTHETIC labels that contain a known hot/cold crossover and a known index
benefit. Passes if the pipeline recovers them: the router must beat the static recency rule,
and the advisor must create the index whose benefit is built in. Needs the pools and context the
smoke pipeline builds under ~/rqr/smoke, so it runs as the last step of scripts/smoke_test.sh:

    bash scripts/run_tests.sh e2e
"""
import numpy as np
import pandas as pd

from rqr import data
from rqr import drift
from rqr import evaluate
from rqr.candidates import CANDIDATES, matching
from rqr.common import POOLS, get_context
from rqr.models import DualRouter, route_metrics, b_static_recency
from rqr.data import routable


def synth(dataset="tsbs", seed=0):
    ctx = get_context(dataset)
    rng = np.random.default_rng(seed)
    P = pd.concat([data.read_jsonl(POOLS / f"{dataset}_{n}.jsonl").assign(pool=n) for n in ("main", "burst", "recov")], ignore_index=True)
    rows = np.exp(P.log_est_rows_scanned)
    noise = lambda: np.exp(rng.normal(0, 0.1, len(P)))
    c_star = float(np.median(rows[P.eligible]))               # crossover at the median eligible query
    a = 40.0 / c_star
    P["y_hot"] = (2 + rows * a) * noise()                     # hot: cheap start, scales with rows scanned
    P["y_cold"] = (2 + c_star * a * 0.9 + rows * a * 0.1) * noise()   # cold: fixed overhead, flat scaling
    P["y_hot"] = np.where(P.eligible, P.y_hot, np.nan)
    for c in CANDIDATES:                                    # every candidate halves the hot latency of matching queries
        m = np.array([c in matching(r, ctx) for r in P.to_dict("records")])
        P[f"y_hot_{c}"] = np.where(m & P.eligible, P.y_hot * 0.4, np.nan)
    for col in ("cens_hot", "cens_cold", "mismatch", "hv_hot", "hv_cold"):
        P[col] = False
    P["plan_cost"] = np.nan
    return P, ctx


def test_router_learns_crossover():
    P, ctx = synth()
    tr, va, te = evaluate.frames(P)
    router = DualRouter.fit(tr, va)
    router.tune_delta(routable(va))
    R = routable(te)
    r = route_metrics(R, router.to_hot(R))["latency_ratio"]
    s = route_metrics(R, b_static_recency(R))["latency_ratio"]
    print(f"router {r:.3f} vs static {s:.3f} vs oracle 1.000 (n={len(R)})")
    assert r < s - 0.02 and r < 1.15, "router should learn the crossover and beat the static rule"


def test_advisor_creates_index_when_benefit_is_large():
    P, ctx = synth()
    S, index_of = drift.build_universe(P, ctx)
    tr, va, _ = evaluate.frames(P)
    router = DualRouter.fit(tr, va)
    slow = {c: 3.0 for c in CANDIDATES}
    build = {c: 1.0 for c in CANDIDATES}
    res = drift.simulate(S, index_of, router, tr, "frozen", True, 1.0, 0, slow, build)       # tiny cost -> should create
    res0 = drift.simulate(S, index_of, router, tr, "frozen", False, 1.0, 0, slow, build)
    res_hi = drift.simulate(S, index_of, router, tr, "frozen", True, 1e9, 0, slow, build)    # huge cost -> must not create
    print("advisor log (low cost):", res["advisor_log"][:6])
    assert any(a == "create" for _, a, *_ in res["advisor_log"]), "advisor never created an index"
    assert res["chosen"].sum() < res0["chosen"].sum(), "index should lower total latency"
    assert not any(a == "create" for _, a, *_ in res_hi["advisor_log"]), "advisor created an index despite a huge cost"
    print(f"total latency without advisor {res0['chosen'].sum()/1000:.2f}s, with {res['chosen'].sum()/1000:.2f}s")


if __name__ == "__main__":
    test_router_learns_crossover()
    test_advisor_creates_index_when_benefit_is_large()
    print("synthetic pipeline tests passed")
