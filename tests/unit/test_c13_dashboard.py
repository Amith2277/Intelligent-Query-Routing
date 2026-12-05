"""C13 Dashboard (rqr.dashboard): results view and query demo.

Threats: the SELECT-only guard letting a write, a second statement or a CTE through to the tiers; the
results view misreading the "mean ± sd" strings or flipping a significance verdict; the demo's
decision drifting from the router that was evaluated (a different tier than DualRouter.to_hot for
the same query, or the eligibility rule / point-lookup bypass applied in a different order than in
evaluation); the DuckDB rewrite dropping the partition filter; the HTTP layer accepting non-JSON or
oversized bodies, or turning a rejected query into a 500; the page loading anything from the network.
"""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from rqr import dashboard as d
from rqr.data import routable
from rqr.evaluate import frames
from rqr.models import DualRouter, is_point_lookup

UTC = timezone.utc
TSBS_Q = ("SELECT hostname, avg(usage_user) AS a FROM cpu WHERE time >= TIMESTAMPTZ '2026-08-30 00:00:00+00' "
          "AND time < TIMESTAMPTZ '2026-08-31 00:00:00+00' GROUP BY hostname")


# ---------------------------------------------------------------- SELECT guard
@pytest.mark.parametrize("sql", [TSBS_Q, TSBS_Q + ";", "  select 1  ", "SELECT * FROM cpu c JOIN tags t ON t.hostname = c.hostname"])
def test_plain_selects_are_accepted(sql):
    out = d.check_select(sql)
    assert not out.endswith(";") and out.lower().startswith("select")


@pytest.mark.parametrize("sql", [
    "", "   ", "DROP TABLE cpu", "DELETE FROM cpu", "UPDATE cpu SET usage_user = 0",
    "INSERT INTO cpu SELECT * FROM cpu", "SELECT 1; SELECT 2", "SELECT 1; DROP TABLE cpu",
    "WITH a AS (SELECT 1) SELECT * FROM a", "SELECT * INTO new_t FROM cpu", "CREATE TABLE x AS SELECT 1",
    "SELECT 1 UNION SELECT 2", "COPY cpu TO '/tmp/x'", "this is not sql (",
])
def test_everything_else_is_rejected(sql):
    with pytest.raises(d.QueryRejected):
        d.check_select(sql)


# ---------------------------------------------------------------- results view
def _write(tmp, name, obj):
    (tmp / name).write_text(json.dumps(obj))


@pytest.fixture
def out_dir(tmp_path):
    _write(tmp_path, "results.json", {
        "steady": {"n_test": 10,
                   "table": [{"policy": "router (dual LightGBM)", "latency_ratio": "1.167 ± 0.010", "acc_band10": "0.867 ± 0.015", "p95_ms": "43.7 ± 0.0"},
                             {"policy": "router + point-lookup bypass", "latency_ratio": "1.102 ± 0.004"},
                             {"policy": "static recency rule", "latency_ratio": "3.395 ± 0.000"},
                             {"policy": "planner-cost rule", "latency_ratio": "1.214 ± 0.000"},
                             {"policy": "oracle", "latency_ratio": "1.000"}],
                   "bootstrap": {"planner-cost rule": {"diff": -0.03, "lo": -0.2, "hi": 0.1, "verdict": "no significant difference"}},
                   "overhead_charged": [{"policy": "router (dual LightGBM)", "overhead": "features+model", "median_oh_ms": 0.8,
                                         "ratio_free": 1.18, "ratio_charged": 1.32}]},
        "overhead": {"uncached_ms": {"p50": 0.81, "p99": 2.6}},
    })
    _write(tmp_path, "drift_results.json", [
        {"lam": 2000.0, "system": "router frozen", "ratio_steady": 1.1, "ratio_incident_burst": 1.122, "final_indexes": "-"},
        {"lam": 2000.0, "system": "router frozen + advisor", "ratio_steady": 1.1, "ratio_incident_burst": 1.122, "final_indexes": []},
        {"lam": 2000.0, "system": "static recency", "ratio_steady": 1.0, "ratio_incident_burst": 1.4, "final_indexes": "-"},
        {"lam": 10000.0, "system": "static recency", "ratio_steady": 9.0, "ratio_incident_burst": 9.0, "final_indexes": "-"},
    ])
    _write(tmp_path, "rule_baseline.json", {"fixed": {
        "table": [{"policy": "point rule (point -> hot, rest -> cold)", "median_oh_ms": 0.003, "ratio_free": 1.229, "ratio_charged": 1.230},
                  {"policy": "router (dual LightGBM)", "ratio_free": 1.18, "ratio_charged": 1.31}],
        "bootstrap": [{"learned": "router (dual LightGBM)", "rule": "point rule (point -> hot, rest -> cold)", "overhead": "free", "verdict": "no significant difference"},
                      {"learned": "router (dual LightGBM)", "rule": "point rule (point -> hot, rest -> cold)", "overhead": "charged", "verdict": "rule better"},
                      {"learned": "router + point-lookup bypass", "rule": "point rule (point -> hot, rest -> cold)", "overhead": "charged", "verdict": "router better"}]}})
    (tmp_path / "broken.json").write_text("{not json")
    return tmp_path


def test_results_parse_mean_sd_and_keep_verdicts(out_dir):
    r = d.load_results(out_dir)
    by = {x["policy"]: x for x in r["steady"]["rows"]}
    assert by["router (dual LightGBM)"]["ratio"] == pytest.approx(1.167) and by["router (dual LightGBM)"]["sd"] == pytest.approx(0.010)
    assert by["oracle"]["ratio"] == 1.0 and by["oracle"]["kind"] == "oracle"
    assert by["planner-cost rule"]["vs_router"] == "no significant difference"
    assert r["headline"]["router"] == pytest.approx(1.167) and r["headline"]["static"] == pytest.approx(3.395)
    assert r["headline"]["best_baseline"]["policy"] == "planner-cost rule"


def test_point_rule_verdict_is_seen_from_the_router(out_dir):
    """'rule better' in rule_baseline.json must become 'router worse', never 'router better'; only the
    comparisons against the plain router are used, not the bypass ones."""
    r = d.load_results(out_dir)
    pr = "point rule (point -> hot, rest -> cold)"
    steady = {x["policy"]: x for x in r["steady"]["rows"]}
    charged = {x["policy"]: x for x in r["overhead_charged"]}
    assert steady[pr]["vs_router"] == "no significant difference"
    assert charged[pr]["vs_router"] == "router worse"
    assert "router (dual LightGBM)" in steady and sum(x["policy"] == "router (dual LightGBM)" for x in r["steady"]["rows"]) == 1


def test_drift_uses_one_lambda_and_skips_advisor_copies(out_dir):
    r = d.load_results(out_dir)
    assert {x["lam"] for x in r["drift"]["rows"]} == {2000.0}
    assert not any("advisor" in x["system"] for x in r["drift"]["rows"])
    assert r["headline"]["drift_rise"]["router"] == pytest.approx(0.02) and r["headline"]["drift_rise"]["static"] == pytest.approx(0.4)


def test_missing_files_leave_sections_out(tmp_path):
    r = d.load_results(tmp_path)
    assert r["headline"] == {} and "steady" not in r and r["sources"] == {}
    json.dumps(d._clean(r))


def test_nan_becomes_null():
    assert d._clean({"a": [float("nan"), float("inf"), 1.0]}) == {"a": [None, None, 1.0]}


# ---------------------------------------------------------------- DuckDB rewrite
def test_duck_sql_adds_the_partition_filter():
    lo, hi = datetime(2026, 8, 30, tzinfo=UTC), datetime(2026, 8, 31, tzinfo=UTC)
    s = d.duck_sql(TSBS_Q, lo, hi)
    assert re.search(r"dt BETWEEN CAST\('2026-08-30' AS DATE\) AND CAST\('2026-08-31' AS DATE\)", s)
    s2 = d.duck_sql("SELECT t.region, avg(c.usage_user) FROM cpu c JOIN tags t ON t.hostname = c.hostname "
                    "WHERE c.time >= TIMESTAMPTZ '2026-08-30 00:00:00+00' GROUP BY t.region", lo, hi)
    assert "c.dt BETWEEN" in s2


def test_duck_sql_without_where_is_unchanged_in_meaning():
    assert "dt" not in d.duck_sql("SELECT count(*) FROM cpu", None, None)


# ---------------------------------------------------------------- query demo
@pytest.fixture
def svc(synth_frame, tsbs_ctx):
    df = synth_frame(n=700, seed=3)
    tr, va, _ = frames(df)
    r = DualRouter.fit(tr, va, seed=42, variant="gbm")
    r.tune_delta(routable(va))
    return d.RouterService(allow_exec=False, router=r, ctx=tsbs_ctx, df=df)


def test_demo_decision_matches_the_evaluated_policy(svc):
    """Router + bypass in evaluation = to_hot | point lookup, on eligible queries; ineligible -> cold."""
    df = svc.df
    test = df[df.split == "test"]
    R = routable(test)
    router_hot = svc.router.to_hot(R)
    for (_, row), rh in zip(R.iterrows(), router_hot):
        out = svc.route(row.sql_pg)
        assert out["eligible"]
        expect = "hot" if (rh or is_point_lookup(row.sql_pg)) else "cold"
        assert out["tier"] == expect, row.qid
        assert out["router_tier"] == ("hot" if rh else "cold")
        assert out["measured"]["qid"] == row.qid
    for _, row in test[~test.eligible.astype(bool)].iterrows():
        out = svc.route(row.sql_pg)
        assert out["tier"] == "cold" and out["path"] == "rule" and not all(c["ok"] for c in out["checks"])


def test_demo_features_match_the_pool(svc):
    row = svc.df[svc.df.split == "test"].iloc[0]
    out = svc.route(row.sql_pg)
    got = {f["name"]: f["value"] for f in out["features"]}
    for k in ("time_range_span_hours", "log_est_rows_scanned", "has_aggregation", "entities_filtered"):
        assert got[k] == pytest.approx(float(row[k]))
    assert len(out["features"]) == 19


def test_index_what_if_sets_the_feature(svc):
    row = svc.df[svc.df.split == "test"].iloc[0]
    a, b = svc.route(row.sql_pg, has_index=False), svc.route(row.sql_pg, has_index=True)
    fa = {f["name"]: f["value"] for f in a["features"]}
    fb = {f["name"]: f["value"] for f in b["features"]}
    assert fa["has_supporting_index"] == 0 and fb["has_supporting_index"] == 1
    assert b["pred_hot_ms"] <= a["pred_hot_ms"] + 1e-9     # monotone: an index never predicts slower


def test_examples_are_test_split_and_route(svc):
    ex = svc.examples()
    assert ex
    split = dict(zip(svc.df.qid, svc.df.split))
    assert all(split[e["qid"]] == "test" for e in ex)
    for e in ex[:5]:
        svc.route(e["sql"])


def test_execute_is_refused_when_turned_off(svc):
    with pytest.raises(d.QueryRejected):
        svc.execute(TSBS_Q)


def test_drivers_are_sorted_and_signed(svc):
    row = svc.df[svc.df.split == "test"].iloc[0]
    drv = svc.route(row.sql_pg)["drivers"]
    mags = [abs(x["push"]) for x in drv]
    assert mags == sorted(mags, reverse=True)
    assert all((x["push"] < 0) == (x["towards"] == "hot") for x in drv)


# ---------------------------------------------------------------- HTTP
@pytest.fixture
def server(svc, out_dir):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), d.make_handler(lambda: d.load_results(out_dir), lambda ds: svc))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _req(url, body=None, ctype="application/json"):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_http_routes(server, svc):
    code, body = _req(server + "/")
    assert code == 200 and b"<title>Query Router Dashboard</title>" in body
    code, body = _req(server + "/api/results")
    assert code == 200 and json.loads(body)["headline"]["router"] == pytest.approx(1.167)
    code, body = _req(server + "/api/status")
    assert code == 200 and json.loads(body)["ready"] is True
    sql = svc.df[svc.df.split == "test"].iloc[0].sql_pg
    code, body = _req(server + "/api/route", {"sql": sql})
    assert code == 200 and json.loads(body)["tier"] in ("hot", "cold")


def test_http_rejections(server):
    assert _req(server + "/api/route", {"sql": "DROP TABLE cpu"})[0] == 400
    assert _req(server + "/api/execute", {"sql": TSBS_Q})[0] == 400          # --no-exec
    assert _req(server + "/api/route", b"sql=1", ctype="application/x-www-form-urlencoded")[0] == 415
    assert _req(server + "/api/route", b"{bad", ctype="application/json")[0] == 400
    assert _req(server + "/api/route", {"sql": "x" * (d.MAX_BODY + 10)})[0] == 413
    assert _req(server + "/nope")[0] == 404
    assert _req(server + "/../dashboard.py")[0] == 404


def test_http_reports_a_service_that_is_not_ready(out_dir):
    def not_ready(dataset):
        raise RuntimeError("still loading")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), d.make_handler(lambda: d.load_results(out_dir), not_ready))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        assert _req(base + "/api/status")[0] == 503
        assert _req(base + "/api/route", {"sql": TSBS_Q})[0] == 503
        assert _req(base + "/api/results")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_page_loads_nothing_from_the_network():
    html = (d.STATIC / "index.html").read_text()
    assert not re.search(r"""(src|href)\s*=\s*["']?(https?:)?//""", html, re.I)
    assert "@import" not in html and "fetch(\"http" not in html
