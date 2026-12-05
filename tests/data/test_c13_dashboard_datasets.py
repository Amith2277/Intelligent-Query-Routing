"""C13 Dashboard query demo on the REAL pools and labels of all three datasets (read-only).

Threats: a London or TPC-H query being answered with another dataset's context or router; the demo's
features differing from the stored pool features (a wrong window would flip eligibility); an example
that cannot be routed in front of an audience; the DuckDB rewrite losing the partition filter.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from rqr import dashboard as d


@pytest.fixture(scope="module", params=list(d.DEMO))
def svc(request, tmp_path_factory):
    old = d.CACHE_DIR
    d.CACHE_DIR = tmp_path_factory.mktemp("router_cache")      # this tier must not write into out/
    try:
        yield d.RouterService(allow_exec=False, log=lambda *_: None, dataset=request.param)
    finally:
        d.CACHE_DIR = old


def test_every_example_routes_and_matches_its_pool_row(svc):
    ex = svc.examples()
    assert len(ex) >= 5
    pool = svc.df[svc.df.pool == "main"].set_index("qid")
    for e in ex:
        out = svc.route(e["sql"])
        row = pool.loc[e["qid"]]
        assert row["split"] == "test" and out["measured"]["qid"] == e["qid"]
        assert out["eligible"] == bool(row["eligible"]), e["qid"]
        got = {f["name"]: f["value"] for f in out["features"]}
        assert got["log_est_rows_scanned"] == pytest.approx(float(row["log_est_rows_scanned"])), e["qid"]


def test_status_names_the_dataset_and_scores_it(svc):
    info = svc.info()
    assert info["dataset"] == svc.dataset and svc.ctx.name == svc.dataset
    assert info["test_score"]["router"] >= 1.0 and info["test_score"]["static"] >= 1.0


def test_queries_of_other_datasets_are_refused(svc):
    other = {"tsbs": "SELECT count(*) FROM meter", "london": "SELECT count(*) FROM orders",
             "tpch": "SELECT count(*) FROM cpu"}[svc.dataset]
    with pytest.raises(d.QueryRejected):
        svc.route(other)


@pytest.mark.parametrize("sql", [
    "SELECT 1", "SELECT * FROM pg_catalog.pg_authid", "SELECT * FROM information_schema.tables",
    "SELECT * FROM meter WHERE meter_id IN (SELECT usename FROM pg_user)",
])
def test_tables_outside_the_dataset_are_refused(sql):
    with pytest.raises(d.QueryRejected):
        d.check_tables(sql, "london")


def test_london_rewrite_keeps_the_partition_filter():
    lo, hi = datetime(2014, 2, 20, tzinfo=timezone.utc), datetime(2014, 2, 21, tzinfo=timezone.utc)
    s = d.duck_sql("SELECT count(*) FROM public.meter m WHERE m.ts >= TIMESTAMPTZ '2014-02-20 00:00:00+00'", lo, hi)
    assert "m.dt BETWEEN" in s
    assert "dt BETWEEN" not in d.duck_sql("SELECT count(*) FROM orders WHERE o_orderdate >= DATE '1998-06-03'", lo, hi)
