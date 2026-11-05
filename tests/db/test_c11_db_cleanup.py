"""C11 Cost tools, live.

Threats: the write-amplification run leaving its scratch table behind (normally, or when a run fails
half-way); the compressed copies returning different answers from the plain table, which would make the
compression baseline compare different queries.
"""
from __future__ import annotations

import json
import sys

import pytest

from rqr import common
from rqr.common import PG_DSN, TIMEOUT_S
from rqr.harness import PostgresTier, fingerprint, fingerprints_match
from rqr.querygen import SHAPES, GenConfig, TsbsQueryGenerator


def _tables(pg, pattern):
    with pg.cursor() as c:
        c.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename LIKE %s", (pattern,))
        return sorted(r[0] for r in c.fetchall())


def test_write_amp_run_cleans_up_and_reports_every_candidate(pg, monkeypatch):
    from rqr import measure_write_amp
    monkeypatch.setattr(sys, "argv", ["measure_write_amp", "--reps", "2", "--warmup", "0"])
    measure_write_amp.main()
    assert _tables(pg, "scratch%") == []
    w = json.loads((common.OUT / "write_amp.json").read_text())
    assert set(w["slowdown_pct"]) == {"C1", "C2", "C3"} and w["method"]["reps"] == 2


@pytest.mark.threat
def test_write_amp_run_cleans_up_after_a_failure(pg, monkeypatch):
    """If a run dies half-way (bad DDL, a killed session), the scratch hypertable should not be left behind."""
    from rqr import measure_write_amp
    monkeypatch.setattr(sys, "argv", ["measure_write_amp", "--reps", "1", "--warmup", "0"])
    monkeypatch.setattr(measure_write_amp, "ddl", lambda cand, ctx: ["CREATE INDEX broken ON no_such_table (x)"])
    with pytest.raises(Exception):
        measure_write_amp.main()
    left = _tables(pg, "scratch%")
    with pg.cursor() as c:
        c.execute("DROP TABLE IF EXISTS scratch_cpu CASCADE")
    assert left == [], f"left behind after a failed run: {left}"


def test_compressed_copies_return_the_same_answers(ctx, pg, n_hosts):
    from rqr import compression_baseline as cb
    cb.setup()
    info = json.loads(cb.SETUP.read_text())
    assert info["comp_all"]["compressed_chunks"] == info["comp_all"]["chunks"]
    assert 0 < info["comp_24h"]["compressed_chunks"] < info["comp_24h"]["chunks"]
    hot = PostgresTier(PG_DSN, TIMEOUT_S)
    g = TsbsQueryGenerator(GenConfig(ctx.data_start, ctx.simulated_now, n_hosts=n_hosts), seed=5)
    bad = []
    for shape in SHAPES:
        for _ in range(3):
            s = g.sample(shape)
            ref = fingerprint(hot.run(s.sql_pg))
            for tbl in cb.COPIES.values():
                if not fingerprints_match(ref, fingerprint(cb.Rewritten(hot, tbl).run(s.sql_pg))):
                    bad.append((shape, tbl))
    assert not bad, bad
    with pg.cursor() as c:
        for tbl in cb.COPIES.values():
            c.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
