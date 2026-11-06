"""C11 Cost tools & alternate baselines (rqr.measure_write_amp, rqr.compression_baseline, rqr.bucket_test,
rqr.fix_bucket_sql, rqr.cold_delay, rqr.cold_calibrate), the parts that need no database (table cleanup is checked live in tests/db).

Threats: the compressed-copy rewrite touching more than the table name; the bucket rewrite failing on
either SQL form; the pool migration not being idempotent or touching sql_pg; the bootstrap interval
helper being wrong; the simulated object-storage read set ignoring partition, row-group or column pruning.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from rqr import common


class Echo:
    timeout_s = 1.0

    def run(self, sql):
        return sql


def test_rewritten_tier_replaces_only_the_cpu_table():
    from rqr.compression_baseline import Rewritten
    t = Rewritten(Echo(), "cpu_comp_all")
    assert t.run("SELECT t.region FROM cpu c JOIN tags t ON t.hostname = c.hostname") == \
        "SELECT t.region FROM cpu_comp_all c JOIN tags t ON t.hostname = c.hostname"
    assert t.run("SELECT cpu_usage, usage_user FROM cpu WHERE time > 1") == \
        "SELECT cpu_usage, usage_user FROM cpu_comp_all WHERE time > 1"


@pytest.mark.threat
def test_rewritten_tier_ignores_cpu_inside_string_literals():
    """A literal 'cpu' before the FROM clause would be rewritten instead of the table, silently querying
    the uncompressed table under the compressed label."""
    from rqr.compression_baseline import Rewritten
    out = Rewritten(Echo(), "cpu_comp_all").run("SELECT 'cpu' AS src, avg(usage_user) FROM cpu")
    assert out == "SELECT 'cpu' AS src, avg(usage_user) FROM cpu_comp_all"


@pytest.mark.parametrize("sql_duck", [
    "SELECT time_bucket(INTERVAL '5 minutes', time) AS bucket, max(usage_user) FROM cpu GROUP BY bucket",
    "SELECT to_timestamp((epoch_us(time) // 300000000) * 300) AS bucket, max(usage_user) FROM cpu GROUP BY bucket",
])
def test_bucket_rewrite_handles_old_and_new_forms(sql_duck):
    from rqr.bucket_test import VARIANTS, rewrite
    for v in VARIANTS:
        out = rewrite(sql_duck, v)
        assert out.count("AS bucket") == 1 and ("time_bucket" in out) == (v != "epoch_int")


def test_bucket_rewrite_refuses_zero_or_two_bucket_expressions():
    from rqr.bucket_test import rewrite
    with pytest.raises(AssertionError):
        rewrite("SELECT * FROM cpu", "naive_ts")


def test_pool_migration_is_idempotent_and_leaves_sql_pg_alone():
    from rqr import fix_bucket_sql
    p = common.POOLS / "tsbs_main.jsonl"
    rows = [dict(qid="q1", sql_pg="SELECT time_bucket('5 minutes', time) ...",
                 sql_duck="SELECT time_bucket(INTERVAL '5 minutes', time) AS b FROM cpu"),
            dict(qid="q2", sql_pg="SELECT 1", sql_duck="SELECT 1")]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    fix_bucket_sql.main()
    after1 = [json.loads(l) for l in p.read_text().splitlines()]
    assert "to_timestamp((epoch_us(time) // 300000000) * 300)" in after1[0]["sql_duck"]
    assert [r["sql_pg"] for r in after1] == [r["sql_pg"] for r in rows] and after1[1] == rows[1]
    fix_bucket_sql.main()
    assert [json.loads(l) for l in p.read_text().splitlines()] == after1
    assert json.loads((common.OUT / "bucketfix_qids.json").read_text()) == {"tsbs": ["q1"]}
    p.unlink()


def test_write_amp_bootstrap_interval():
    from rqr.measure_write_amp import boot_ci
    assert boot_ci([5.0] * 8) == [5.0, 5.0]
    lo, hi = boot_ci(list(np.linspace(0, 10, 8)))
    assert 0 <= lo <= 5 <= hi <= 10


# ----------------------------------------------------------------------------
# cold_delay (simulated object storage)
# ----------------------------------------------------------------------------
def _rg():
    import pandas as pd
    from datetime import datetime, timedelta, timezone
    t0 = datetime(2026, 8, 1, tzinfo=timezone.utc)
    rows = []
    for day in range(2):
        for g in range(4):                       # 4 time-sorted row groups of 6 h per daily file
            lo = t0 + timedelta(days=day, hours=6 * g)
            rows.append(dict(file_name=f"cpu/dt=2026-08-0{day + 1}/data_0.parquet", row_group_id=g,
                             dt=f"2026-08-0{day + 1}", t_min=lo, t_max=lo + timedelta(hours=6) - timedelta(seconds=1),
                             time=100.0, hostname=200.0, usage_user=1000.0, usage_idle=1000.0))
    return pd.DataFrame(rows), ["hostname", "time", "usage_idle", "usage_user"]


def test_cold_read_set_prunes_partitions_row_groups_and_columns():
    import pandas as pd
    from rqr.cold_delay import read_set
    rg, cols = _rg()
    q = pd.Series(dict(lo="2026-08-01T07:00:00+00:00", hi="2026-08-01T13:00:00+00:00",
                       sql_duck="SELECT max(usage_user) FROM cpu WHERE time >= TIMESTAMPTZ '2026-08-01 07:00:00+00'"))
    r = read_set(q, rg, cols)
    assert (r["files"], r["row_groups"], r["columns"], r["chunks"]) == (1, 2, 2, 4)   # 06-12 h and 12-18 h; usage_user + time
    assert r["bytes"] == 2 * (1000 + 100)
    star = q.copy()
    star["sql_duck"] = "SELECT * FROM cpu WHERE time >= TIMESTAMPTZ '2026-08-01 07:00:00+00'"
    assert read_set(star, rg, cols)["columns"] == 4
    span = q.copy()
    span["hi"] = "2026-08-02T01:00:00+00:00"
    assert read_set(span, rg, cols)["files"] == 2


def test_cold_delay_formula():
    import math
    import pandas as pd
    from rqr.cold_delay import P, delay_ms
    rs = pd.DataFrame(dict(files=[1, 5], row_groups=[2, 9], chunks=[4, 36], bytes=[1e6, 0.0]))
    assert delay_ms(rs, 0.0, math.inf).tolist() == [0.0, 0.0]
    d = delay_ms(rs, 10.0, 100.0)
    assert d[0] == pytest.approx(10 * (1 + 1 + 1) + 10.0)                # 1 MB at 100 MB/s = 10 ms
    assert d[1] == pytest.approx(10 * (1 + math.ceil(5 / P) + math.ceil(36 / P)))
    assert delay_ms(rs, 10.0, 100.0, coalesced=True)[1] == pytest.approx(10 * (1 + math.ceil(5 / P) + math.ceil(9 / P)))


# ----------------------------------------------------------------------------
# cold_calibrate (delayed HTTP file server used to check the cold_delay model)
# ----------------------------------------------------------------------------
def test_parse_range_handles_all_three_forms():
    from rqr.cold_calibrate import parse_range
    assert parse_range(None, 100) is None
    assert parse_range("bytes=10-19", 100) == (10, 19)
    assert parse_range("bytes=90-", 100) == (90, 99)
    assert parse_range("bytes=-8", 100) == (92, 99)                # Parquet footer read
    assert parse_range("bytes=95-500", 100) == (95, 99)            # clipped to the file


def test_delay_server_serves_ranges_and_charges_the_round_trip(tmp_path):
    """Threat: the calibration server returning wrong bytes, not delaying, or miscounting requests."""
    import time
    import urllib.request
    from rqr.cold_calibrate import DelayServer
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "f.bin").write_bytes(bytes(range(256)) * 4)
    (tmp_path / "secret.txt").write_text("x")
    srv = DelayServer(tmp_path / "d")
    try:
        url = f"http://127.0.0.1:{srv.port}/f.bin"
        req = urllib.request.Request(url, headers={"Range": "bytes=10-19"})
        with urllib.request.urlopen(req) as r:
            assert r.status == 206 and r.read() == bytes(range(10, 20))
            assert r.headers["Content-Range"] == "bytes 10-19/1024"
        assert srv.reset()["requests"] == 1
        srv.set(50.0, float("inf"))
        t0 = time.perf_counter()
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            assert r.headers["Content-Length"] == "1024"
        assert time.perf_counter() - t0 >= 0.05
        s = srv.reset()
        assert (s["requests"], s["gets"], s["bytes"]) == (1, 0, 0)
        with pytest.raises(urllib.error.HTTPError):               # nothing outside the served root
            urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/../secret.txt")
    finally:
        srv.close()
