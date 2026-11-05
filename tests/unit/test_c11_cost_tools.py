"""C11 Cost tools & alternate baselines (rqr.measure_write_amp, rqr.compression_baseline, rqr.bucket_test,
rqr.fix_bucket_sql), the parts that need no database (table cleanup is checked live in tests/db).

Threats: the compressed-copy rewrite touching more than the table name; the bucket rewrite failing on
either SQL form; the pool migration not being idempotent or touching sql_pg; the bootstrap interval
helper being wrong.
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
