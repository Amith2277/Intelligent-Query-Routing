"""C01 Data prep & tier parity: the parts that need no database (the live parity checks are in tests/db).

Threats: identifiers spliced into SQL without checking; a parity query that silently compares the
wrong thing (it must cover row count, entity count, time bounds and a value checksum per day).
"""
from __future__ import annotations

import pytest

from rqr.prep_common import PARITY_SQL, safe_ident


@pytest.mark.parametrize("ok", ["cpu", "meter_info", "_x1", "Lineitem"])
def test_safe_ident_accepts_plain_identifiers(ok):
    assert safe_ident(ok) == ok


@pytest.mark.parametrize("bad", ["cpu; DROP TABLE cpu", "a b", "1abc", "x'--", "cpu.time", "", "ταμπλό"])
def test_safe_ident_rejects_anything_else(bad):
    with pytest.raises(AssertionError):
        safe_ident(bad)


def test_parity_query_checks_every_dimension():
    q = PARITY_SQL.format(table="cpu", tcol="time", entity="hostname", metric="usage_user", since="X").lower()
    for part in ("count(*)", "count(distinct hostname)", "min(time)", "max(time)", "sum(cast(floor(usage_user",
                 "group by 1", "where time >= x"):
        assert part in " ".join(q.split()), part


def test_parity_checksum_is_exact_integer_arithmetic():
    """The checksum floors value*1e6 to BIGINT per row, so float summation order cannot cause a false failure."""
    import duckdb
    con = duckdb.connect()
    con.execute("CREATE TABLE cpu AS SELECT TIMESTAMPTZ '2026-08-01 00:00:00+00' + i * INTERVAL 1 MINUTE AS time, "
                "'h' || (i % 7) AS hostname, (i * 0.001) % 100 AS usage_user FROM range(5000) t(i)")
    q = PARITY_SQL.format(table="cpu", tcol="time", entity="hostname", metric="usage_user",
                          since="TIMESTAMPTZ '2026-08-01 00:00:00+00'")
    a = con.execute(q).fetchall()
    con.execute("CREATE TABLE cpu2 AS SELECT * FROM cpu ORDER BY random()")
    b = con.execute(q.replace("FROM cpu", "FROM cpu2")).fetchall()
    assert a == b
