from datetime import datetime, timezone

import pytest

from rqr.features import DatasetContext, canonicalize, extract_features

UTC = timezone.utc
CTX = DatasetContext(
    name="tsbs",
    time_cols=frozenset({"time"}),
    entity_cols=frozenset({"hostname"}),
    data_start=datetime(2026, 8, 2, tzinfo=UTC),
    simulated_now=datetime(2026, 9, 1, tzinfo=UTC),
    total_entities=100,
    table_rows={"cpu": 25_920_000},
)


def f(sql, dialect="postgres"):
    return extract_features(sql, CTX, dialect)


def test_literal_range():
    r = f("SELECT max(usage_user) FROM cpu WHERE time >= '2026-08-30' AND time < '2026-08-31'")
    assert r["time_range_span_hours"] == pytest.approx(24)
    assert r["window_end_age_hours"] == pytest.approx(24)
    assert r["extraction_fallback_used"] == 0


def test_typed_literals_cast_and_timestamptz():
    for rhs in ["TIMESTAMPTZ '2026-08-31 00:00:00+00'", "CAST('2026-08-31' AS TIMESTAMP)",
                "'2026-08-31'::timestamptz"]:
        r = f(f"SELECT * FROM cpu WHERE time >= {rhs} LIMIT 10")
        assert r["time_range_span_hours"] == pytest.approx(24), rhs
        assert r["extraction_fallback_used"] == 0


def test_now_minus_interval_uses_simulated_clock():
    for iv, hours in [("'3 day'", 72), ("'2 weeks'", 336), ("'90 minutes'", 1.5)]:
        r = f(f"SELECT * FROM cpu WHERE time >= NOW() - INTERVAL {iv}")
        assert r["time_range_span_hours"] == pytest.approx(hours), iv


def test_duckdb_interval_syntax():
    r = f("SELECT * FROM cpu WHERE time >= now() - INTERVAL 6 HOUR", dialect="duckdb")
    assert r["time_range_span_hours"] == pytest.approx(6)


def test_between_and_reversed():
    r = f("SELECT * FROM cpu WHERE time BETWEEN '2026-08-30' AND '2026-08-31'")
    assert r["time_range_span_hours"] == pytest.approx(24)
    r = f("SELECT * FROM cpu WHERE '2026-08-31' <= time")
    assert r["time_range_span_hours"] == pytest.approx(24)


def test_time_bucket_is_not_mistaken_for_time_column():
    r = f("SELECT time_bucket('5 minutes', time) b, avg(usage_user) FROM cpu "
          "WHERE time >= '2026-08-31' GROUP BY b")
    assert r["has_time_bucket"] == 1 and r["has_group_by"] == 1
    assert r["time_range_span_hours"] == pytest.approx(24)


def test_no_where_is_full_scan_not_fallback():
    r = f("SELECT count(*) FROM cpu")
    assert r["has_time_filter"] == 0 and r["extraction_fallback_used"] == 0
    assert r["estimated_selectivity"] == pytest.approx(1.0)


def test_unsupported_syntax_flags_fallback():
    r = f("SELECT * FROM cpu WHERE time >= (SELECT max(time) FROM cpu) - INTERVAL '1 day'")
    assert r["extraction_fallback_used"] == 1


def test_or_predicates_flag_fallback():
    r = f("SELECT * FROM cpu WHERE time >= '2026-08-31' OR time < '2026-08-03'")
    assert r["extraction_fallback_used"] == 1


def test_entities_and_selectivity():
    r = f("SELECT * FROM cpu WHERE hostname IN ('host_1','host_2','host_3','host_4') "
          "AND time >= '2026-08-31'")
    assert r["entities_filtered"] == 4
    assert r["estimated_selectivity"] == pytest.approx((24 / 720) * 0.04)


def test_limit_sentinel():
    assert f("SELECT * FROM cpu WHERE time >= '2026-08-31'")["limit_clause_value"] == -1.0
    assert f("SELECT * FROM cpu WHERE time >= '2026-08-31' LIMIT 0")["limit_clause_value"] == 0.0


def test_canonical_hash_ignores_literals_and_in_list_length():
    a = canonicalize("SELECT * FROM cpu WHERE hostname IN ('h1') AND time >= '2026-08-30' LIMIT 5")
    b = canonicalize("SELECT * FROM cpu WHERE hostname IN ('h7','h8','h9') AND time >= '2026-08-02' LIMIT 50")
    assert a.template_hash == b.template_hash
    assert ("hostname", "in") in a.predicates and ("time", "range") in a.predicates


def test_canonical_hash_differs_for_different_structure():
    a = canonicalize("SELECT avg(usage_user) FROM cpu WHERE time >= '2026-08-30'")
    b = canonicalize("SELECT max(usage_user) FROM cpu WHERE time >= '2026-08-30'")
    assert a.template_hash != b.template_hash


def test_canonicalize_does_not_disturb_features():
    sql = "SELECT * FROM cpu WHERE time >= '2026-08-30' AND time < '2026-08-31'"
    canonicalize(sql)
    assert f(sql)["time_range_span_hours"] == pytest.approx(24)
