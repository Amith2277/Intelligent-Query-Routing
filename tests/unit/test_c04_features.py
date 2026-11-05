"""C04 Feature extraction (rqr.features).

The first 15 tests are the original tests/test_features.py, unchanged. The rest probe:
feature set and order fixed at the 19 the models were trained on; NaN/inf; value ranges;
whitespace/case/alias invariance; monotonicity in window width and host count; timezone offsets;
the documented dialect difference (features come from sql_pg only); CTEs, subqueries and other syntax
the generator never produces; and a golden file that catches silent drift after a sqlglot upgrade.
"""
import math
from datetime import datetime, timedelta, timezone

import pytest

from rqr.features import FEATURE_NAMES, DatasetContext, canonicalize, extract_features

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


# ----------------------------------------------------------------------------
# added with the component test suite
# ----------------------------------------------------------------------------
from rqr.querygen import SHAPES, GenConfig, TsbsQueryGenerator  # noqa: E402

GEN = lambda seed=0: TsbsQueryGenerator(GenConfig(CTX.data_start, CTX.simulated_now), seed=seed)
MODEL = lambda r: {k: r[k] for k in FEATURE_NAMES}


def test_feature_set_is_exactly_the_19_trained_features_in_order():
    r = f("SELECT max(usage_user) FROM cpu WHERE time >= '2026-08-30'")
    assert len(FEATURE_NAMES) == 19 and len(set(FEATURE_NAMES)) == 19
    assert [k for k in r if not k.startswith("_")] == FEATURE_NAMES


def test_no_nan_or_inf_and_values_in_range():
    g = GEN(1)
    for _ in range(600):
        s = g.sample()
        r = f(s.sql_pg)
        for k in FEATURE_NAMES:
            v = float(r[k])
            assert math.isfinite(v), (k, s.sql_pg)
        assert 0.0 <= r["estimated_selectivity"] <= 1.0
        assert 0.0 <= r["time_range_span_hours"] <= CTX.span_hours + 1e-9
        assert r["window_end_age_hours"] >= 0 and r["entities_filtered"] >= 0
        assert r["extraction_fallback_used"] == 0, "generated queries must never need the fallback"


def _outside_quotes(q, fn):
    """Apply fn only to the SQL outside single-quoted literals."""
    parts = q.split("'")
    return "'".join(fn(p) if i % 2 == 0 else p for i, p in enumerate(parts))


@pytest.mark.parametrize("variant", [
    lambda q: _outside_quotes(q, lambda s: s.replace(" ", "\n  ")),
    lambda q: _outside_quotes(q, lambda s: s.replace("SELECT", "select").replace("FROM", "from")
                              .replace("WHERE", "where").replace(" AND ", " and ")),
    lambda q: "  " + q + "  ",
])
def test_formatting_does_not_change_features(variant):
    g = GEN(2)
    for _ in range(60):
        q = g.sample().sql_pg
        assert MODEL(f(variant(q))) == MODEL(f(q)), q


def test_table_alias_does_not_change_features():
    a = f("SELECT max(usage_user) FROM cpu WHERE time >= '2026-08-30' AND hostname IN ('h1','h2')")
    b = f("SELECT max(c.usage_user) FROM cpu c WHERE c.time >= '2026-08-30' AND c.hostname IN ('h1','h2')")
    assert MODEL(a) == MODEL(b)


def test_wider_window_never_lowers_span_or_rows():
    hi = "'2026-08-31 12:00:00+00'"
    prev = None
    for days in (0.1, 0.5, 1, 3, 7, 20, 40):
        lo = (datetime(2026, 8, 31, 12, tzinfo=UTC) - timedelta(days=days)).strftime("'%Y-%m-%d %H:%M:%S+00'")
        r = f(f"SELECT avg(usage_user) FROM cpu WHERE time >= {lo} AND time < {hi}")
        if prev:
            assert r["time_range_span_hours"] >= prev["time_range_span_hours"]
            assert r["log_est_rows_scanned"] >= prev["log_est_rows_scanned"]
        prev = r


def test_more_hosts_never_lowers_selectivity():
    prev = None
    for k in (1, 2, 5, 20, 99):
        hosts = ", ".join(f"'host_{i}'" for i in range(k))
        r = f(f"SELECT * FROM cpu WHERE time >= '2026-08-30' AND hostname IN ({hosts})")
        assert r["entities_filtered"] == k
        if prev:
            assert r["estimated_selectivity"] >= prev["estimated_selectivity"]
        prev = r


def test_timezone_offsets_are_respected():
    a = f("SELECT * FROM cpu WHERE time >= TIMESTAMPTZ '2026-08-30 05:30:00+05:30' AND time < '2026-08-31'")
    b = f("SELECT * FROM cpu WHERE time >= TIMESTAMPTZ '2026-08-30 00:00:00+00' AND time < '2026-08-31'")
    assert a["time_range_span_hours"] == pytest.approx(b["time_range_span_hours"]) == pytest.approx(24)


def test_window_is_clamped_to_the_data():
    r = f("SELECT * FROM cpu WHERE time >= '2020-01-01' AND time < '2030-01-01'")
    assert r["time_range_span_hours"] == pytest.approx(CTX.span_hours)
    assert r["_lower_bound"] == CTX.data_start and r["window_end_age_hours"] == 0


def test_features_come_from_postgres_sql_only():
    """Documented dialect difference: DuckDB SQL buckets with integer arithmetic, so it does not show
    has_time_bucket. build_pools must featurize sql_pg; every other feature agrees across dialects."""
    from rqr.build_pools import featurize
    g = GEN(4)
    rows = [g.sample().to_row() for _ in range(150)]
    F = featurize(rows, CTX)
    for row, (_, fr) in zip(rows, F.iterrows()):
        assert {k: fr[k] for k in FEATURE_NAMES} == MODEL(f(row["sql_pg"]))
        pg, dk = f(row["sql_pg"]), f(row["sql_duck"], dialect="duckdb")
        diff = {k for k in FEATURE_NAMES if pg[k] != pytest.approx(dk[k])}
        assert diff <= {"has_time_bucket"}, (row["shape_id"], diff)


@pytest.mark.threat
@pytest.mark.parametrize("sql", [
    "WITH w AS (SELECT * FROM cpu WHERE time >= '2026-08-30') SELECT max(usage_user) FROM w",
    "SELECT * FROM (SELECT * FROM cpu WHERE time >= '2026-08-30') s LIMIT 10",
    "SELECT max(usage_user) FROM cpu WHERE time >= '2026-08-30' UNION ALL SELECT max(usage_user) FROM cpu WHERE time >= '2026-08-29'",
])
def test_unfamiliar_syntax_is_not_silently_misread(sql):
    """Syntax the generator never produces must either be understood (24 h / 48 h window) or flagged with the
    fallback, never read as a different window with fallback = 0. (Today such a query is read as an
    unfiltered full scan; the eligibility rule then sends it to cold, which is correct but may be slow.)"""
    r = f(sql)
    ok_window = r["time_range_span_hours"] == pytest.approx(24) or r["time_range_span_hours"] == pytest.approx(48)
    assert r["extraction_fallback_used"] == 1 or (r["has_time_filter"] == 1 and ok_window), \
        {k: r[k] for k in ("has_time_filter", "time_range_span_hours", "extraction_fallback_used")}


def test_feature_vectors_are_stable(golden):
    """Golden feature vectors for a fixed set of generated queries: a sqlglot upgrade that changes parsing
    shows up here before it silently shifts the training data."""
    g = GEN(42)
    out = {}
    for shape in SHAPES:
        for i in range(4):
            s = g.sample(shape)
            out[f"{shape}_{i}"] = {k: round(float(v), 9) for k, v in MODEL(f(s.sql_pg)).items()}
    golden("features", out)
