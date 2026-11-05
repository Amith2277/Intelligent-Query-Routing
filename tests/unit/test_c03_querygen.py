"""C03 Query generation & scheduler (rqr.querygen, rqr.querygen_other, rqr.scheduler).

Threats: the two dialect renderings of one query disagreeing (checked live in tests/db); the DuckDB
bucket expression not matching time_bucket; bucket widths that do not divide a day; windows outside
the data; result-size blow-up; non-determinism by seed; the slow time_bucket form creeping back into
DuckDB SQL; values spliced into SQL without quoting; skewed phase mixes.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import sqlglot
from sqlglot import exp

from rqr.querygen import BUCKETS, SHAPES, GenConfig, TsbsQueryGenerator, duck_bucket
from rqr.querygen_other import L_BUCKETS, LONDON_SHAPES, TPCH_SHAPES, LondonQueryGenerator, TpchQueryGenerator
from rqr.scheduler import DEFAULT_TIMELINE, shape_probabilities, stream

UTC = timezone.utc
T0, NOW = datetime(2026, 8, 2, tzinfo=UTC), datetime(2026, 8, 31, 23, 59, 50, tzinfo=UTC)


def tsbs(seed=42, **kw):
    return TsbsQueryGenerator(GenConfig(T0, NOW, **kw), seed=seed)


def test_same_seed_same_queries_different_seed_different():
    a = [tsbs(1).sample().sql_pg for _ in range(1)]
    g1, g2, g3 = tsbs(7), tsbs(7), tsbs(8)
    s1 = [g1.sample().sql_pg for _ in range(200)]
    s2 = [g2.sample().sql_pg for _ in range(200)]
    s3 = [g3.sample().sql_pg for _ in range(200)]
    assert s1 == s2 and s1 != s3 and a


@pytest.mark.parametrize("shape", list(SHAPES))
def test_every_shape_renders_valid_sql_in_both_dialects(shape):
    g = tsbs(3)
    for _ in range(25):
        s = g.sample(shape)
        assert s.shape_id == shape and s.qclass == SHAPES[shape]
        sqlglot.parse_one(s.sql_pg, read="postgres")
        sqlglot.parse_one(s.sql_duck, read="duckdb")
        assert "now()" not in s.sql_pg.lower() and "now()" not in s.sql_duck.lower(), "literal timestamps only"


def test_windows_stay_inside_the_data():
    g = tsbs(5)
    for _ in range(2000):
        s = g.sample()
        assert T0 <= s.lo < s.hi <= NOW, (s.lo, s.hi)
        assert s.lo.microsecond == 0 and s.hi.microsecond == 0, "both engines must see identical literals"


def test_duckdb_sql_never_uses_slow_time_bucket():
    """Regression: time_bucket(INTERVAL, TIMESTAMPTZ) in DuckDB was up to 147x slower (Nov 4 fix)."""
    g = tsbs(9)
    for _ in range(500):
        s = g.sample()
        assert "time_bucket(" not in s.sql_duck
        if s.bucket:
            assert "time_bucket(" in s.sql_pg and "to_timestamp((epoch_us(" in s.sql_duck


def test_result_size_is_bounded():
    """Bucketed queries pick a width so buckets x series stay under max_result_rows; the documented fallback
    is the widest bucket (1 day). Raw-row shapes are bounded by LIMIT."""
    g = tsbs(11)
    for _ in range(2000):
        s = g.sample()
        if s.bucket:
            w = dict(BUCKETS)[s.bucket]
            series = (len(s.hosts) or 100) if s.shape_id == "double_groupby" else 1
            rows = (s.hi - s.lo).total_seconds() / w * series
            assert rows <= g.cfg.max_result_rows or s.bucket == "1 day", (s.shape_id, s.bucket, rows)
            if s.bucket == "1 day":
                assert rows <= 31 * 100, "even the 1-day fallback must stay small (30 days x 100 hosts)"
        elif s.limit is not None:
            assert s.limit <= g.cfg.max_result_rows


@pytest.mark.parametrize("width", [w for _, w in BUCKETS] + [w for _, w in L_BUCKETS])
def test_duck_bucket_equals_time_bucket(width):
    """Same bucket for every timestamp as DuckDB's own time_bucket (default origin), incl. edges and DST dates."""
    import duckdb
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    rng = np.random.default_rng(width)
    base = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp())
    secs = list(rng.integers(0, 365 * 86400, 400)) + [0, 86399, 86400, width - 1, width, 7 * 86400]
    secs += [int((datetime(2026, 3, 29, 1, 0, tzinfo=UTC) - datetime(2026, 1, 1, tzinfo=UTC)).total_seconds())]
    con.execute("CREATE TABLE t (ts TIMESTAMPTZ)")
    con.executemany("INSERT INTO t VALUES (to_timestamp(?))", [(base + int(s),) for s in secs])
    diff = con.execute(f"SELECT count(*) FROM t WHERE {duck_bucket(width, 'ts')} "
                       f"<> time_bucket(INTERVAL '{width} seconds', ts)").fetchone()[0]
    assert diff == 0


@pytest.mark.parametrize("width", [7 * 86400, 7 * 60 * 61, 1000])
def test_duck_bucket_refuses_widths_that_do_not_divide_a_day(width):
    """Weekly or odd buckets would need time_bucket's origin logic; the fast form must refuse, not mis-bucket."""
    with pytest.raises(AssertionError):
        duck_bucket(width, "ts")


def test_london_and_tpch_generators():
    t0 = datetime(2013, 1, 1, tzinfo=UTC)
    now = datetime(2013, 12, 31, 23, 30, tzinfo=UTC)
    lg = LondonQueryGenerator(t0, now, [f"MAC{i:06d}" for i in range(50)], seed=1)
    for _ in range(300):
        r = lg.sample()
        assert r["shape_id"] in LONDON_SHAPES and "time_bucket(" not in r["sql_duck"]
        sqlglot.parse_one(r["sql_pg"], read="postgres")
        sqlglot.parse_one(r["sql_duck"], read="duckdb")
        assert t0 <= datetime.fromisoformat(r["lo"]) < datetime.fromisoformat(r["hi"]) <= now
    tg = TpchQueryGenerator(datetime(1992, 1, 1, tzinfo=UTC), datetime(1998, 8, 2, tzinfo=UTC), 1500, seed=1)
    for _ in range(300):
        r = tg.sample()
        assert r["shape_id"] in TPCH_SHAPES and r["sql_pg"] == r["sql_duck"]
        sqlglot.parse_one(r["sql_pg"], read="postgres")


@pytest.mark.threat
def test_entity_values_are_quoted_as_string_literals():
    """Entity ids come from the data. One containing a quote must still be a string literal in the IN
    list, never an identifier or broken SQL (London uses repr(), TSBS plain quoting)."""
    t0, now = datetime(2013, 1, 1, tzinfo=UTC), datetime(2013, 3, 1, tzinfo=UTC)
    lg = LondonQueryGenerator(t0, now, ["MAC'01", "MAC02"], seed=0)
    problems = []
    for _ in range(200):
        r = lg.sample()
        if "IN (" not in r["sql_pg"]:
            continue
        try:
            ast = sqlglot.parse_one(r["sql_pg"], read="postgres")
        except Exception as e:
            problems.append(f"unparseable: {e}")
            continue
        for i in ast.find_all(exp.In):
            for v in i.expressions:
                if not (isinstance(v, exp.Literal) and v.is_string):
                    problems.append(f"{v.sql()} is not a string literal")
    assert not problems, problems[:3]


def test_phase_probabilities():
    for ph in DEFAULT_TIMELINE:
        names, p = shape_probabilities(ph.class_mass)
        assert names == list(SHAPES) and p.sum() == pytest.approx(1.0) and (p > 0).all()
        for cls, mass in ph.class_mass.items():
            ps = [pi for n, pi in zip(names, p) if SHAPES[n] == cls]
            assert sum(ps) == pytest.approx(mass) and max(ps) == pytest.approx(min(ps)), "even split inside a class"


def test_stream_covers_the_timeline_in_order():
    events = list(stream(seed=3))
    assert len(events) == sum(ph.n_queries for ph in DEFAULT_TIMELINE)
    assert [e[0] for e in events] == list(range(len(events)))
    order = [e[1] for e in events]
    assert [k for i, k in enumerate(order) if i == 0 or order[i - 1] != k] == [ph.name for ph in DEFAULT_TIMELINE]
    assert events == list(stream(seed=3)) and events != list(stream(seed=4))


def test_generator_output_is_stable(golden):
    """Golden hash of the first queries per generator: any change to sampling or rendering (which would make
    existing pools and labels inconsistent with regenerated ones) shows up here."""
    def h(rows):
        return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]
    g = tsbs(42)
    t = [g.sample() for _ in range(100)]
    lg = LondonQueryGenerator(datetime(2013, 1, 1, tzinfo=UTC), datetime(2013, 12, 31, tzinfo=UTC),
                              [f"MAC{i:06d}" for i in range(50)], seed=42)
    tg = TpchQueryGenerator(datetime(1992, 1, 1, tzinfo=UTC), datetime(1998, 8, 2, tzinfo=UTC), 1500, seed=42)
    l_rows = [lg.sample() for _ in range(100)]
    t_rows = [tg.sample() for _ in range(100)]
    golden("querygen", {
        "tsbs_pg": h(s.sql_pg for s in t), "tsbs_duck": h(s.sql_duck for s in t),
        "london_pg": h(r["sql_pg"] for r in l_rows), "london_duck": h(r["sql_duck"] for r in l_rows),
        "tpch": h(r["sql_pg"] for r in t_rows)})
