"""Shared pytest setup for every tier: environment isolation, safety guards, markers and fixtures.

Runs before any `rqr` module is imported, because `rqr.common` reads RQR_ROOT / RQR_PG_DSN at import
and creates folders under RQR_ROOT. Choose the tier with RQR_TEST_TIER (scripts/run_tests.sh does):

    unit  (default)  no database, temp RQR_ROOT, DB DSN deliberately unreachable
    data             read-only checks of the real artifacts under ~/rqr/out, DB DSN unreachable
    db               throwaway database rqr_test + temp RQR_ROOT
    e2e              the smoke database rqr_smoke + ~/rqr/smoke (after scripts/smoke_test.sh built it)

Hard guards: no tier except `data` may use the production folder ~/rqr as RQR_ROOT, and no tier may
use the production database `rqr`. A violation aborts the session before any test runs.
"""
from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

TIERS = ("unit", "data", "db", "e2e")
TIER = os.environ.get("RQR_TEST_TIER", "unit")
PROD_ROOT = (Path.home() / "rqr").resolve()
PROD_DB = "rqr"
UNREACHABLE_DSN = "host=127.0.0.1 port=1 dbname=rqr_no_db_in_this_tier connect_timeout=1"

if TIER not in TIERS:
    raise pytest.UsageError(f"RQR_TEST_TIER={TIER!r}; expected one of {TIERS}")

# only the selected tier's folder is collected
collect_ignore = [t for t in TIERS if t != TIER]


def _dbname(dsn: str) -> str:
    m = re.search(r"dbname\s*=\s*(\S+)", dsn)
    return m.group(1) if m else ""


if TIER in ("unit", "data"):
    os.environ["RQR_PG_DSN"] = UNREACHABLE_DSN          # these tiers must never reach a database
if TIER == "data":
    os.environ.setdefault("RQR_ROOT", str(PROD_ROOT))
elif TIER == "db":
    os.environ.setdefault("RQR_PG_DSN", "host=localhost port=5432 dbname=rqr_test user=postgres password=password")
elif TIER == "e2e":
    os.environ.setdefault("RQR_PG_DSN", "host=localhost port=5432 dbname=rqr_smoke user=postgres password=password")
    os.environ.setdefault("RQR_ROOT", str(PROD_ROOT / "smoke"))
if "RQR_ROOT" not in os.environ:
    os.environ["RQR_ROOT"] = tempfile.mkdtemp(prefix=f"rqr_test_{TIER}_")

if TIER != "data" and Path(os.environ["RQR_ROOT"]).resolve() == PROD_ROOT:
    raise pytest.UsageError(f"refusing to run the {TIER} tier with RQR_ROOT={PROD_ROOT}: tests would write into "
                            f"the production out/ folder")
if TIER != "data" and _dbname(os.environ.get("RQR_PG_DSN", "")) == PROD_DB:
    raise pytest.UsageError(f"refusing to run the {TIER} tier against the production database '{PROD_DB}'")


def pytest_configure(config):
    if TIER == "unit":
        # pandas / numpy deprecations raised inside rqr code fail the unit tier early
        config.addinivalue_line("filterwarnings", "error::FutureWarning:rqr")
        config.addinivalue_line("filterwarnings", "error::DeprecationWarning:rqr")


def pytest_collection_modifyitems(config, items):
    for it in items:
        it.add_marker(getattr(pytest.mark, TIER))


def pytest_report_header(config):
    return [f"rqr test tier: {TIER}   RQR_ROOT={os.environ['RQR_ROOT']}   dbname={_dbname(os.environ['RQR_PG_DSN'])}"]


def pytest_terminal_summary(terminalreporter):
    """Separate regressions from threat probes: a failing `threat` test is a hidden risk found, not a broken test."""
    failed = terminalreporter.stats.get("failed", [])
    probes = [r for r in failed if "threat" in r.keywords]
    if failed:
        terminalreporter.write_sep("=", f"{len(failed) - len(probes)} regression failure(s), "
                                        f"{len(probes)} threat probe(s) found an issue")
        for r in probes:
            terminalreporter.write_line(f"THREAT  {r.nodeid}")


# ----------------------------------------------------------------------------
# fixtures shared across tiers
# ----------------------------------------------------------------------------
UTC = timezone.utc


@pytest.fixture
def tsbs_ctx():
    """A TSBS-like dataset context that matches the real one in shape (30 days, 100 hosts, 7.5-day hot window)."""
    from rqr.features import DatasetContext
    return DatasetContext(
        name="tsbs", time_cols=frozenset({"time"}), entity_cols=frozenset({"hostname"}),
        data_start=datetime(2026, 8, 2, tzinfo=UTC), simulated_now=datetime(2026, 8, 31, 23, 59, 50, tzinfo=UTC),
        total_entities=100, table_rows={"cpu": 25_920_000, "tags": 100},
        hot_min_time=datetime(2026, 8, 24, 12, tzinfo=UTC))


@pytest.fixture
def synth_frame(tsbs_ctx):
    """Factory: an analysis frame (features + labels + split) built from generated TSBS queries with a KNOWN
    hot/cold crossover on rows scanned, so learned policies have something real to find."""
    import numpy as np
    import pandas as pd
    from rqr.build_pools import featurize
    from rqr.querygen import GenConfig, TsbsQueryGenerator
    from rqr.splits import stratified_split

    def make(n=600, seed=0, with_plan_cost=True):
        g = TsbsQueryGenerator(GenConfig(tsbs_ctx.data_start, tsbs_ctx.simulated_now, qid_prefix="t"), seed=seed)
        df = featurize([g.sample().to_row() for _ in range(n)], tsbs_ctx).assign(pool="main", dataset="tsbs")
        df["split"] = stratified_split(df, seed=seed)
        rng = np.random.default_rng(seed)
        rows = np.exp(df.log_est_rows_scanned)
        c = float(np.median(rows))
        noise = lambda: np.exp(rng.normal(0, 0.05, len(df)))
        df["y_hot"] = np.where(df.eligible, (2 + rows * 40 / c) * noise(), np.nan)
        df["y_cold"] = (8 + rows * 4 / c) * noise()
        for col in ("cens_hot", "cens_cold", "mismatch", "hv_hot", "hv_cold"):
            df[col] = False
        df["plan_cost"] = rows * rng.uniform(0.8, 1.2, len(df)) if with_plan_cost else np.nan
        return df.reset_index(drop=True)

    return make


@pytest.fixture
def golden_dir():
    return Path(__file__).parent / "golden"


@pytest.fixture
def golden(golden_dir):
    """compare(name, value): checks `value` against tests/golden/<name>.json, which is written on first use.
    Set RQR_UPDATE_GOLDEN=1 to rewrite it on purpose, after a reviewed, intended change."""
    import json

    def compare(name, value):
        p = golden_dir / f"{name}.json"
        if not p.exists() or os.environ.get("RQR_UPDATE_GOLDEN") == "1":
            p.write_text(json.dumps(value, indent=1, sort_keys=True, default=str) + "\n")
            return
        expected = json.loads(p.read_text())
        actual = json.loads(json.dumps(value, sort_keys=True, default=str))
        if expected != actual:
            diffs = [k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)] \
                if isinstance(expected, dict) and isinstance(actual, dict) else ["<whole value>"]
            pytest.fail(f"golden/{name}.json differs in {len(diffs)} entr(ies), e.g. {sorted(diffs)[:5]}. "
                        f"If the change is intended, rerun with RQR_UPDATE_GOLDEN=1.")

    return compare
