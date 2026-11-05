"""C00 Environment & config (rqr.common, requirements.txt).

Threats: tests or tools writing into the production folder or database; environment variables
ignored; library versions drifting from the pins the results were produced with; modules that do
work (or fail) at import time; sessions that are not in UTC.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"


def _run(code: str, env_extra: dict, timeout=120) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RQR_")}
    env.update(PYTHONPATH=str(SRC), **env_extra)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)


def test_root_is_isolated_from_production():
    from rqr import common
    assert common.ROOT == Path(os.environ["RQR_ROOT"])
    assert common.ROOT.resolve() != (Path.home() / "rqr").resolve()
    assert common.OUT.parent == common.ROOT and common.POOLS.parent == common.OUT


def test_environment_variables_are_honoured(tmp_path):
    r = _run("from rqr import common; print(common.TIMEOUT_S, common.TIMESCALE, common.PG_DSN, common.ROOT)",
             {"RQR_ROOT": str(tmp_path), "RQR_TIMEOUT_S": "7", "RQR_TIMESCALE": "0", "RQR_PG_DSN": "dbname=x"})
    assert r.returncode == 0, r.stderr
    timeout, ts, dsn, root = r.stdout.split()
    assert (float(timeout), ts, dsn, root) == (7.0, "False", "dbname=x", str(tmp_path))


@pytest.mark.parametrize("dsn", ["host=localhost dbname=rqr user=postgres", "dbname=rqr"])
def test_guard_refuses_the_production_database(dsn, tmp_path):
    """The conftest guard must abort a non-data tier pointed at the production database."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("RQR_")}
    env.update(PYTHONPATH=str(SRC), RQR_TEST_TIER="db", RQR_PG_DSN=dsn, RQR_ROOT=str(tmp_path))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--co", str(REPO / "tests" / "db")], cwd=REPO,
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "production database" in (r.stdout + r.stderr)


def test_guard_refuses_the_production_folder():
    env = {k: v for k, v in os.environ.items() if not k.startswith("RQR_")}
    env.update(PYTHONPATH=str(SRC), RQR_TEST_TIER="unit", RQR_ROOT=str(Path.home() / "rqr"))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "--co", str(REPO / "tests" / "unit")], cwd=REPO,
                       env=env, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "production out/ folder" in (r.stdout + r.stderr)


def test_installed_versions_match_the_pins():
    """Results were produced with these versions; an upgrade (sqlglot AST, DuckDB SQL semantics, LightGBM
    training) can silently change features, query answers or models."""
    pins = {}
    for line in (REPO / "requirements.txt").read_text().splitlines():
        m = re.fullmatch(r"\s*([A-Za-z0-9_.-]+)==([^\s#]+).*", line)
        if m:
            pins[m.group(1)] = m.group(2)
    assert pins, "no pinned versions found"
    wrong = {p: (v, metadata.version(p)) for p, v in pins.items() if metadata.version(p) != v}
    assert not wrong, f"installed versions differ from requirements.txt (pinned, installed): {wrong}"


@pytest.mark.threat
def test_unpinned_dependencies_are_listed():
    """Unpinned packages (numpy, pandas, scikit-learn, ...) can change behaviour on reinstall. This records
    them; it fails only if a core numeric library is unpinned, so the risk stays visible."""
    unpinned = [l.strip() for l in (REPO / "requirements.txt").read_text().splitlines()
                if l.strip() and not l.startswith("#") and "==" not in l]
    core = {"numpy", "pandas", "scikit-learn"} & set(unpinned)
    assert not core, f"core numeric libraries are not pinned: {sorted(core)} (all unpinned: {unpinned})"


@pytest.mark.threat
def test_importing_any_module_has_no_side_effects(tmp_path):
    """Every module must import without running an analysis, printing, or touching a database.
    (Import is what tools, notebooks and test collection do.)"""
    mods = sorted(p.stem for p in (SRC / "rqr").glob("*.py") if p.stem != "__init__")
    code = f"""
import contextlib, importlib, io, json, time
out = {{}}
for m in {mods!r}:
    buf = io.StringIO(); t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf):
            importlib.import_module("rqr." + m)
        err = None
    except BaseException as e:
        err = type(e).__name__ + ": " + str(e)[:120]
    out[m] = dict(err=err, printed=buf.getvalue()[:120], seconds=round(time.time() - t0, 2))
print(json.dumps(out))
"""
    r = _run(code, {"RQR_ROOT": str(tmp_path), "RQR_PG_DSN": os.environ["RQR_PG_DSN"]}, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    bad = {m: v for m, v in res.items() if v["err"] or v["printed"].strip()}
    assert not bad, f"modules that fail or print on import: {bad}"
    created = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*"))
    assert set(created) <= {"data", "data/cold", "out", "out/pools"}, f"import created unexpected files: {created}"


def test_duckdb_session_is_utc(tmp_path):
    from rqr.common import open_cold
    con = open_cold(cold_dir=tmp_path)
    assert con.execute("SELECT current_setting('TimeZone')").fetchone()[0] == "UTC"


def test_context_round_trip_keeps_timezone(tsbs_ctx):
    from rqr import common
    p = common.save_context(tsbs_ctx)
    assert p.parent == common.OUT
    back = common.load_context("tsbs")
    assert back == tsbs_ctx
    assert back.data_start.tzinfo is not None and back.hot_min_time.utcoffset().total_seconds() == 0
