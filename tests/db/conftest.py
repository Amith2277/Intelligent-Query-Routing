"""Session setup for the db tier: a throwaway database `rqr_test`, seeded with a small synthetic TSBS
dataset through the real preparation code (synth_data.make_tsbs -> prep_tsbs.main: Parquet export,
parity check, hot-tier trim, saved context). The database is dropped at the end unless
RQR_KEEP_TEST_DB=1. The top-level conftest has already pointed RQR_ROOT at a temp folder and refused
the production database.
"""
from __future__ import annotations

import os
import re

import pytest

N_HOSTS = 20


def _admin_dsn(dsn: str) -> str:
    return re.sub(r"dbname\s*=\s*\S+", "dbname=postgres", dsn)


@pytest.fixture(scope="session", autouse=True)
def seeded():
    import psycopg2
    dsn = os.environ["RQR_PG_DSN"]
    db = re.search(r"dbname\s*=\s*(\S+)", dsn).group(1)
    assert db.startswith("rqr_test"), f"db tier must use a throwaway rqr_test* database, got {db}"
    admin = psycopg2.connect(_admin_dsn(dsn))
    admin.autocommit = True
    with admin.cursor() as c:
        c.execute(f"DROP DATABASE IF EXISTS {db} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {db}")
    with psycopg2.connect(dsn) as conn, conn.cursor() as c:
        c.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")
    from rqr import prep_tsbs, synth_data
    from rqr.common import get_context
    synth_data.make_tsbs(days=30, step_s=1800, hosts=N_HOSTS)
    prep_tsbs.main()
    ctx = get_context("tsbs")
    yield ctx
    if os.environ.get("RQR_KEEP_TEST_DB") != "1":
        with admin.cursor() as c:
            c.execute(f"DROP DATABASE IF EXISTS {db} WITH (FORCE)")
    admin.close()


@pytest.fixture
def ctx(seeded):
    return seeded


@pytest.fixture
def n_hosts():
    return N_HOSTS


@pytest.fixture
def pg():
    from rqr.common import open_pg
    conn = open_pg()
    yield conn
    conn.close()


@pytest.fixture
def cold():
    from rqr.common import open_cold
    return open_cold()
