"""Single-engine baseline: TimescaleDB native compression instead of a DuckDB copy.

The router's gains come mostly from sending big aggregating scans to a column store. TimescaleDB
can store chunks in a compressed columnar layout inside PostgreSQL, so the obvious question is
how much of the gain that alone delivers. Two compressed copies of the hot `cpu` hypertable are
built (the original table and its labels are not touched):

    cpu_comp_all   every chunk compressed (the most columnar PostgreSQL can be)
    cpu_comp_24h   chunks older than 24 h compressed, the last 24 h left as rows
                   (what a compression policy on a live ingest table looks like)

Both use segmentby = hostname, orderby = time DESC, plus the same two B-tree indexes as `cpu`.

Then every routable TSBS main-pool query is re-timed in ONE session on four configurations,
interleaved in a random order per batch: plain hot, both compressed copies, and cold. Doing all
four in the same session keeps day-to-day machine drift out of the comparison. Labels go to
out/labels_tsbs_compression.jsonl; out/labels_tsbs.jsonl is not touched. Answers on the compressed
copies are checked against plain hot with the harness fingerprint.

    python -m rqr.compression_baseline setup
    python -m rqr.compression_baseline label --budget-hours 3     # resumable
    python -m rqr.compression_baseline analyze --splits 10
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import timedelta

import numpy as np
import pandas as pd

from rqr.common import OUT, PG_DSN, TIMEOUT_S, get_context, open_cold
from rqr.data import load_dataset, read_jsonl, routable
from rqr.evaluate import frames, md
from rqr.harness import DuckTier, PostgresTier, fingerprints_match, measure
from rqr.models import DualRouter, b_static_recency

LABELS = OUT / "labels_tsbs_compression.jsonl"
SETUP = OUT / "compression_setup.json"
COPIES = {"comp_all": "cpu_comp_all", "comp_24h": "cpu_comp_24h"}
CONFIGS = ("plain", "comp_all", "comp_24h", "cold")
_CPU = re.compile(r"'(?:[^']|'')*'|\bcpu\b")   # literals matched first, then skipped


# ----------------------------------------------------------------------------
# setup
# ----------------------------------------------------------------------------
def _q(c, sql, args=None):
    c.execute(sql, args)
    return c.fetchall() if c.description else None


def setup():
    ctx = get_context("tsbs")
    hot = PostgresTier(PG_DSN, TIMEOUT_S)
    info = json.loads(SETUP.read_text()) if SETUP.exists() else {}
    with hot.conn.cursor() as c:
        c.execute("SET statement_timeout = 0")
        n_cpu = _q(c, "SELECT count(*) FROM cpu")[0][0]
        info["cpu_bytes"] = _q(c, "SELECT hypertable_size('cpu')")[0][0]
        for cfg, tbl in COPIES.items():
            exists = _q(c, "SELECT count(*) FROM timescaledb_information.hypertables WHERE hypertable_name = %s", (tbl,))[0][0]
            if exists and _q(c, f"SELECT count(*) FROM {tbl}")[0][0] == n_cpu and cfg in info:
                print(f"{tbl}: already built ({info[cfg]})")
                continue
            t0 = time.time()
            c.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
            c.execute(f"CREATE TABLE {tbl} (LIKE cpu INCLUDING DEFAULTS)")
            c.execute(f"SELECT create_hypertable('{tbl}', 'time', chunk_time_interval => INTERVAL '12 hours', "
                      f"create_default_indexes => false)")
            c.execute(f"CREATE INDEX {tbl}_time_idx ON {tbl} (time DESC)")
            c.execute(f"CREATE INDEX {tbl}_hostname_time_idx ON {tbl} (hostname, time DESC)")
            c.execute(f"INSERT INTO {tbl} SELECT * FROM cpu ORDER BY time")
            c.execute(f"ALTER TABLE {tbl} SET (timescaledb.compress, timescaledb.compress_segmentby = 'hostname', "
                      f"timescaledb.compress_orderby = 'time DESC')")
            load_s = time.time() - t0
            cut = ctx.simulated_now + timedelta(seconds=10) - timedelta(hours=24)
            chunks = _q(c, "SELECT format('%%I.%%I', chunk_schema, chunk_name), range_end FROM timescaledb_information.chunks "
                           "WHERE hypertable_name = %s ORDER BY range_start", (tbl,))
            todo = [ch for ch, end in chunks if cfg == "comp_all" or end <= cut]
            t1 = time.time()
            for ch in todo:
                c.execute(f"SELECT compress_chunk('{ch}')")
            comp_s = time.time() - t1
            c.execute(f"ANALYZE {tbl}")
            rows = _q(c, f"SELECT count(*) FROM {tbl}")[0][0]
            assert rows == n_cpu, f"{tbl}: {rows} rows, cpu has {n_cpu}"
            info[cfg] = dict(table=tbl, chunks=len(chunks), compressed_chunks=len(todo), rows=rows,
                             bytes=_q(c, f"SELECT hypertable_size('{tbl}')")[0][0],
                             load_s=round(load_s, 1), compress_s=round(comp_s, 1))
            print(f"{tbl}: {info[cfg]}", flush=True)
        c.execute(f"SET statement_timeout = '{int(TIMEOUT_S * 1000)}ms'")
    SETUP.write_text(json.dumps(info, indent=1))


# ----------------------------------------------------------------------------
# labeling
# ----------------------------------------------------------------------------
class Rewritten:
    """A PostgresTier that reads one of the compressed copies instead of `cpu`."""

    def __init__(self, base: PostgresTier, table: str):
        self.base, self.table, self.timeout_s, self.name = base, table, base.timeout_s, "hot"

    def run(self, sql: str):
        hits = [m for m in _CPU.finditer(sql) if not m.group().startswith("'")]
        assert hits, sql[:120]
        out = sql[:hits[0].start()] + self.table + sql[hits[0].end():]
        return self.base.run(out)


def label(budget_h: float, batch=50, cooldown_s=2.0, canary_every=4, seed=42):
    info = json.loads(SETUP.read_text())
    assert all(k in info for k in COPIES), "run `setup` first"
    df = load_dataset("tsbs", pools=("main",))
    R = routable(df)
    hot = PostgresTier(PG_DSN, TIMEOUT_S)
    tiers = {"plain": (hot, "sql_pg"), "cold": (DuckTier(open_cold(), TIMEOUT_S), "sql_duck"),
             **{k: (Rewritten(hot, t), "sql_pg") for k, t in COPIES.items()}}
    done = set()
    if LABELS.exists():
        done = {(r["qid"], r["index_config"]) for r in read_jsonl(LABELS).to_dict("records")}
    can_ids = json.loads((OUT / "canaries_tsbs.json").read_text())
    canaries = df[df.qid.isin(can_ids)][["qid", "sql_pg"]].to_dict("records")
    qs = R[["qid", "sql_pg", "sql_duck"]].to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(qs)
    deadline = time.time() + budget_h * 3600
    base_canary, epoch, n = None, 0, 0

    def write(m):
        with LABELS.open("a") as f:
            f.write(json.dumps(m if isinstance(m, dict) else m.__dict__) + "\n")

    def canary():
        nonlocal base_canary, epoch
        meds = {c["qid"]: measure(hot, c["qid"], c["sql_pg"], "canary").latency_ms for c in canaries}
        epoch += 1
        if base_canary is None:
            base_canary = meds
        drift = float(np.median([meds[k] / base_canary[k] for k in meds if meds[k] and base_canary.get(k)]))
        write(dict(qid="canary", tier="hot", index_config="canary", status="STABLE", latency_ms=drift,
                   canary_epoch=epoch, wall_clock=time.time(), fingerprint=None))
        return drift

    canary()
    for b in range(0, len(qs), batch):
        if time.time() > deadline:
            print("deadline reached; re-run to resume", flush=True)
            break
        order = list(CONFIGS)
        rng.shuffle(order)
        for cfg in order:
            tier, key = tiers[cfg]
            for q in qs[b:b + batch]:
                if (q["qid"], cfg) in done:
                    continue
                m = measure(tier, q["qid"], q[key], cfg)
                m.tier = "cold" if cfg == "cold" else "hot"
                m.canary_epoch = epoch
                write(m)
                n += 1
            time.sleep(cooldown_s)
        if (b // batch + 1) % canary_every == 0:
            d = canary()
            print(f"  {min(b + batch, len(qs))}/{len(qs)} queries, {n} new measurements, canary drift {d:.2f}", flush=True)
    print(f"done: {n} new measurements", flush=True)


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------
def session_labels(tol=0.35):
    L = read_jsonl(LABELS)
    c = L[L.qid == "canary"]
    bad = {int(e) for e, v in zip(c.canary_epoch, c.latency_ms) if abs(v - 1.0) > tol}
    bad |= {e - 1 for e in bad}
    dropped = int(((L.qid != "canary") & L.canary_epoch.isin(bad)).sum())
    L = L[(L.qid != "canary") & ~L.canary_epoch.isin(bad) & (L.status != "FAILED")]
    L = L.drop_duplicates(["qid", "index_config"], keep="last").set_index(["qid", "index_config"])
    y = L.latency_ms.where(L.status != "CENSORED_TIMEOUT", TIMEOUT_S * 1000.0).unstack()
    cens = (L.status == "CENSORED_TIMEOUT").unstack().fillna(False)
    fp = L.fingerprint.unstack()
    mism = pd.Series(False, index=y.index)
    for cfg in ("comp_all", "comp_24h", "cold"):
        mism |= np.array([not fingerprints_match(a, b) if isinstance(a, str) and isinstance(b, str) else False
                          for a, b in zip(fp["plain"], fp[cfg])], bool)
    return y, cens, mism, dict(dropped_bad_epochs=dropped, bad_epochs=sorted(bad), mismatches=int(mism.sum()))


def with_session(df, y, cens, mism, cold_cfg="cold"):
    """df with y_hot / y_cold replaced by this session's plain-hot and `cold_cfg` labels."""
    d = df.drop(columns=[c for c in df if c.startswith(("y_hot", "cens_hot", "y_cold", "cens_cold", "hv_"))])
    d = d.merge(y.add_prefix("y_").reset_index(), on="qid", how="left")
    d = d.merge(cens.add_prefix("cens_").reset_index(), on="qid", how="left")
    d["y_hot"], d["cens_hot"] = d.y_plain, d.cens_plain.fillna(False).astype(bool)
    d["y_cold"], d["cens_cold"] = d[f"y_{cold_cfg}"], d[f"cens_{cold_cfg}"].fillna(False).astype(bool)
    d["mismatch"] = d.qid.map(mism).fillna(False).astype(bool)
    return d


def fit(train, val):
    r = DualRouter.fit(train, val)
    r.tune_delta(routable(val))
    return r


def boot(a, b, orc, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx].sum(1) - b[idx].sum(1)) / orc[idx].sum(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def evaluate_split(df, y, cens, mism):
    duck = with_session(df, y, cens, mism, "cold")
    tr, va, te = frames(duck)
    R = routable(te)
    R = R[R[[f"y_{c}" for c in CONFIGS]].notna().all(axis=1)]
    lat = {c: R[f"y_{c}"].to_numpy(float) for c in CONFIGS}
    orc = np.minimum.reduce([lat[c] for c in CONFIGS])
    pol = {"always plain PostgreSQL (static rule)": lat["plain"],
           "always compressed, all chunks": lat["comp_all"],
           "always compressed after 24 h": lat["comp_24h"]}
    r = fit(tr, va)
    pol["router: PostgreSQL vs DuckDB"] = np.where(r.to_hot(R), lat["plain"], lat["cold"])
    for cfg, label in (("comp_all", "router: plain vs compressed (all)"), ("comp_24h", "router: plain vs compressed after 24 h")):
        alt = with_session(df, y, cens, mism, cfg)
        atr, ava, _ = frames(alt)
        ra = fit(atr, ava)
        pol[label] = np.where(ra.to_hot(R), lat["plain"], lat[cfg])
    pol["oracle: PostgreSQL vs DuckDB"] = np.minimum(lat["plain"], lat["cold"])
    pol["oracle: plain vs compressed (all)"] = np.minimum(lat["plain"], lat["comp_all"])
    pol["oracle: plain vs compressed after 24 h"] = np.minimum(lat["plain"], lat["comp_24h"])
    point = (R.has_aggregation == 0).to_numpy()
    return pol, orc, point, len(R)


def analyze(splits: int):
    from rqr.robustness import resplit
    y, cens, mism, info = session_labels()
    df = load_dataset("tsbs", pools=("main",))
    pol0, orc0, point0, n0 = evaluate_split(df, y, cens, mism)
    ref = "router: PostgreSQL vs DuckDB"
    rows = []
    for name, v in pol0.items():
        row = dict(policy=name, ratio=v.sum() / orc0.sum(), total_s=v.sum() / 1000,
                   points=v[point0].sum() / orc0[point0].sum(), scans=v[~point0].sum() / orc0[~point0].sum())
        if name != ref and not name.startswith("oracle"):
            lo, hi = boot(pol0[ref], v, orc0)
            row["router (PG vs DuckDB) minus this, 95%"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows.append(row)
    T0 = pd.DataFrame(rows)

    per = {}
    wtl = {}
    for i in range(splits):
        pol, orc, _, _ = evaluate_split(resplit(df, 1000 + i), y, cens, mism)
        for name, v in pol.items():
            per.setdefault(name, []).append(v.sum() / orc.sum())
            if name != ref and not name.startswith("oracle"):
                lo, hi = boot(pol[ref], v, orc, seed=i)
                wtl.setdefault(name, []).append("win" if hi < 0 else ("loss" if lo > 0 else "tie"))
        print(f"  split {i + 1}/{splits}", flush=True)
    rows = []
    for name, v in per.items():
        w = wtl.get(name)
        rows.append(dict(policy=name, mean=np.mean(v), sd=np.std(v), min=np.min(v), max=np.max(v),
                         **{"router (PG vs DuckDB) W/T/L": "-" if w is None else f"{w.count('win')}/{w.count('tie')}/{w.count('loss')}"}))
    T1 = pd.DataFrame(rows)

    setup_info = json.loads(SETUP.read_text())
    sizes = {k: round(v["bytes"] / 2**20) for k, v in setup_info.items() if isinstance(v, dict)}
    sizes["cpu (plain)"] = round(setup_info["cpu_bytes"] / 2**20)
    out = ["# TimescaleDB compression as a single-engine baseline\n",
           f"All four configurations re-timed in one session. Label info: {json.dumps(info)}. "
           f"Storage (MB): {sizes}. Compression time (s): "
           f"{ {k: v['compress_s'] for k, v in setup_info.items() if isinstance(v, dict)} }.\n",
           f"## Fixed split ({n0} routable test queries)\n",
           "ratio = total chosen latency / the per-query best of all four configurations. "
           "Bootstrap: router (PostgreSQL vs DuckDB) minus the policy, in ratio units; an interval below 0 favours the router.\n",
           md(T0),
           f"\n## Over {splits} re-drawn splits\n", md(T1)]
    res = dict(info=info, setup=setup_info, fixed=T0.to_dict("records"), splits=T1.to_dict("records"), per_split=per)
    (OUT / "compression_results.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "compression_results.md").write_text("\n".join(out))
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["setup", "label", "analyze"])
    ap.add_argument("--budget-hours", type=float, default=3.0)
    ap.add_argument("--splits", type=int, default=10)
    a = ap.parse_args()
    {"setup": setup, "label": lambda: label(a.budget_hours), "analyze": lambda: analyze(a.splits)}[a.cmd]()


if __name__ == "__main__":
    main()
