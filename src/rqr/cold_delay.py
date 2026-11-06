"""Cold tier on object storage: re-score routing with a simulated per-request delay.

The measured cold labels read local Parquet on the laptop's SSD, warm in the OS page cache. A real
cold tier is object storage (S3 or similar), where every request pays a round trip (RTT) and
bytes come at a limited bandwidth. No new labels are measured here. For every TSBS query the exact
read set is derived from the Parquet metadata, as DuckDB would prune it:

  files      = daily partitions (dt=...) overlapping the query's time window
  row groups = row groups in those files whose time min/max overlap the window (data is time-sorted)
  columns    = columns the SQL references (SELECT * -> all), plus the time column
  bytes      = compressed size of those column chunks

and the cold label becomes

  y_cold' = y_cold + RTT * (1 + ceil(files / P) + ceil(files * row groups * columns / P)) + bytes / BW

i.e. one LIST request, one footer request per file, one ranged GET per column chunk, P requests in
flight at once (DuckDB's thread count), then transfer time. Metadata caching, request coalescing
and prefetching would lower the delay; throttling and tail latency would raise it. This is a
model, not a measurement: see `calibrate` in the docstring of main().

The router is retrained on the new labels in every scenario, the rules are re-tuned where they are
tuned, and every policy is scored on the fixed split (seed 42) and on the 10 re-drawn splits of
robustness.py. Decision overhead is not charged.

    python -m rqr.cold_delay            # writes out/cold_delay.json and out/cold_delay.md
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone

import duckdb
import numpy as np
import pandas as pd
import sqlglot
from sqlglot import exp

from rqr.common import COLD, OUT
from rqr.data import load_dataset, routable
from rqr.evaluate import all_policies, frames, md
from rqr.models import DualRouter, paired_bootstrap, point_mask, route_metrics
from rqr.robustness import resplit

ROUTER, BYPASS, STATIC = "router (dual LightGBM)", "router + point-lookup bypass", "static recency rule"
POINT = "point rule (point -> hot, rest -> cold)"
# (label, RTT ms, aggregate bandwidth MB/s, coalesced): coalesced = one GET per row group instead of
# one per column chunk (an optimistic reader that merges a row group's column ranges)
SCENARIOS = [("local SSD (measured)", 0.0, math.inf, False),
             ("RTT 1 ms, 200 MB/s, coalesced", 1.0, 200.0, True), ("RTT 1 ms, 200 MB/s", 1.0, 200.0, False),
             ("RTT 2 ms, 200 MB/s, coalesced", 2.0, 200.0, True), ("RTT 5 ms, 100 MB/s, coalesced", 5.0, 100.0, True),
             ("RTT 5 ms, 100 MB/s", 5.0, 100.0, False), ("RTT 20 ms, 100 MB/s, coalesced", 20.0, 100.0, True),
             ("RTT 20 ms, 100 MB/s", 20.0, 100.0, False), ("RTT 100 ms, 100 MB/s", 100.0, 100.0, False)]
P = 4                       # requests in flight (open_cold uses 4 threads)


def _ts(v) -> datetime:
    d = datetime.fromisoformat(str(v).replace(" ", "T").replace("+00", "+00:00") if str(v).endswith("+00") else str(v))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def row_groups(cold_dir=COLD) -> tuple[pd.DataFrame, list[str]]:
    """One row per (file, row group): dt, time min/max, compressed bytes per column."""
    c = duckdb.connect()
    m = c.execute(f"""SELECT file_name, row_group_id, path_in_schema AS col, stats_min, stats_max, total_compressed_size AS bytes
                      FROM parquet_metadata('{cold_dir}/cpu/*/*.parquet')""").df()
    cols = sorted(m.col.unique())
    t = m[m.col == "time"].set_index(["file_name", "row_group_id"])
    w = m.pivot_table(index=["file_name", "row_group_id"], columns="col", values="bytes", aggfunc="sum")
    w["t_min"] = t.stats_min.map(_ts)
    w["t_max"] = t.stats_max.map(_ts)
    w["dt"] = [f.split("dt=")[1].split("/")[0] for f, _ in w.index]
    return w.reset_index(), cols


def referenced_columns(sql: str, cols: list[str]) -> list[str]:
    ast = sqlglot.parse_one(sql, read="duckdb")
    if any(isinstance(s, exp.Star) for s in ast.find_all(exp.Star)):
        return list(cols)
    used = {c.name.lower() for c in ast.find_all(exp.Column)} & set(cols)
    return sorted(used | {"time"})


def read_set(q: pd.Series, rg: pd.DataFrame, cols: list[str]) -> dict:
    lo = _ts(q.lo) if isinstance(q.lo, str) else rg.t_min.min()
    hi = _ts(q.hi) if isinstance(q.hi, str) else rg.t_max.max() + pd.Timedelta(seconds=1)
    k = (rg.dt >= f"{lo:%Y-%m-%d}") & (rg.dt <= f"{hi:%Y-%m-%d}") & (rg.t_max >= lo) & (rg.t_min < hi)
    use = referenced_columns(q.sql_duck, cols)
    sel = rg[k]
    return dict(files=int(sel.file_name.nunique()), row_groups=int(len(sel)), columns=len(use),
                chunks=int(len(sel) * len(use)), bytes=float(sel[use].to_numpy().sum()))


def delay_ms(rs: pd.DataFrame, rtt: float, bw_mb_s: float, coalesced: bool = False) -> np.ndarray:
    reqs = 1 + np.ceil(rs.files / P) + np.ceil((rs.row_groups if coalesced else rs.chunks) / P)
    xfer = 0.0 if math.isinf(bw_mb_s) else rs.bytes / (bw_mb_s * 1e6) * 1000
    return (rtt * reqs + xfer).to_numpy(float)


def with_delay(df: pd.DataFrame, d: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["y_cold"] = out.y_cold + out.qid.map(d).fillna(0.0)
    return out


def fit(train, val):
    r = DualRouter.fit(train, val)
    r.tune_delta(routable(val))
    return r


def score(df) -> dict:
    train, val, test = frames(df)
    R = routable(test)
    pol = all_policies(train, val, R, fit(train, val), 0)
    pol[POINT] = point_mask(R)
    return R, pol


def calibrated_scenarios(path=None) -> list:
    """Scenarios corrected by the measured remote reads of rqr.cold_calibrate (out/cold_calibrate.json):

      round trips only  : beta * model, beta = measured (remote - remote with no delay) / model at that RTT
      + HTTP overhead   : the above + the measured per-shape cost of reading over HTTP at all (remote with no
                          delay - local); an upper bound, since part of it is the Python test server
    """
    c = json.loads((path or OUT / "cold_calibrate.json").read_text())
    q = pd.DataFrame(c["queries"])
    alpha = q[q.scenario == "HTTP, no delay"].groupby("shape").added_ms.median().to_dict()
    out = [("HTTP overhead only (RTT 0)", 0.0, math.inf, False, 1.0, alpha)]
    for s in c["summary"]:
        if not s["scenario"].startswith("RTT"):
            continue
        rtt = float(s["scenario"].split()[1])
        bw = float(s["scenario"].split(", ")[1].split()[0])
        beta = float(s["rtt_part / model (median)"])
        out += [(f"RTT {rtt:g} ms, {bw:g} MB/s, round trips x{beta:.2f}", rtt, bw, False, beta, {}),
                (f"RTT {rtt:g} ms, {bw:g} MB/s, round trips x{beta:.2f} + HTTP overhead", rtt, bw, False, beta, alpha)]
    return out


def main():
    """--calibrated re-scores with the delay corrected by the measured remote reads (see calibrated_scenarios)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--calibrated", action="store_true")
    a = ap.parse_args()
    tsbs = load_dataset("tsbs")
    rg, cols = row_groups()
    main_q = tsbs[tsbs.pool == "main"]
    rs = pd.DataFrame([read_set(q, rg, cols) for _, q in main_q.iterrows()], index=main_q.qid.to_numpy())
    print(f"read sets: {len(rs)} queries; median files {rs.files.median():.0f}, row groups {rs.row_groups.median():.0f}, "
          f"chunks {rs.chunks.median():.0f}, MB {rs.bytes.median() / 1e6:.2f}", flush=True)

    res = dict(model=dict(P=P, formula="RTT*(1+ceil(files/P)+ceil(chunks/P)) + bytes/BW; coalesced: row groups instead of chunks"),
               read_set=rs.describe().to_dict(), scenarios=[])
    fixed_rows, boot_rows, split_rows = [], [], []
    shape = main_q.set_index("qid").shape_id
    for label, rtt, bw, co, *cal in (calibrated_scenarios() if a.calibrated else SCENARIOS):
        d = pd.Series(delay_ms(rs, rtt, bw, co), index=rs.index)
        if cal:                                          # (beta, per-shape fixed HTTP cost)
            d = d * cal[0] + shape.reindex(rs.index).map(cal[1]).fillna(0.0).astype(float)
        df = with_delay(tsbs, d)
        R, pol = score(df)
        hot_best = float((R.y_hot < R.y_cold).mean())
        row = dict(scenario=label, median_delay_ms=float(d.loc[R.qid].median()), hot_is_faster=hot_best)
        for name in (ROUTER, BYPASS, POINT, STATIC, "always cold", "planner-cost rule",
                     "structure lookup (tuned on train+val)", "rows-threshold rule", "direct classifier"):
            if name in pol:
                row[name] = route_metrics(R, pol[name])["latency_ratio"]
        fixed_rows.append(row)
        for name in (STATIC, POINT, "planner-cost rule", "structure lookup (tuned on train+val)", "direct classifier"):
            if name in pol:
                dd, lo, hi = paired_bootstrap(R, pol[ROUTER], pol[name])
                boot_rows.append(dict(scenario=label, baseline=name, diff=dd, lo=lo, hi=hi,
                                      verdict="router better" if hi < 0 else ("router worse" if lo > 0 else "no significant difference")))
        # re-drawn splits: router vs static and vs the point rule
        wtl = {STATIC: [], POINT: [], "planner-cost rule": []}
        ratios = {ROUTER: [], STATIC: [], POINT: [], "planner-cost rule": []}
        for s in [1000 + i for i in range(a.splits)]:
            Rs, ps = score(resplit(df, s))
            for n in ratios:
                if n in ps:
                    ratios[n].append(route_metrics(Rs, ps[n])["latency_ratio"])
            for n in wtl:
                if n in ps:
                    _, lo, hi = paired_bootstrap(Rs, ps[ROUTER], ps[n])
                    wtl[n].append("win" if hi < 0 else ("loss" if lo > 0 else "tie"))
        sr = dict(scenario=label)
        for n, v in ratios.items():
            if v:
                sr[f"{n} mean"] = float(np.mean(v))
        for n, v in wtl.items():
            if v:
                sr[f"router vs {n} W/T/L"] = f"{v.count('win')}/{v.count('tie')}/{v.count('loss')}"
        split_rows.append(sr)
        print(f"  {label}: router {row[ROUTER]:.3f}  static {row[STATIC]:.3f}  point {row[POINT]:.3f}  "
              f"hot faster for {hot_best:.0%}  | splits: {sr}", flush=True)

    ft, bt, st = pd.DataFrame(fixed_rows), pd.DataFrame(boot_rows), pd.DataFrame(split_rows)
    res.update(fixed=ft.to_dict("records"), bootstrap=bt.to_dict("records"), splits=st.to_dict("records"))
    q = rs.describe().T[["mean", "50%", "max"]]
    sfx = "_calibrated" if a.calibrated else ""
    out = ["# Cold tier on simulated object storage (TSBS)" + (", delay calibrated on real remote reads" if a.calibrated else "") + "\n",
           *(["Delay = model x beta (measured round-trip factor at that RTT, out/cold_calibrate.json), optionally plus "
              "the measured per-shape cost of reading over HTTP at all (an upper bound: part of it is the Python test server).\n"]
             if a.calibrated else []),
           "Model, not measurement: the measured local cold labels plus "
           f"RTT x (1 + ceil(files/{P}) + ceil(column chunks/{P})) + bytes / bandwidth (`coalesced`: row groups instead of "
           "column chunks), with the read set taken from the "
           "Parquet metadata (partition and row-group pruning on time; referenced columns only). The router is retrained "
           "and tuned rules re-tuned in every scenario. Decision overhead not charged.\n",
           "## Read sets (per query, main pool)\n", md(q.reset_index().rename(columns={"index": "quantity"})),
           "\n## Fixed split: latency ratio (total chosen / oracle; lower is better)\n",
           "`hot_is_faster` = share of routable test queries where the hot tier wins.\n", md(ft),
           "\n## Fixed split: paired bootstrap, router minus baseline\n", md(bt),
           f"\n## {a.splits} re-drawn splits\n", md(st)]
    (OUT / f"cold_delay{sfx}.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / f"cold_delay{sfx}.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
