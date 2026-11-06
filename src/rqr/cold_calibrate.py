"""Calibrate the cold_delay model against real remote reads.

cold_delay.py adds a modelled object-storage delay to the measured local cold labels. This module
checks that model: it serves the cold Parquet files over HTTP from a local server that injects a
fixed delay per request (the round trip) and a shared bandwidth limit, points DuckDB's httpfs reader
at it, and times a sample of TSBS test queries:

  local      the cold tier as labelled (local files, warm OS cache)
  http RTT r the same files over HTTP with r ms per request, DuckDB's own file cache off

For every query it records the measured extra time (remote - local), the requests and bytes DuckDB
actually fetched, and the model's prediction for the same scenario (per-chunk and coalesced
variants). The result answers: does the model get the request count and the added time right, and
does the routing conclusion of cold_delay (which tier wins) hold on measured remote times?

    python -m rqr.cold_calibrate [--per-shape 12] [--reps 3]   # writes out/cold_calibrate.{json,md}
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from rqr.cold_delay import P, delay_ms, read_set, row_groups
from rqr.common import COLD, OUT, open_cold
from rqr.data import load_dataset, routable
from rqr.evaluate import md
from rqr.harness import fingerprint, fingerprints_match

# (label, RTT ms, bandwidth MB/s): the measured scenarios, a subset of cold_delay.SCENARIOS
SCENARIOS = [("HTTP, no delay", 0.0, math.inf), ("RTT 1 ms, 200 MB/s", 1.0, 200.0),
             ("RTT 5 ms, 100 MB/s", 5.0, 100.0), ("RTT 20 ms, 100 MB/s", 20.0, 100.0)]


def parse_range(h: str | None, size: int) -> tuple[int, int] | None:
    """'bytes=a-b' / 'bytes=a-' / 'bytes=-n' -> inclusive (start, end) clipped to the file; None = whole file."""
    if not h or not h.startswith("bytes="):
        return None
    a, _, b = h[6:].split(",")[0].strip().partition("-")
    if a == "":
        n = int(b)
        return max(0, size - n), size - 1
    start = int(a)
    end = min(int(b), size - 1) if b else size - 1
    return start, end


_FIELDS = ("rtt", "bw", "requests", "gets", "bytes", "inflight", "max_inflight", "busy_us", "conns")


def _serve(root: str, shared: dict, port_q):
    """Child process: the HTTP server. Runs apart from DuckDB so the two don't share one GIL."""
    root = Path(root)
    lock = threading.Lock()
    state = {"next_free": 0.0}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True           # else headers + body = a 40 ms delayed-ACK stall per request

        def log_message(self, *a):
            pass

        def setup(self):
            super().setup()
            with shared["conns"].get_lock():
                shared["conns"].value += 1

        def _serve(self, body: bool):
            t_in, slept = time.perf_counter(), 0.0
            f = (root / self.path.lstrip("/").split("?")[0]).resolve()
            if root.resolve() not in f.parents or not f.is_file():
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            with shared["inflight"].get_lock():
                shared["inflight"].value += 1
                shared["max_inflight"].value = max(shared["max_inflight"].value, shared["inflight"].value)
            size = f.stat().st_size
            rng = parse_range(self.headers.get("Range"), size)
            start, end = rng if rng else (0, size - 1)
            n = end - start + 1
            rtt, bw = shared["rtt"].value, shared["bw"].value
            if rtt:
                time.sleep(rtt / 1000)
                slept += rtt / 1000
            if body and bw > 0 and n > 0:                # bw <= 0 means unlimited
                with lock:                               # shared link: transfers queue behind each other
                    t0 = max(time.perf_counter(), state["next_free"])
                    state["next_free"] = done = t0 + n / (bw * 1e6)
                w = max(0.0, done - time.perf_counter())
                time.sleep(w)
                slept += w
            with open(f, "rb") as fh:
                fh.seek(start)
                data = fh.read(n) if body else b""
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(n))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Last-Modified", self.date_time_string(int(f.stat().st_mtime)))
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if body:
                self.wfile.write(data)
            busy = int((time.perf_counter() - t_in - slept) * 1e6)    # server time, excluding injected waits
            for k, v in (("requests", 1), ("gets", int(body)), ("bytes", n if body else 0), ("inflight", -1), ("busy_us", busy)):
                with shared[k].get_lock():
                    shared[k].value += v

        def do_GET(self):
            self._serve(True)

        def do_HEAD(self):
            self._serve(False)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
    httpd.daemon_threads = True
    port_q.put(httpd.server_address[1])
    httpd.serve_forever()


class DelayServer:
    """Range-capable static file server, in its own process, with a per-request delay (the round trip)
    and an aggregate bandwidth cap. Counts requests, GETs, bytes and the peak number in flight."""

    def __init__(self, root: Path):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.shared = {k: ctx.Value("d" if k in ("rtt", "bw") else "q", 0) for k in _FIELDS}
        q = ctx.Queue()
        self.proc = ctx.Process(target=_serve, args=(str(root), self.shared, q), daemon=True)
        self.proc.start()
        self.port = q.get(timeout=60)

    def set(self, rtt_ms: float, bw_mb_s: float):
        self.shared["rtt"].value = rtt_ms
        self.shared["bw"].value = 0.0 if math.isinf(bw_mb_s) else bw_mb_s

    def reset(self) -> dict:
        ks = ("requests", "gets", "bytes", "max_inflight", "busy_us", "conns")
        s = {k: self.shared[k].value for k in ks}
        for k in ks:
            self.shared[k].value = 0
        return s

    def close(self):
        self.proc.terminate()
        self.proc.join()


def open_remote(port: int, cold_dir: Path = COLD, threads: int = 4):
    """DuckDB connection whose cpu/tags views read the cold files over HTTP, with no cross-query cache."""
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}")
    con.execute("SET memory_limit = '3GB'")
    con.execute("LOAD httpfs")
    con.execute("SET enable_external_file_cache = false")
    con.execute("SET enable_http_metadata_cache = false")
    con.execute("SET TimeZone = 'UTC'")
    con.execute("SET preserve_insertion_order = false")            # as open_cold
    base = f"http://127.0.0.1:{port}"
    cpu = sorted(p.relative_to(cold_dir).as_posix() for p in (cold_dir / "cpu").glob("*/*.parquet"))
    tags = sorted(p.relative_to(cold_dir).as_posix() for p in (cold_dir / "tags").glob("*.parquet"))
    lst = lambda fs: "[" + ", ".join(f"'{base}/{f}'" for f in fs) + "]"
    con.execute(f"CREATE VIEW cpu AS SELECT * FROM read_parquet({lst(cpu)}, hive_partitioning=true)")
    con.execute(f"CREATE VIEW tags AS SELECT * FROM read_parquet({lst(tags)})")
    return con


def timed(con, sql: str, reps: int) -> tuple[float, list]:
    con.execute(sql).fetchall()                         # warm-up (discarded), as in the harness
    ts, rows = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        rows = con.execute(sql).fetchall()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts)), rows


def sample(tsbs: pd.DataFrame, per_shape: int, seed: int = 7) -> pd.DataFrame:
    R = routable(tsbs[(tsbs.pool == "main") & (tsbs.split == "test")])
    n = R.groupby("shape_id").qid.transform("size").clip(upper=per_shape)
    rank = R.sample(frac=1, random_state=seed).groupby("shape_id").cumcount()
    return R[rank.reindex(R.index) < n].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-shape", type=int, default=12)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    tsbs = load_dataset("tsbs")
    S = sample(tsbs, a.per_shape)
    rg, cols = row_groups()
    rs = pd.DataFrame([read_set(q, rg, cols) for _, q in S.iterrows()])
    print(f"sample: {len(S)} test queries over {S.shape_id.nunique()} shapes; reps {a.reps}", flush=True)

    loc = open_cold()
    local, ref = [], []
    for sql in S.sql_duck:
        t, rows = timed(loc, sql, a.reps)
        local.append(t)
        ref.append(fingerprint(rows))
    S["local_ms"] = local

    srv = DelayServer(COLD)
    con = open_remote(srv.port)
    rows_out, summary = [], []
    for label, rtt, bw in SCENARIOS:
        srv.set(rtt, bw)
        meas, reqs, gets, nbytes, peak, busy, conns, bad = [], [], [], [], [], [], [], 0
        for i, sql in enumerate(S.sql_duck):
            con.execute(sql).fetchall()                 # warm-up
            srv.reset()
            t0 = time.perf_counter()
            res = con.execute(sql).fetchall()
            first = (time.perf_counter() - t0) * 1000
            st = srv.reset()
            others = []
            for _ in range(a.reps - 1):
                t0 = time.perf_counter()
                con.execute(sql).fetchall()
                others.append((time.perf_counter() - t0) * 1000)
            srv.reset()
            meas.append(float(np.median([first] + others)))
            reqs.append(st["requests"]); gets.append(st["gets"]); nbytes.append(st["bytes"]); peak.append(st["max_inflight"])
            busy.append(st["busy_us"] / 1000); conns.append(st["conns"])
            bad += not fingerprints_match(fingerprint(res), ref[i])
        m = np.array(meas)
        if not rtt:
            base_http = m.copy()                         # protocol + server cost with no injected delay
        added = m - S.local_ms.to_numpy()
        pred = delay_ms(rs, rtt, bw, False)
        pred_co = delay_ms(rs, rtt, bw, True)
        model_reqs = (1 + np.ceil(rs.files / P) + np.ceil(rs.chunks / P)).to_numpy()
        hot = S.y_hot.to_numpy()
        for j in range(len(S)):
            rows_out.append(dict(scenario=label, qid=S.qid.iloc[j], shape=S.shape_id.iloc[j], local_ms=local[j],
                                 remote_ms=meas[j], added_ms=float(added[j]), rtt_part_ms=float(m[j] - base_http[j]), model_ms=float(pred[j]),
                                 model_coalesced_ms=float(pred_co[j]), requests=reqs[j], gets=gets[j], max_inflight=peak[j], server_busy_ms=busy[j], new_connections=conns[j], bytes=nbytes[j],
                                 model_bytes=float(rs.bytes.iloc[j]), files=int(rs.files.iloc[j]),
                                 row_groups=int(rs.row_groups.iloc[j]), chunks=int(rs.chunks.iloc[j]), y_hot=float(hot[j])))
        row = dict(scenario=label, queries=len(S), result_mismatches=int(bad),
                   median_remote_ms=float(np.median(m)), median_added_ms=float(np.median(added)),
                   median_model_ms=float(np.median(pred)), median_model_coalesced_ms=float(np.median(pred_co)),
                   median_requests=float(np.median(reqs)), max_in_flight=int(max(peak)), median_server_busy_ms=float(np.median(busy)), median_new_connections=float(np.median(conns)), median_model_requests=float(np.median(model_reqs)),
                   median_MB=float(np.median(nbytes)) / 1e6, median_model_MB=float(rs.bytes.median()) / 1e6)
        if rtt:
            ok = pred > 0
            rtt_part = m - base_http
            row["median_rtt_part_ms"] = float(np.median(rtt_part))
            row["rtt_part / model (median)"] = float(np.median(rtt_part[ok] / pred[ok]))
            row["added / model (median)"] = float(np.median(added[ok] / pred[ok]))
            row["added / coalesced model (median)"] = float(np.median(added[ok] / pred_co[ok]))
            row["spearman(added, model)"] = float(pd.Series(added).corr(pd.Series(pred), method="spearman"))
        row["hot faster: measured"] = float((hot < m).mean())
        row["hot faster: model"] = float((hot < S.local_ms.to_numpy() + pred).mean())
        row["hot faster: coalesced model"] = float((hot < S.local_ms.to_numpy() + pred_co).mean())
        row["decision agrees: model"] = float(((hot < m) == (hot < S.local_ms.to_numpy() + pred)).mean())
        row["decision agrees: coalesced"] = float(((hot < m) == (hot < S.local_ms.to_numpy() + pred_co)).mean())
        summary.append(row)
        print(f"  {label}: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()
                                         if k != "scenario"), flush=True)
    srv.close()

    D, T = pd.DataFrame(rows_out), pd.DataFrame(summary)
    per_shape = (D[D.scenario == SCENARIOS[2][0]].groupby("shape")
                 .agg(n=("qid", "size"), local_ms=("local_ms", "median"), added_ms=("added_ms", "median"), rtt_part_ms=("rtt_part_ms", "median"),
                      model_ms=("model_ms", "median"), model_coalesced_ms=("model_coalesced_ms", "median"),
                      requests=("requests", "median"), files=("files", "median"), row_groups=("row_groups", "median"),
                      chunks=("chunks", "median")).reset_index())
    res = dict(sample=dict(queries=len(S), shapes=int(S.shape_id.nunique()), reps=a.reps, P=P,
                           duckdb=duckdb.__version__),
               summary=T.to_dict("records"), per_shape_rtt5=per_shape.to_dict("records"), queries=D.to_dict("records"))
    out = ["# Calibration of the cold-tier delay model against real remote reads (TSBS)\n",
           f"{len(S)} test queries ({a.per_shape} per shape, {S.shape_id.nunique()} shapes), DuckDB {duckdb.__version__} "
           "with httpfs, reading the cold Parquet files from a local HTTP server that adds the round trip to every "
           "request and caps the shared bandwidth. DuckDB's external file cache and HTTP metadata cache are off. "
           f"`rtt part` = remote - remote with no delay (the share caused by the round trips and bandwidth alone). Times are the median of {a.reps} runs after a warm-up; `added` = remote - local. "
           "Model = cold_delay.delay_ms for the same RTT and bandwidth. "
           "`hot faster` compares the hot label with the measured or modelled remote cold time.\n",
           "## Summary\n", md(T), "\n## Per shape at RTT 5 ms, 100 MB/s (medians)\n", md(per_shape)]
    (OUT / "cold_calibrate.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "cold_calibrate.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
