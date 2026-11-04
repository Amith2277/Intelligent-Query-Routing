"""Is the cold tier's slowness on bucketed queries a DuckDB time-zone artifact? (threat to validity)

Every TSBS shape that uses time_bucket is much slower on cold, and the routing rule the router
learns is "bucketed -> hot". This re-times a sample of bucketed queries on the cold tier with
three bucket expressions that give the same answer, and on the hot tier as a reference:

    as_written  time_bucket(INTERVAL 'w', time)                       time is TIMESTAMPTZ (ICU, tz-aware)
    naive_ts    time_bucket(INTERVAL 'w', make_timestamp(epoch_us(time)))   plain TIMESTAMP, no tz logic
    epoch_int   to_timestamp((epoch(time)::BIGINT // w) * w)          integer arithmetic

All bucket widths divide one day, and DuckDB's default origin (2000-01-03 00:00 UTC) is a whole
number of days after the epoch, so the three forms put every row in the same bucket. Answers
are checked with the harness fingerprint (timestamps compared as naive UTC).

    python -m rqr.bucket_test --per-shape 20

Writes out/bucket_test.md, out/bucket_test.json (per query) and out/bucket_test_summary.json.
Labels are not touched.
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import timezone

import numpy as np
import pandas as pd

from rqr.common import OUT, PG_DSN, TIMEOUT_S, open_cold
from rqr.data import load_dataset, routable
from rqr.evaluate import md
from rqr.harness import DuckTier, PostgresTier, Timeout, fingerprint, fingerprints_match, measure
from rqr.querygen import BUCKETS

WIDTH_S = dict(BUCKETS)
WIDTH_TXT = {s: t for t, s in BUCKETS}
# the original form, or querygen.duck_bucket's form once the pools were rewritten
_BUCKET = re.compile(r"time_bucket\(INTERVAL '(?P<txt>[^']+)', time\)"
                     r"|to_timestamp\(\(epoch_us\(time\) // \d+\) \* (?P<sec>\d+)\)")
VARIANTS = {
    "as_written": lambda w: f"time_bucket(INTERVAL '{w}', time)",
    "naive_ts": lambda w: f"time_bucket(INTERVAL '{w}', make_timestamp(epoch_us(time)))",
    "epoch_int": lambda w: f"to_timestamp((CAST(epoch(time) AS BIGINT) // {WIDTH_S[w]}) * {WIDTH_S[w]})",
}


def rewrite(sql: str, variant: str) -> str:
    def sub(m):
        w = m.group("txt") or WIDTH_TXT[int(m.group("sec"))]
        return VARIANTS[variant](w)
    out, n = _BUCKET.subn(sub, sql)
    assert n == 1, f"expected one bucket expression, found {n}: {sql[:120]}"
    return out


def naive_fp(rows) -> str:
    """Fingerprint with every timestamp as naive UTC, so TIMESTAMP and TIMESTAMPTZ buckets compare."""
    def norm(v):
        if hasattr(v, "tzinfo") and getattr(v, "tzinfo", None) is not None:
            return v.astimezone(timezone.utc).replace(tzinfo=None)
        return v
    return fingerprint([tuple(norm(v) for v in r) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-shape", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = load_dataset("tsbs", pools=("main",))
    R = routable(df[df.has_time_bucket == 1])
    sample = pd.concat([g.sample(min(a.per_shape, len(g)), random_state=a.seed)
                        for _, g in R.groupby("shape_id")])
    print(f"{len(sample)} bucketed routable queries: {dict(sample.shape_id.value_counts())}", flush=True)

    con = open_cold()
    cold, hot = DuckTier(con, TIMEOUT_S), PostgresTier(PG_DSN, TIMEOUT_S)
    rows = []
    for i, r in enumerate(sample.itertuples()):
        rec = dict(qid=r.qid, shape_id=r.shape_id, label_hot=r.y_hot, label_cold=r.y_cold)
        ref = None
        for v in VARIANTS:
            sql = rewrite(r.sql_duck, v)
            m = measure(cold, r.qid, sql, v, TIMEOUT_S)
            rec[f"cold_{v}"] = m.latency_ms
            rec[f"status_{v}"] = m.status
            fp = None
            if m.status in ("STABLE", "HIGH_VARIANCE"):
                try:
                    fp = naive_fp(cold.run(sql))
                except Timeout:
                    pass
            if v == "as_written":
                ref = fp
            rec[f"same_answer_{v}"] = bool(fp and fingerprints_match(ref, fp))
        rec["hot"] = measure(hot, r.qid, r.sql_pg, "base", TIMEOUT_S).latency_ms
        rows.append(rec)
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(sample)}", flush=True)

    T = pd.DataFrame(rows)
    T.to_json(OUT / "bucket_test.json", orient="records", indent=1)
    best_cold = T[["cold_naive_ts", "cold_epoch_int"]].min(axis=1)

    per_shape = []
    for shape, g in T.assign(best_cold=best_cold).groupby("shape_id"):
        per_shape.append(dict(
            shape=shape, n=len(g),
            hot_ms=g.hot.median(), cold_as_written_ms=g.cold_as_written.median(),
            cold_naive_ts_ms=g.cold_naive_ts.median(), cold_epoch_int_ms=g.cold_epoch_int.median(),
            speedup_naive_ts=float((g.cold_as_written / g.cold_naive_ts).median()),
            speedup_epoch_int=float((g.cold_as_written / g.cold_epoch_int).median()),
            hot_wins_as_written=float((g.hot < g.cold_as_written).mean()),
            hot_wins_best_rewrite=float((g.hot < g.best_cold).mean())))
    P = pd.DataFrame(per_shape)

    tot = lambda c: float(c.sum())
    orc_before = np.minimum(T.hot, T.cold_as_written)
    orc_after = np.minimum(T.hot, best_cold)
    summary = dict(
        n=len(T), answers_identical=bool(T.same_answer_naive_ts.all() and T.same_answer_epoch_int.all()),
        timeouts=int((T.filter(like="status_") == "CENSORED_TIMEOUT").sum().sum()),
        drift_cold_vs_label=float((T.cold_as_written / T.label_cold).median()),
        drift_hot_vs_label=float((T.hot / T.label_hot).median()),
        always_hot_ratio_before=tot(T.hot) / tot(orc_before),
        always_hot_ratio_after=tot(T.hot) / tot(orc_after),
        hot_share_of_oracle_before=float((T.hot <= T.cold_as_written).mean()),
        hot_share_of_oracle_after=float((T.hot <= best_cold).mean()))

    out = ["# time_bucket on the cold tier: engine artifact or tier effect?\n",
           f"{summary['n']} bucketed TSBS queries (routable, main pool), re-timed now with the label harness "
           f"(warm-up + 3-8 runs, median). Every rewrite returned the same answer as the original: "
           f"**{summary['answers_identical']}**. Timeouts: {summary['timeouts']}.\n",
           f"Drift since labeling (median, now / label): cold {summary['drift_cold_vs_label']:.2f}x, "
           f"hot {summary['drift_hot_vs_label']:.2f}x.\n",
           "## Per shape (medians)\n", md(P),
           "\n## What it does to the routing decision on these queries\n",
           f"- Share of queries where hot is the faster tier: {summary['hot_share_of_oracle_before']:.0%} with the "
           f"original SQL, {summary['hot_share_of_oracle_after']:.0%} with the faster bucket expression on cold.\n"
           f"- Always-hot latency / oracle: {summary['always_hot_ratio_before']:.3f} before, "
           f"{summary['always_hot_ratio_after']:.3f} after.\n"]
    (OUT / "bucket_test.md").write_text("\n".join(out))
    (OUT / "bucket_test_summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(out))


if __name__ == "__main__":
    main()
