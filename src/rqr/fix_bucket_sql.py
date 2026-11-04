"""One-off migration: rewrite the DuckDB bucket expression in existing pools to querygen.duck_bucket.

Pools built before that change hold time_bucket(INTERVAL 'w', col) in sql_duck, which is slow on
TIMESTAMPTZ for engine reasons (out/bucket_test.md). Only sql_duck changes; qid, features, split and
sql_pg stay as they are, so hot labels and every non-bucketed label remain valid.

    python -m rqr.fix_bucket_sql            # rewrites out/pools/*.jsonl in place

Writes out/bucketfix_qids.json: dataset -> qids whose sql_duck changed (their cold labels are stale).
Idempotent: a second run finds nothing to rewrite.
"""
from __future__ import annotations

import json
import re

from rqr.common import OUT, POOLS
from rqr.querygen import BUCKETS, duck_bucket
from rqr.querygen_other import L_BUCKETS

WIDTH_S = dict(BUCKETS) | dict(L_BUCKETS)
_OLD = re.compile(r"time_bucket\(INTERVAL '([^']+)', ([A-Za-z_][\w.]*)\)")


def main():
    changed: dict[str, list[str]] = {}
    for p in sorted(POOLS.glob("*.jsonl")):
        dataset = p.stem.split("_")[0]
        lines, n = [], 0
        for line in p.read_text().splitlines():
            r = json.loads(line)
            new, k = _OLD.subn(lambda m: duck_bucket(WIDTH_S[m.group(1)], m.group(2)), r["sql_duck"])
            if k:
                assert k == 1, r["qid"]
                r["sql_duck"] = new
                changed.setdefault(dataset, []).append(r["qid"])
                n += 1
            lines.append(json.dumps(r))
        p.write_text("\n".join(lines) + "\n")
        print(f"{p.name}: {n} of {len(lines)} rewritten")
    prev = json.loads((OUT / "bucketfix_qids.json").read_text()) if (OUT / "bucketfix_qids.json").exists() else {}
    for ds, q in changed.items():
        prev[ds] = sorted(set(prev.get(ds, [])) | set(q))
    (OUT / "bucketfix_qids.json").write_text(json.dumps(prev, indent=1))
    print({ds: len(q) for ds, q in prev.items()})


if __name__ == "__main__":
    main()
