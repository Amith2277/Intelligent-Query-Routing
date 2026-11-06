"""Show where the router loses: the test queries with the largest regret (chosen - oracle, ms),
plus per-shape totals. Run after evaluate.py:  python -m rqr.diagnose"""
import numpy as np
import pandas as pd

from rqr.data import load_dataset, routable
from rqr.models import DualRouter


def main():
    df = load_dataset("tsbs")
    main = df[df.pool == "main"]
    tr, va, te = (main[main.split == s] for s in ("train", "val", "test"))
    print("labels:", df.attrs["label_info"])
    print("routable queries per split:", {s: len(routable(main[main.split == s])) for s in ("train", "val", "test")})
    r = DualRouter.fit(tr, va)
    r.tune_delta(routable(va))
    R = routable(te).copy()
    ph, pc = r.predict(R)
    R["pred_hot_ms"], R["pred_cold_ms"] = np.exp(ph), np.exp(pc)
    R["to_hot"] = r.to_hot(R)
    R["chosen"] = np.where(R.to_hot, R.y_hot, R.y_cold)
    R["regret_ms"] = R.chosen - np.minimum(R.y_hot, R.y_cold)
    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    print(f"\ndelta={r.delta}; total regret {R.regret_ms.sum():.0f} ms over {len(R)} queries\n")
    print(R.sort_values("regret_ms", ascending=False)[["shape_id", "y_hot", "y_cold", "pred_hot_ms", "pred_cold_ms",
          "to_hot", "regret_ms", "time_range_span_hours", "entities_filtered", "limit_clause_value"]].head(12).round(1).to_string())
    print("\nper shape (ms):")
    g = R.groupby("shape_id").agg(n=("qid", "size"), hot=("y_hot", "sum"), cold=("y_cold", "sum"), chosen=("chosen", "sum"),
                                 oracle=("regret_ms", lambda x: 0), regret=("regret_ms", "sum"), hot_share=("to_hot", "mean"))
    print(g.drop(columns="oracle").round(1).to_string())
    print("\nslowest cold labels overall:")
    print(df.sort_values("y_cold", ascending=False)[["shape_id", "y_hot", "y_cold", "limit_clause_value", "projected_columns_count"]].head(8).to_string())

    print("\nmeasured index effect (hot latency with / without, matching queries):")
    rows = []
    for c in ("C1", "C2", "C3"):
        col = f"y_hot_{c}"
        if col not in df:
            continue
        m = df[df[col].notna() & df.y_hot.notna()]
        if len(m) == 0:
            continue
        ratio = m[col] / m.y_hot
        for shape, g in m.assign(ratio=ratio).groupby("shape_id"):
            rows.append(dict(index=c, shape=shape, n=len(g), median_ratio=g.ratio.median(),
                             base_ms=g.y_hot.median(), with_ms=g[col].median()))
    print(pd.DataFrame(rows).round(3).to_string() if rows else "no with-index labels")


if __name__ == "__main__":
    main()
