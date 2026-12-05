"""Local dashboard: a results view of out/*.json and a live query-routing demo.

    python -m rqr.dashboard                 # http://127.0.0.1:8765
    python -m rqr.dashboard --port 9000 --no-exec

Results view: reads the result files the pipeline already wrote (results.json, robustness.json,
drift_results.json, write_amp.json, ...). Nothing is recomputed; a missing file hides its section.

Query demo (TSBS, London, TPC-H): each dataset has its own router, trained on that dataset's
labels only (DualRouter.fit on its fixed train/val split, seed 42, delta tuned on val, the same
way as seed 0 of `rqr.evaluate`; for London and TPC-H this is the "in-domain router" of the
transfer experiment) and cached in out/_dashboard/. For a pasted SELECT it shows the 19 features, the eligibility rule, the
point-lookup bypass, both predicted latencies, the decision and the features that drove it.
If the query is in the labelled pool, the measured labels are shown too. "Run on both tiers"
times the query on PostgreSQL and DuckDB with the labelling harness (read-only session,
10 s cap); --no-exec turns that off.

Only plain SELECT statements are accepted. The server listens on 127.0.0.1 only. Standard
library HTTP server, no new dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import threading
import time
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import numpy as np

from rqr.common import OUT, PG_DSN, POOLS
from rqr.features import FEATURE_NAMES, extract_features
from rqr.models import is_point_lookup

STATIC = Path(__file__).parent / "dashboard_static"
CACHE_DIR = OUT / "_dashboard"
EXEC_TIMEOUT_S = 10.0
MAX_BODY = 100_000
DEFAULT_DATASET = "tsbs"
# dataset -> label shown, entity column, tables a demo query may read, partitioned (fact) table and its time column
DEMO = {
    "tsbs":   dict(title="TSBS (server metrics)", entity="hostname", tables={"cpu", "tags"}, fact=("cpu", "time")),
    "london": dict(title="London (smart meters)", entity="meter_id", tables={"meter", "meter_info"}, fact=("meter", "ts")),
    "tpch":   dict(title="TPC-H (orders)", entity="customer key", fact=None,
                   tables={"orders", "lineitem", "customer", "nation", "region", "part", "partsupp", "supplier"}),
}

ROUTER = "router (dual LightGBM)"
BYPASS = "router + point-lookup bypass"
STATIC_RULE = "static recency rule"

FEATURE_HELP = {
    "time_range_span_hours": "Length of the time window, in hours",
    "window_end_age_hours": "How long before 'now' the window ends, in hours",
    "has_time_filter": "The WHERE clause bounds time",
    "has_aggregation": "Uses an aggregate (avg, max, count, ...)",
    "num_aggregates": "Number of aggregate calls",
    "has_group_by": "Has GROUP BY",
    "num_group_keys": "Number of GROUP BY keys",
    "has_time_bucket": "Buckets time (time_bucket / date_trunc)",
    "has_entity_filter": "Filters on the entity column (host, meter or customer)",
    "entities_filtered": "Number of entities filtered",
    "projected_columns_count": "Columns in the SELECT list",
    "num_joins": "Number of joins",
    "has_order_by": "Has ORDER BY",
    "has_limit": "Has LIMIT",
    "limit_clause_value": "LIMIT value (-1 when none)",
    "estimated_selectivity": "Share of the table the filters keep",
    "log_est_rows_scanned": "ln(1 + estimated rows scanned)",
    "has_supporting_index": "An advisor index supports the query",
    "extraction_fallback_used": "Window could not be read reliably",
}


# ----------------------------------------------------------------------------
# Results view: a compact, chart-ready summary of the files in out/
# ----------------------------------------------------------------------------
_PM = re.compile(r"^\s*(-?[\d.]+)\s*±\s*([\d.]+)\s*$")


def _num(v):
    """'1.167 ± 0.010' -> (1.167, 0.010); 1.2 -> (1.2, None); anything else -> (None, None)."""
    if isinstance(v, (int, float)):
        return float(v), None
    if isinstance(v, str):
        m = _PM.match(v)
        if m:
            return float(m.group(1)), float(m.group(2))
        try:
            return float(v), None
        except ValueError:
            pass
    return None, None


def _read(out: Path, name: str):
    p = out / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _kind(policy: str) -> str:
    if policy.startswith("router"):
        return "router"
    if policy == "oracle":
        return "oracle"
    if any(k in policy for k in ("classifier", "NN", "bandit", "ridge")):
        return "learned"
    return "rule"


def load_results(out: Path = OUT) -> dict:
    """Everything the results view draws. Sections whose source file is missing are left out."""
    res: dict = {"sources": {}}
    for name in ("results.json", "robustness.json", "drift_results.json", "write_amp.json", "rule_baseline.json",
                 "cold_delay_calibrated.json", "compression_results.json", "router_variant.json"):
        p = out / name
        if p.exists():
            res["sources"][name] = time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))

    R = _read(out, "results.json")
    if R and "steady" in R:
        st = R["steady"]
        boot = st.get("bootstrap", {})
        rows = []
        for r in st.get("table", []):
            mean, sd = _num(r.get("latency_ratio"))
            if mean is None:
                continue
            b = boot.get(r["policy"], {})
            rows.append(dict(policy=r["policy"], kind=_kind(r["policy"]), ratio=mean, sd=sd or 0.0,
                             acc_band10=_num(r.get("acc_band10"))[0], p95_ms=_num(r.get("p95_ms"))[0],
                             vs_router=b.get("verdict"), diff=b.get("diff"), lo=b.get("lo"), hi=b.get("hi")))
        res["steady"] = dict(rows=rows, n_test=st.get("n_test"), qerror=st.get("qerror"))
        oc = st.get("overhead_charged") or []
        bc = st.get("bootstrap_charged", {})
        res["overhead_charged"] = [dict(policy=r["policy"], kind=_kind(r["policy"]), overhead=r.get("overhead"),
                                        median_oh_ms=r.get("median_oh_ms"), ratio_free=r.get("ratio_free"),
                                        ratio_charged=r.get("ratio_charged"),
                                        vs_router=(bc.get(r["policy"]) or {}).get("verdict"))
                                   for r in oc]
    if R:
        if "overhead" in R:
            res["overhead"] = R["overhead"]
        if "loso" in R:
            res["loso"] = R["loso"]
        if "london_entity_holdout" in R:
            res["london_entity_holdout"] = R["london_entity_holdout"]

    B = _read(out, "robustness.json")
    if B:
        sv = B.get("split_variation", {})
        ratios = sv.get("ratios", {})
        res["splits"] = [dict(policy=r["policy"], kind=_kind(r["policy"]), mean=r.get("mean"), sd=r.get("sd"),
                              min=r.get("min"), max=r.get("max"), router_wtl=r.get("router W/T/L"),
                              values=ratios.get(r["policy"], []))
                         for r in sv.get("table", [])]
        res["transfer"] = {k: (B.get(f"transfer_{k}") or {}).get("table", []) for k in ("tpch", "london")}
        res["out_of_range"] = (B.get("out_of_range") or {}).get("table", [])

    D = _read(out, "drift_results.json")
    if D:
        lam = min(r["lam"] for r in D)
        res["drift"] = dict(lam=lam, rows=[r for r in D if r["lam"] == lam and "advisor" not in r["system"]],
                            indexes_created=sorted({str(r.get("final_indexes")) for r in D
                                                    if "advisor" in r["system"]}))

    W = _read(out, "write_amp.json")
    if W:
        res["write_amp"] = dict(slowdown_pct=W.get("slowdown_pct_raw") or W.get("slowdown_pct"),
                                ci95=W.get("slowdown_ci95"), wal_extra_pct=W.get("wal_extra_pct_median"),
                                index_bytes=W.get("index_bytes"), reps=(W.get("method") or {}).get("reps"))

    RB = _read(out, "rule_baseline.json")
    if RB:
        res["rules"] = dict(fixed=(RB.get("fixed") or {}).get("table", []),
                            wtl=(RB.get("split_variation") or {}).get("wtl", []))
        _add_point_rules(res, RB)

    CD = _read(out, "cold_delay_calibrated.json")
    if CD:
        res["object_storage"] = CD.get("splits", [])

    CP = _read(out, "compression_results.json")
    if CP:
        res["compression"] = CP.get("splits", [])

    V = _read(out, "router_variant.json")
    if V:
        res["variant"] = V

    res["headline"] = _headline(res)
    return res


def _add_point_rules(res: dict, RB: dict) -> None:
    """The model-free point rules live in rule_baseline.json, not results.json. They are deterministic,
    so their seed-0 ratio is the mean; add them to the steady and charged views with their own
    bootstrap verdict against the router ('rule better' is reported as 'router worse')."""
    flip = {"rule better": "router worse", "router better": "router better"}
    verdict = {(b["rule"], b["overhead"]): flip.get(b["verdict"], b["verdict"])
               for b in (RB.get("fixed") or {}).get("bootstrap", []) if b.get("learned") == ROUTER}
    for r in (RB.get("fixed") or {}).get("table", []):
        if not r["policy"].startswith("point"):
            continue
        if "steady" in res and r.get("ratio_free") is not None:
            res["steady"]["rows"].append(dict(policy=r["policy"], kind="rule", ratio=r["ratio_free"], sd=0.0,
                                              acc_band10=None, p95_ms=None, vs_router=verdict.get((r["policy"], "free")),
                                              diff=None, lo=None, hi=None, source="rule_baseline.json"))
        if "overhead_charged" in res and r.get("ratio_charged") is not None:
            res["overhead_charged"].append(dict(policy=r["policy"], kind="rule", overhead="text check",
                                                median_oh_ms=r.get("median_oh_ms"), ratio_free=r.get("ratio_free"),
                                                ratio_charged=r["ratio_charged"],
                                                vs_router=verdict.get((r["policy"], "charged"))))


def _headline(res: dict) -> dict:
    h = {}
    by = {r["policy"]: r for r in res.get("steady", {}).get("rows", [])}
    for key, pol in (("router", ROUTER), ("bypass", BYPASS), ("static", STATIC_RULE)):
        if pol in by:
            h[key] = by[pol]["ratio"]
    strong = [r for r in by.values() if r["kind"] in ("rule", "learned") and r["policy"] != STATIC_RULE]
    if strong:
        best = min(strong, key=lambda r: r["ratio"])
        h["best_baseline"] = dict(policy=best["policy"], ratio=best["ratio"])
    sp = {r["policy"]: r for r in res.get("splits", [])}
    if ROUTER in sp:
        h["router_splits"] = dict(mean=sp[ROUTER]["mean"], sd=sp[ROUTER]["sd"])
    d = res.get("drift", {}).get("rows", [])
    rise = {}
    for r in d:
        if r.get("ratio_steady"):
            rise[r["system"]] = r["ratio_incident_burst"] / r["ratio_steady"] - 1
    if "router frozen" in rise and "static recency" in rise:
        h["drift_rise"] = dict(router=rise["router frozen"], static=rise["static recency"])
    oh = res.get("overhead", {}).get("uncached_ms")
    if oh:
        h["overhead_p50_ms"] = oh.get("p50")
    if "steady" in res:
        h["n_test"] = res["steady"].get("n_test")
    return h


# ----------------------------------------------------------------------------
# Query demo
# ----------------------------------------------------------------------------
class QueryRejected(ValueError):
    """The text is not a single plain SELECT."""


def check_select(sql: str) -> str:
    """Return the SQL stripped of a trailing ';' if it is exactly one SELECT; raise QueryRejected otherwise."""
    import sqlglot
    from sqlglot import exp
    s = (sql or "").strip()
    if not s:
        raise QueryRejected("Enter a SELECT query.")
    if len(s) > 20_000:
        raise QueryRejected("The query is too long (over 20,000 characters).")
    try:
        stmts = [t for t in sqlglot.parse(s, read="postgres") if t is not None]
    except Exception as e:  # sqlglot raises several error types
        raise QueryRejected(f"Could not parse the query: {str(e).splitlines()[0][:200]}") from e
    if len(stmts) != 1:
        raise QueryRejected("Only one statement at a time.")
    if not isinstance(stmts[0], exp.Select) or stmts[0].find(exp.With) is not None:
        raise QueryRejected("Only plain SELECT queries can be routed (no WITH, UNION, DDL or DML).")
    bad = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command, exp.Into)
    if any(True for _ in stmts[0].find_all(*bad)):
        raise QueryRejected("Only read-only SELECT queries are allowed.")
    return s.rstrip().rstrip(";").rstrip()


def _norm(sql: str) -> str:
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).strip().lower()


def check_tables(sql: str, dataset: str) -> None:
    """The query must read this dataset's tables and nothing else (no catalogs, no other dataset)."""
    import sqlglot
    from sqlglot import exp
    ast = sqlglot.parse_one(sql, read="postgres")
    allowed, title = DEMO[dataset]["tables"], DEMO[dataset]["title"]
    used = list(ast.find_all(exp.Table))
    if not used:
        raise QueryRejected(f"The query reads no table. {title} has: {', '.join(sorted(allowed))}.")
    for t in used:
        name = ".".join(x for x in (t.db, t.name) if x).lower()
        if name.removeprefix("public.") not in allowed:
            raise QueryRejected(f"Table '{name}' is not part of {title}. Its tables are: {', '.join(sorted(allowed))}. "
                                "Switch the dataset above if the query belongs to another one.")


def duck_sql(sql_pg: str, lo, hi) -> str:
    """DuckDB text for a PostgreSQL query: transpiled by sqlglot, plus the hive partition filter on `dt`
    that the query generator adds (without it DuckDB reads every partition)."""
    import sqlglot
    from sqlglot import exp
    ast = sqlglot.parse_one(sql_pg, read="postgres")
    tables = {t.name.lower(): (t.alias or t.name) for t in ast.find_all(exp.Table)}
    fact = next((d["fact"][0] for d in DEMO.values() if d["fact"] and d["fact"][0] in tables), None)
    if fact and lo is not None and hi is not None and ast.args.get("where") is not None:
        col = f"{tables[fact]}.dt" if tables[fact] != fact else "dt"
        cond = sqlglot.parse_one(f"{col} BETWEEN DATE '{lo:%Y-%m-%d}' AND DATE '{hi:%Y-%m-%d}'", read="duckdb")
        ast.set("where", exp.Where(this=exp.and_(ast.args["where"].this, cond)))
    return ast.sql(dialect="duckdb")


def _fingerprint_key(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        st = p.stat() if p.exists() else None
        h.update(f"{p.name}:{st.st_size if st else 0}:{int(st.st_mtime) if st else 0};".encode())
    return h.hexdigest()[:16]


class RouterService:
    """Trains (or loads) one dataset's seed-0 router and answers route / execute requests."""

    _lock = threading.Lock()   # shared by all datasets: two timed runs must never overlap

    def __init__(self, allow_exec: bool = True, log=print, router=None, ctx=None, df=None,
                 dataset: str = DEFAULT_DATASET):
        from rqr.common import get_context
        from rqr.data import load_dataset, routable
        from rqr.evaluate import frames
        from rqr.models import DualRouter, default_variant

        self.allow_exec = allow_exec
        self.dataset = dataset
        self.ctx = ctx or get_context(dataset, verify=False)
        self.df = df if df is not None else load_dataset(dataset, pools=("main", "burst", "recov") if dataset == "tsbs"
                                                         else ("main",))
        train, val, test = frames(self.df)
        self.variant = default_variant()
        if router is None:
            router = self._load_or_train(DualRouter, train, val, routable, log)
        self.router = router
        self.names = list(self.router.hot.feature_name())
        main = self.df[self.df.pool == "main"] if "pool" in self.df else self.df
        self.by_sql = {_norm(s): r for s, r in zip(main.sql_pg, main.to_dict("records"))}
        self._hot = self._cold = None

    # -- model -------------------------------------------------------------
    def _load_or_train(self, DualRouter, train, val, routable, log):
        import joblib
        key = _fingerprint_key([OUT / f"labels_{self.dataset}.jsonl", POOLS / f"{self.dataset}_main.jsonl",
                                OUT / "router_variant.json"]) + f"-{self.variant}"
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache = CACHE_DIR / f"router_{self.dataset}.joblib"
        if cache.exists():
            try:
                saved = joblib.load(cache)
                if saved.get("key") == key:
                    log(f"[dashboard] loaded the cached router ({cache})")
                    return saved["router"]
            except Exception as e:
                log(f"[dashboard] cache unreadable ({e!r}); retraining")
        log(f"[dashboard] training the {self.dataset} router (variant {self.variant}, seed 42) ...")
        t0 = time.time()
        r = DualRouter.fit(train, val, seed=42)
        r.tune_delta(routable(val))
        joblib.dump({"key": key, "router": r}, cache)
        log(f"[dashboard] trained in {time.time() - t0:.1f} s, delta {r.delta:+.2f}; cached to {cache}")
        return r

    def info(self) -> dict:
        main = self.df[self.df.pool == "main"] if "pool" in self.df else self.df
        return dict(dataset=self.dataset, title=DEMO[self.dataset]["title"], entity=DEMO[self.dataset]["entity"],
                    tables=sorted(DEMO[self.dataset]["tables"]), test_score=self.test_score(), variant=self.variant, delta=float(self.router.delta),
                    exec_enabled=self.allow_exec, n_pool=int(len(main)),
                    data_start=self.ctx.data_start.isoformat(), simulated_now=self.ctx.simulated_now.isoformat(),
                    hot_min_time=self.ctx.hot_min_time.isoformat() if self.ctx.hot_min_time else None,
                    total_hosts=self.ctx.total_entities, rows=self.ctx.table_rows)

    def test_score(self) -> dict | None:
        """This router on its own test split: total chosen latency over the oracle, next to the static rule."""
        from rqr.data import routable
        from rqr.models import b_static_recency, route_metrics
        R = routable(self.df[(self.df.pool == "main") & (self.df.split == "test")])
        if not len(R):
            return None
        return dict(n=int(len(R)), router=route_metrics(R, self.router.to_hot(R))["latency_ratio"],
                    static=route_metrics(R, b_static_recency(R))["latency_ratio"],
                    hot_faster=float((R.y_hot < R.y_cold).mean()))

    def examples(self, per_shape: int = 3) -> list[dict]:
        """Test-split queries with labels on both tiers (the router never trained on them), plus two
        ineligible ones, so every path of the decision can be shown."""
        from rqr.data import routable
        main = self.df[self.df.pool == "main"]
        test = main[main.split == "test"]
        R = routable(test).sort_values("qid")
        out = []
        for shape, g in R.groupby("shape_id", sort=True):
            g = g.assign(gap=(np.log(g.y_hot) - np.log(g.y_cold)).abs()).sort_values("gap", ascending=False)
            for _, r in g.head(per_shape).iterrows():
                out.append(dict(qid=r.qid, shape=shape, sql=r.sql_pg, label=f"{shape}: {r.qid}",
                                faster="hot" if r.y_hot < r.y_cold else "cold"))
        # where hot nearly always wins (London, TPC-H) the picks above can miss the cold-faster side entirely
        if sum(e["faster"] == "cold" for e in out) < 2:
            have = {e["qid"] for e in out}
            cold = R[(R.y_cold < R.y_hot) & ~R.qid.isin(have)]
            cold = cold.assign(gap=cold.y_hot / cold.y_cold).sort_values("gap", ascending=False)
            for _, r in cold.head(3).iterrows():
                out.append(dict(qid=r.qid, shape=r.shape_id, sql=r.sql_pg, label=f"{r.shape_id}: {r.qid}",
                                faster="cold"))
        inel = test[~test.eligible.astype(bool)].sort_values("qid").head(2)
        for _, r in inel.iterrows():
            out.append(dict(qid=r.qid, shape=r.shape_id, sql=r.sql_pg, label=f"ineligible ({r.shape_id}): {r.qid}",
                            faster=None))
        return out

    # -- routing -----------------------------------------------------------
    def route(self, sql: str, has_index: bool = False) -> dict:
        sql = check_select(sql)
        check_tables(sql, self.dataset)
        t0 = time.perf_counter()
        bypass = is_point_lookup(sql)
        t_text = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        try:
            f = extract_features(sql, self.ctx, "postgres", has_supporting_index=int(has_index))
        except Exception as e:
            raise QueryRejected(f"Feature extraction failed: {e!r}"[:300]) from e
        lo, hi = f.pop("_lower_bound"), f.pop("_upper_bound")
        x = np.array([[float(f[k]) for k in self.names]])
        ln_hot = float(self.router.hot.predict(x, num_threads=1)[0])
        ln_cold = float(self.router.cold.predict(x, num_threads=1)[0])
        t_model = (time.perf_counter() - t1) * 1000

        hot_min = self.ctx.hot_min_time
        checks = [
            dict(name="Has a time filter", ok=bool(f["has_time_filter"]),
                 detail="the WHERE clause bounds the time column" if f["has_time_filter"] else
                 "no bound on time: the query may need data older than the hot tier holds"),
            dict(name="Window was read reliably", ok=not f["extraction_fallback_used"],
                 detail="no CTE, subquery or unreadable predicate" if not f["extraction_fallback_used"] else
                 "fallback used: the window may be wrong"),
            dict(name="Window starts inside the hot tier", ok=bool(hot_min is not None and lo >= hot_min),
                 detail=f"window starts {lo:%Y-%m-%d %H:%M}; hot tier holds data from {hot_min:%Y-%m-%d %H:%M}"
                 if hot_min else "hot tier bounds unknown"),
        ]
        eligible = all(c["ok"] for c in checks)
        router_hot = ln_hot < ln_cold - self.router.delta
        if not eligible:
            tier, reason, path = "cold", "Ineligible: only the cold tier holds all the data this query may need.", "rule"
        elif bypass:
            tier, reason, path = "hot", ("Point lookup (no aggregate, no GROUP BY): sent to the hot tier by the "
                                         "text check, before any parsing or prediction."), "bypass"
        else:
            tier = "hot" if router_hot else "cold"
            reason = (f"The router predicts {math.exp(ln_hot):.1f} ms on hot and {math.exp(ln_cold):.1f} ms on cold"
                      f"{'' if abs(self.router.delta) < 1e-9 else f' (margin {self.router.delta:+.1f} in ln ms)'}.")
            path = "router"
        decision_ms = t_text if (eligible and bypass) else t_text + t_model

        res = dict(
            sql=sql, tier=tier, path=path, reason=reason, eligible=eligible, checks=checks, bypass=bypass,
            router_tier="hot" if router_hot else "cold", static_tier="hot" if eligible else "cold",
            pred_hot_ms=math.exp(ln_hot), pred_cold_ms=math.exp(ln_cold), delta=float(self.router.delta),
            decision_ms=decision_ms, timing=dict(text_check_ms=t_text, features_and_model_ms=t_model),
            window=dict(lo=lo.isoformat(), hi=hi.isoformat()),
            features=[dict(name=k, value=float(f[k]), help=FEATURE_HELP.get(k, "")) for k in FEATURE_NAMES],
            drivers=self._drivers(x),
            duck_sql=None, measured=None,
        )
        try:
            res["duck_sql"] = duck_sql(sql, lo, hi)
        except Exception:
            res["duck_sql"] = None
        rec = self.by_sql.get(_norm(sql))
        if rec is not None:
            res["duck_sql"] = rec.get("sql_duck") or res["duck_sql"]
            yh, yc = rec.get("y_hot"), rec.get("y_cold")
            ok = lambda v: v is not None and not (isinstance(v, float) and math.isnan(v))
            res["measured"] = dict(qid=rec["qid"], shape=rec.get("shape_id"), split=rec.get("split"),
                                   hot_ms=float(yh) if ok(yh) else None, cold_ms=float(yc) if ok(yc) else None)
            if ok(yh) and ok(yc):
                best = "hot" if yh <= yc else "cold"
                chosen = float(yh) if tier == "hot" else float(yc)
                res["measured"].update(best=best, correct=tier == best, ratio=chosen / min(float(yh), float(yc)))
        return res

    def _drivers(self, x, k: int = 6) -> list[dict]:
        """Per-feature contributions (LightGBM SHAP values, ln ms) to predicted hot minus cold latency.
        Negative pushes towards hot. Only the tree part is explained; a ridge base, if any, is left out."""
        try:
            ch = self.router.hot.booster.predict(x, pred_contrib=True)[0][:-1]
            cc = self.router.cold.booster.predict(x, pred_contrib=True)[0][:-1]
        except Exception:
            return []
        d = ch - cc
        order = np.argsort(-np.abs(d))[:k]
        return [dict(name=self.names[i], value=float(x[0, i]), push=float(d[i]),
                     towards="hot" if d[i] < 0 else "cold") for i in order if abs(d[i]) > 1e-6]

    # -- execution ---------------------------------------------------------
    def _tiers(self):
        from rqr.common import open_cold
        from rqr.harness import DuckTier, PostgresTier
        if self._hot is None:
            hot = PostgresTier(PG_DSN, timeout_s=EXEC_TIMEOUT_S)
            with hot.conn.cursor() as c:
                c.execute("SET default_transaction_read_only = on")
            self._hot = hot
        if self._cold is None:
            self._cold = DuckTier(open_cold(), timeout_s=EXEC_TIMEOUT_S)
        return self._hot, self._cold

    def execute(self, sql: str, has_index: bool = False) -> dict:
        if not self.allow_exec:
            raise QueryRejected("Running queries is turned off (--no-exec).")
        r = self.route(sql, has_index)
        if not r["eligible"]:
            raise QueryRejected("This query is ineligible: the hot tier does not hold all the data it may need, "
                                "so only the cold tier can answer it. Nothing to compare.")
        from rqr.harness import fingerprints_match, measure
        with self._lock:
            try:
                hot, cold = self._tiers()
            except Exception as e:
                self._hot = self._cold = None
                raise QueryRejected(f"Could not connect to the tiers: {str(e).splitlines()[0][:200]}") from e
            out = {}
            for name, tier, text in (("hot", hot, r["sql"]), ("cold", cold, r["duck_sql"] or r["sql"])):
                m = measure(tier, "dashboard", text, timeout_s=EXEC_TIMEOUT_S)
                if m.status == "FAILED" and name == "hot":
                    self._hot = None   # a broken connection is reopened next time
                try:
                    rows = tier.run(text) if m.status in ("STABLE", "HIGH_VARIANCE") else []
                except Exception:
                    rows = []
                out[name] = dict(status=m.status, ms=m.latency_ms, runs=m.warm_ms, error=m.error, sql=text,
                                 n_rows=len(rows), preview=[[_cell(v) for v in row] for row in rows[:5]],
                                 fingerprint=m.fingerprint)
        h, c = out["hot"], out["cold"]
        res = dict(hot=h, cold=c, decision=r["tier"])
        if h["ms"] is not None and c["ms"] is not None and h["status"] != "FAILED" and c["status"] != "FAILED":
            best = "hot" if h["ms"] <= c["ms"] else "cold"
            chosen = h["ms"] if r["tier"] == "hot" else c["ms"]
            res.update(best=best, correct=r["tier"] == best, ratio=chosen / min(h["ms"], c["ms"]),
                       same_result=fingerprints_match(h["fingerprint"], c["fingerprint"]))
        for t in (h, c):
            t.pop("fingerprint", None)
        return res


def _cell(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, float):
        return round(v, 4) if math.isfinite(v) else str(v)
    return str(v)


# ----------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, timedelta):
        return o.total_seconds()
    return str(o)


def _clean(o):
    """NaN / inf -> None, so the browser's JSON.parse accepts the payload."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def make_handler(results_fn, service_fn):
    """results_fn() -> dict; service_fn(dataset) -> RouterService or raises (still loading / failed)."""

    class Handler(BaseHTTPRequestHandler):
        server_version = "rqr-dashboard"

        def log_message(self, fmt, *args):   # quiet: one line per API call is enough
            if self.path.startswith("/api/"):
                print(f"[dashboard] {self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(_clean(obj), default=_json_default).encode(), "application/json")

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/results":
                return self._json(200, results_fn())
            if path in ("/api/status", "/api/examples"):
                dataset = parse_qs(query).get("dataset", [DEFAULT_DATASET])[0]
                if dataset not in DEMO:
                    return self._json(400, dict(error="unknown dataset"))
                try:
                    svc = service_fn(dataset)
                except Exception as e:
                    return self._json(503, dict(ready=False, error=str(e)))
                if path == "/api/status":
                    return self._json(200, dict(ready=True, **svc.info()))
                return self._json(200, svc.examples())
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            if path not in ("/api/route", "/api/execute"):
                return self._send(404, b"not found", "text/plain")
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                return self._json(415, dict(error="send JSON"))
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._json(413, dict(error="request body missing or too large"))
            try:
                body = json.loads(self.rfile.read(n))
                sql, has_index = str(body.get("sql", "")), bool(body.get("has_index", False))
                dataset = str(body.get("dataset", DEFAULT_DATASET))
            except (ValueError, AttributeError):
                return self._json(400, dict(error="bad JSON"))
            if dataset not in DEMO:
                return self._json(400, dict(error="unknown dataset"))
            try:
                svc = service_fn(dataset)
            except Exception as e:
                return self._json(503, dict(error=f"The router is not ready: {e}"))
            try:
                fn = svc.route if path == "/api/route" else svc.execute
                return self._json(200, fn(sql, has_index))
            except QueryRejected as e:
                return self._json(400, dict(error=str(e)))
            except Exception as e:
                return self._json(500, dict(error=f"{type(e).__name__}: {str(e)[:300]}"))

    return Handler


class _Lazy:
    """Builds the RouterService in the background so the results view is up at once."""

    def __init__(self, factory):
        self._svc, self._err = None, None
        self._done = threading.Event()

        def run():
            try:
                self._svc = factory()
            except Exception as e:
                self._err = e
                print(f"[dashboard] query demo unavailable: {e!r}", flush=True)
            finally:
                self._done.set()
        threading.Thread(target=run, daemon=True).start()

    def __call__(self):
        if not self._done.is_set():
            raise RuntimeError("still loading the labels and the router")
        if self._err is not None:
            raise RuntimeError(f"query demo unavailable: {self._err}")
        return self._svc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-exec", action="store_true", help="do not offer running queries on the tiers")
    a = ap.parse_args(argv)
    services = {ds: _Lazy(lambda ds=ds: RouterService(allow_exec=not a.no_exec, dataset=ds)) for ds in DEMO}

    def service(dataset):
        return services[dataset]()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(load_results, service))
    print(f"[dashboard] http://127.0.0.1:{a.port}  (Ctrl+C stops it)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
