"""Index advisor + incident-drift replay by lookup (spec Section 8).

    python -m rqr.drift --seeds 3 --lam 2000 10000

No queries are executed: each routed query's latency is its measured label for the chosen
tier and the index state at that moment. Concurrency is not modelled (state this limitation).

Cost model (the one assumption): an index costs `lam * write_slowdown_pct` milliseconds of
query time per advisor cycle. `lam` is the exchange rate between ingest capacity and query
latency; results are reported for two values so the conclusion does not hinge on one guess.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

import numpy as np
import pandas as pd

from rqr.candidates import CANDIDATES, matching
from rqr.common import OUT, get_context
from rqr.data import load_dataset, routable, X_of
from rqr.evaluate import md
from rqr.models import DualRouter, tier_xy, train_tier, MONO_HOT, MONO_COLD
from rqr.scheduler import DEFAULT_TIMELINE, stream

CYCLE = 500                      # queries of simulated time per advisor cycle
QPS = 2.0                        # assumed query rate used to turn index build seconds into cycles
HALF_LIFE_CYCLES = 2.0
MAX_ACTIVE = 3
CREATE_RATIO, STREAK = 1.2, 3
EPSILON = 0.05
BUFFER_REPEAT = 3                # weight of observed (online) samples relative to base training rows


def load_costs() -> tuple[dict, dict, bool]:
    p = OUT / "write_amp.json"
    wa = json.loads(p.read_text()) if p.exists() else {}
    slow = {c: float(wa.get("slowdown_pct", {}).get(c, 3.0)) for c in CANDIDATES}
    build = {}
    for c in CANDIDATES:
        q = OUT / f"index_build_{c}.json"
        build[c] = float(json.loads(q.read_text())["build_seconds"]) if q.exists() else 30.0
    return slow, build, bool(wa)


# ----------------------------------------------------------------------------
# the replay universe: one frame, one row per candidate query for any phase
# ----------------------------------------------------------------------------
def build_universe(df: pd.DataFrame, ctx):
    main_test = df[(df.pool == "main") & (df.split == "test")]
    pools = {"steady": main_test, "incident_burst": df[df.pool == "burst"], "recovery": df[df.pool == "recov"],
             "steady_after": main_test}
    keep = []
    for name in ("steady", "incident_burst", "recovery"):
        p = pools[name]
        ok = (~p.mismatch.eq(True)) & p.y_cold.notna() & ((~p.eligible) | p.y_hot.notna())
        keep.append(p[ok].assign(_phase_pool=name))
    S = pd.concat(keep).reset_index(drop=True)
    S["match"] = [matching(r, ctx) for r in S.to_dict("records")]
    # effective hot latency under each candidate (fall back to base when that label is missing)
    for c in CANDIDATES:
        col = f"y_hot_{c}"
        S[f"yh_{c}"] = S[col] if col in S else np.nan
    index_of = {n: S.index[S._phase_pool == ("steady" if n == "steady_after" else n)].to_numpy() for n in pools}
    return S, index_of


def eff_hot(S_row, active: set) -> float:
    """Measured hot latency with the currently ready indexes (best matching one that has a label)."""
    best = S_row["y_hot"]
    for c in S_row["match"]:
        if c in active:
            v = S_row.get(f"yh_{c}")
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                best = min(best, v) if not math.isnan(best) else v
    return best


# ----------------------------------------------------------------------------
class Advisor:
    def __init__(self, lam, joint, slow, build_s, enabled=True):
        self.lam, self.joint, self.slow, self.enabled = lam, joint, slow, enabled
        self.build_cycles = {c: max(1, math.ceil(build_s[c] / (CYCLE / QPS))) for c in CANDIDATES}
        self.decay = 0.5 ** (1.0 / HALF_LIFE_CYCLES)
        self.gain = {c: 0.0 for c in CANDIDATES}            # decayed sum of per-query gains (ms)
        self.up, self.down = {c: 0 for c in CANDIDATES}, {c: 0 for c in CANDIDATES}
        self.active, self.pending = set(), {}               # candidate -> cycle when usable
        self.log = []

    def observe(self, row, ph0, ph1, pc):
        for c in row["match"]:
            hot_gain = math.exp(ph0) - math.exp(ph1)
            if self.joint:
                g = min(math.exp(ph0), math.exp(pc)) - min(math.exp(ph1), math.exp(pc))
            else:
                g = hot_gain
            self.gain[c] += g

    def cycle_end(self, cycle_no):
        if not self.enabled:
            return
        for c in list(self.pending):
            if cycle_no >= self.pending[c]:
                self.active.add(c)
                del self.pending[c]
        for c in CANDIDATES:
            cost = self.lam * self.slow[c]
            ben = self.gain[c]
            on = c in self.active or c in self.pending
            self.up[c] = self.up[c] + 1 if (ben > CREATE_RATIO * cost and not on) else 0
            self.down[c] = self.down[c] + 1 if (ben < cost and c in self.active) else 0
            if self.up[c] >= STREAK and len(self.active) + len(self.pending) < MAX_ACTIVE:
                self.pending[c] = cycle_no + self.build_cycles[c]
                self.up[c] = 0
                self.log.append((cycle_no, "create", c, round(ben, 1), round(cost, 1)))
            if self.down[c] >= STREAK:
                self.active.discard(c)
                self.down[c] = 0
                self.log.append((cycle_no, "drop", c, round(ben, 1), round(cost, 1)))
            self.gain[c] *= self.decay


# ----------------------------------------------------------------------------
def predictions(router, S):
    X0 = X_of(S, np.zeros(len(S)))
    X1 = X_of(S, np.ones(len(S)))
    return router.hot.predict(X0), router.hot.predict(X1), router.cold.predict(X0)


def refit(base_train, obs, seed):
    """Refit both regressors on base labels + online observations (chosen tier only)."""
    Xh, yh = tier_xy(base_train, "hot")
    Xc, yc = tier_xy(base_train, "cold")
    if obs["hot"]:
        a = np.array(obs["hot"]["X"]); b = np.array(obs["hot"]["y"])
        Xh = np.vstack([Xh] + [a] * BUFFER_REPEAT); yh = np.concatenate([yh] + [b] * BUFFER_REPEAT)
    if obs["cold"]:
        a = np.array(obs["cold"]["X"]); b = np.array(obs["cold"]["y"])
        Xc = np.vstack([Xc] + [a] * BUFFER_REPEAT); yc = np.concatenate([yc] + [b] * BUFFER_REPEAT)
    h = train_tier(Xh, yh, None, None, MONO_HOT, seed, threads=2)
    c = train_tier(Xc, yc, None, None, MONO_COLD, seed, threads=2)
    return DualRouter(h, c)


def simulate(S, index_of, router0, base_train, policy, advisor_on, lam, seed, slow, build_s, timeline=DEFAULT_TIMELINE):
    """policy in {frozen, adaptive, static}. Returns per-position arrays."""
    rng = np.random.default_rng(seed)
    router = router0
    ph0, ph1, pc = predictions(router, S)
    adv = Advisor(lam, joint=(policy != "static"), slow=slow, build_s=build_s, enabled=advisor_on)
    shapes = S.shape_id.to_numpy()
    rows = S.to_dict("records")
    chosen, oracle, phase_of, tier_of = [], [], [], []
    obs = {"hot": {"X": [], "y": []}, "cold": {"X": [], "y": []}}
    cycle_no, in_cycle = 0, 0
    shape_idx = {}
    for (pos, phase, shape, ph) in stream(timeline, seed):
        key = (phase, shape)
        if key not in shape_idx:
            pool = index_of[phase]
            shape_idx[key] = pool[shapes[pool] == shape]
        cand = shape_idx[key]
        if len(cand) == 0:
            continue
        i = int(rng.choice(cand))
        r = rows[i]
        has = bool(set(r["match"]) & adv.active)
        yh = eff_hot(r, adv.active) if r["eligible"] else np.nan
        yc = r["y_cold"]
        if not r["eligible"]:
            lat, orc, tier = yc, yc, "cold"
        else:
            if policy == "static":
                to_hot = True
            else:
                to_hot = (ph1[i] if has else ph0[i]) < pc[i]
                if policy == "adaptive" and rng.random() < EPSILON:
                    to_hot = not to_hot
            lat = yh if to_hot else yc
            orc = min(yh, yc)
            tier = "hot" if to_hot else "cold"
            if policy == "adaptive":
                x = X_of(S.iloc[[i]], [1.0 if has else 0.0])[0]
                obs[tier]["X"].append(x)
                obs[tier]["y"].append(math.log(lat))
        chosen.append(lat); oracle.append(orc); phase_of.append(phase); tier_of.append(tier)
        if r["eligible"]:
            adv.observe(r, ph0[i], ph1[i], pc[i])
        in_cycle += 1
        if in_cycle == CYCLE:
            in_cycle = 0
            cycle_no += 1
            adv.cycle_end(cycle_no)
            if policy == "adaptive":
                router = refit(base_train, obs, 42 + seed)
                ph0, ph1, pc = predictions(router, S)
    return dict(chosen=np.array(chosen), oracle=np.array(oracle), phase=np.array(phase_of),
                tier=np.array(tier_of), advisor_log=adv.log, active_final=sorted(adv.active))


def recovery(res, window=200, tol=0.10):
    c, o, ph = res["chosen"], res["oracle"], res["phase"]
    kern = np.ones(window)
    R = np.convolve(c, kern, "valid") / np.convolve(o, kern, "valid")       # R[t] covers queries t..t+window-1
    R = np.concatenate([np.full(window - 1, np.nan), R])                    # align to the last query of the window
    steady_idx = np.where(ph == "steady")[0]
    r0 = float(np.nanmedian(R[steady_idx[len(steady_idx) // 3:]]))
    if not (ph == "incident_burst").any():
        return r0, None, R                                                   # no incident: recovery undefined
    start = int(np.argmax(ph == "incident_burst"))
    ok = R <= (1 + tol) * r0
    rec = None
    for t in range(start, len(R) - window):
        if ok[t:t + window].all():
            rec = t - start
            break
    return r0, rec, R


def summarize(res):
    out = {}
    for ph in ("steady", "incident_burst", "recovery", "steady_after"):
        m = res["phase"] == ph
        if m.any():
            out[ph] = float(res["chosen"][m].sum() / res["oracle"][m].sum())
    out["regret_s"] = float((res["chosen"] - res["oracle"]).sum() / 1000.0)
    b = np.where(res["phase"] == "incident_burst")[0]
    if len(b) >= 1000:   # adaptation inside the incident: first vs last 500 queries of the burst
        f, l = b[:500], b[-500:]
        out["burst_first500"] = float(res["chosen"][f].sum() / res["oracle"][f].sum())
        out["burst_last500"] = float(res["chosen"][l].sum() / res["oracle"][l].sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lam", type=float, nargs="+", default=[2000.0, 10000.0])
    ap.add_argument("--policies", default="frozen,adaptive,static")
    a = ap.parse_args()
    ctx = get_context("tsbs")
    df = load_dataset("tsbs")
    S, index_of = build_universe(df, ctx)
    empty = [k for k, v in index_of.items() if len(v) == 0]
    if empty:
        raise SystemExit(f"no labeled drift queries for phase(s) {empty}: the burst/recovery label stage of "
                         f"scripts/04_labels.sh has not run yet. Finish it, then rerun drift.py.")
    slow, build_s, measured = load_costs()
    train = df[(df.pool == "main") & (df.split == "train")]
    val = df[(df.pool == "main") & (df.split == "val")]
    router0 = DualRouter.fit(train, val)
    router0.tune_delta(routable(val))
    print(f"universe: {len(S)} queries; per phase pools { {k: len(v) for k, v in index_of.items()} }; "
          f"write-amp measured={measured}; slowdown%={slow}; build s={build_s}")

    names = {"frozen": "router frozen", "adaptive": "router adaptive", "static": "static recency"}
    configs = [(names[p], p) for p in a.policies.split(",")]
    rows, logs = [], {}
    for lam in a.lam:
        for label, pol in configs:
            for adv_on in (False, True):
                recs, sums, finals = [], [], []
                for s in range(a.seeds):
                    res = simulate(S, index_of, router0, train, pol, adv_on, lam, s, slow, build_s)
                    r0, rec, _ = recovery(res)
                    recs.append(rec)
                    sums.append(summarize(res))
                    finals.append(res["active_final"])
                    if s == 0 and adv_on:
                        logs[f"{label} lam={lam:g}"] = res["advisor_log"]
                rv = [r for r in recs if r is not None]
                row = {"lam": lam, "system": label + (" + advisor" if adv_on else ""),
                       "recovery_queries": (f"{np.mean(rv):.0f} ({min(rv)}-{max(rv)})" if rv else "never")
                                           + (f" [{len(recs) - len(rv)}/{len(recs)} never]" if len(rv) != len(recs) else "")}
                for ph in ("steady", "incident_burst", "recovery", "steady_after"):
                    row[f"ratio_{ph}"] = float(np.mean([m[ph] for m in sums]))
                row["regret_s"] = float(np.mean([m["regret_s"] for m in sums]))
                if "burst_first500" in sums[0]:
                    row["burst_first500"] = float(np.mean([m["burst_first500"] for m in sums]))
                    row["burst_last500"] = float(np.mean([m["burst_last500"] for m in sums]))
                row["final_indexes"] = str(finals[0]) if adv_on else "-"
                rows.append(row)
    T = pd.DataFrame(rows)
    out = ["# Drift replay (lookup, no live execution)\n",
           f"Cycle = {CYCLE} queries, {a.seeds} scheduler seeds. latency ratio = chosen / oracle per phase; "
           f"recovery_queries = queries after incident onset until the rolling-200 ratio stays within 10% of the pre-incident "
           f"steady value (mean (min-max) over seeds). Index cost = lam x measured write slowdown % per cycle; "
           f"write amplification measured: {measured} (if False, a 3% default per index was assumed).\n", md(T)]
    out.append("\n## Advisor decisions (seed 0)\n")
    for k, v in logs.items():
        out.append(f"**{k}**: " + ("; ".join(f"cycle {c}: {act} {i} (benefit {b} ms vs cost {co} ms)" for c, act, i, b, co in v) or "no index created"))
    (OUT / "drift_results.md").write_text("\n".join(out))
    T.to_json(OUT / "drift_results.json", orient="records", indent=1)
    print("\n".join(out))


if __name__ == "__main__":
    main()
