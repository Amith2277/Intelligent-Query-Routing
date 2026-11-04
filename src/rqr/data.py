"""Join pools, labels and plan costs into analysis frames."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from rqr.candidates import CANDIDATES
from rqr.common import OUT, POOLS, TIMEOUT_S
from rqr.features import FEATURE_NAMES
from rqr.harness import fingerprints_match

CANARY_TOL = 0.35


def read_jsonl(p) -> pd.DataFrame:
    return pd.read_json(p, lines=True, dtype=False) if p.exists() else pd.DataFrame()


def label_runs(L: pd.DataFrame) -> np.ndarray:
    """label.py run of each line, in file order. Files written before harness._last_epoch restarted
    canary_epoch at 0 in every run, so an epoch number is only unique within a run; a new run starts
    where the epoch goes down. (Two runs stay merged if one ended on the epoch the next began with.)"""
    e = L.canary_epoch.to_numpy()
    return np.concatenate([[0], np.cumsum(e[1:] < e[:-1])]) if len(e) else e


def bad_epochs(L: pd.DataFrame, tol: float = CANARY_TOL) -> set[tuple[int, int]]:
    """(run, epoch) pairs to drop: epoch k (labels measured between canary check k and k+1) is
    dropped if either check was bad, within the same label.py run only."""
    run = label_runs(L)
    c = (L.qid == "canary").to_numpy()
    bad = {(int(r), int(e)) for r, e, v in zip(run[c], L.canary_epoch[c], L.latency_ms[c]) if abs(v - 1.0) > tol}
    return bad | {(r, e - 1) for r, e in bad}


def load_labels(dataset: str, drop_bad_epochs: bool = True) -> tuple[pd.DataFrame, dict]:
    """Wide label table: one row per qid with y_<tier>[_<index>] in ms, status flags, mismatch."""
    L = read_jsonl(OUT / f"labels_{dataset}.jsonl")
    info = {"n_measurements": int((L.qid != "canary").sum())}
    if drop_bad_epochs:
        be = bad_epochs(L)
        in_bad = np.array([(int(r), int(e)) in be for r, e in zip(label_runs(L), L.canary_epoch)], bool)
        info["bad_epochs"] = [list(p) for p in sorted(be)]
        info["dropped_for_bad_epochs"] = int(((L.qid != "canary").to_numpy() & in_bad).sum())
        L = L[~in_bad]
    L = L[(L.qid != "canary") & (L.status != "FAILED")]
    L = L.drop_duplicates(["qid", "tier", "index_config"], keep="last")
    w = {}
    for (tier, ic), g in L.groupby(["tier", "index_config"]):
        suf = tier if ic == "base" else f"{tier}_{ic}"
        g = g.set_index("qid")
        # censored labels are stored at the harness default; the real cap was RQR_TIMEOUT_S
        w[f"y_{suf}"] = g.latency_ms.where(g.status != "CENSORED_TIMEOUT", TIMEOUT_S * 1000.0)
        w[f"cens_{suf}"] = (g.status == "CENSORED_TIMEOUT")
        w[f"hv_{suf}"] = (g.status == "HIGH_VARIANCE")
        w[f"fp_{suf}"] = g.fingerprint
    W = pd.DataFrame(w)
    W.index.name = "qid"
    both = W.dropna(subset=["fp_hot", "fp_cold"]) if {"fp_hot", "fp_cold"} <= set(W) else W.iloc[0:0]
    mism = {q for q, r in both.iterrows() if not fingerprints_match(r.fp_hot, r.fp_cold)}
    W["mismatch"] = W.index.isin(mism)
    info["result_mismatch"] = len(mism)
    return W.drop(columns=[c for c in W if c.startswith("fp_")]).reset_index(), info


def load_dataset(dataset: str, pools=("main", "burst", "recov")) -> pd.DataFrame:
    P = pd.concat([read_jsonl(POOLS / f"{dataset}_{n}.jsonl").assign(pool=n) for n in pools], ignore_index=True)
    W, info = load_labels(dataset)
    df = P.merge(W, on="qid", how="left")
    pc = read_jsonl(OUT / f"plan_costs_{dataset}.jsonl")
    if len(pc):
        df = df.merge(pc, on="qid", how="left")
    else:
        df["plan_cost"] = np.nan
    df.attrs["label_info"] = info
    return df


def routable(df: pd.DataFrame) -> pd.DataFrame:
    """Eligible queries with a usable label on BOTH tiers (the router's decision set)."""
    m = df.eligible & df.y_hot.notna() & df.y_cold.notna() & ~df.mismatch.fillna(False)
    return df[m].copy()


def X_of(df: pd.DataFrame, has_idx=None) -> np.ndarray:
    X = df[FEATURE_NAMES].astype(float).copy()
    if has_idx is not None:
        X["has_supporting_index"] = np.asarray(has_idx, float)
    return X.to_numpy()
