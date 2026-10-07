"""Split construction (spec v3, Section 6). Input: one row per query with
qid, shape_id, sql_pg, entities (list[str], empty = no entity filter)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Identical SQL text must never land in two splits."""
    return df.drop_duplicates(subset="sql_pg", keep="first").reset_index(drop=True)


def stratified_split(df: pd.DataFrame, seed=42, frac=(0.70, 0.15, 0.15)) -> pd.Series:
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype=object)
    for _, idx in df.groupby("shape_id").groups.items():
        idx = rng.permutation(np.asarray(idx))
        n_tr, n_va = int(round(frac[0] * len(idx))), int(round(frac[1] * len(idx)))
        split[idx[:n_tr]] = "train"
        split[idx[n_tr:n_tr + n_va]] = "val"
        split[idx[n_tr + n_va:]] = "test"
    return split


def leave_one_shape_out(df: pd.DataFrame, seed=42):
    """Yields (held_out_shape, train_idx, val_idx, test_idx). Validation comes from
    the training shapes only, so the held-out shape never influences early stopping."""
    rng = np.random.default_rng(seed)
    for shape in sorted(df.shape_id.unique()):
        test = df.index[df.shape_id == shape].to_numpy()
        rest = rng.permutation(df.index[df.shape_id != shape].to_numpy())
        n_va = int(0.15 * len(rest))
        yield shape, rest[n_va:], rest[:n_va], test


def entity_holdout(df: pd.DataFrame, all_entities: list[str], frac=0.2, seed=42):
    """London only. A query is 'heldout' if it filters on ANY held-out entity,
    'shared' if it has no entity filter (excluded from this evaluation), else 'seen'."""
    rng = np.random.default_rng(seed)
    held = set(rng.choice(sorted(all_entities), size=int(frac * len(all_entities)), replace=False))

    def role(ents):
        if not ents:
            return "shared"
        return "heldout" if held & set(ents) else "seen"

    roles = df.entities.map(role)
    seen_ents = set().union(*df.loc[roles == "seen", "entities"].map(set))
    assert not (seen_ents & held), "leak: a training query filters on a held-out entity"
    return roles, held
