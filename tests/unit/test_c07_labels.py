"""C07 Label loading (rqr.data).

Threats: runs merged or split wrongly (canary epochs are per run in old files); a bad canary epoch
dropping the wrong labels, or the wrong run's labels; censored values not set to the real timeout;
duplicates; FAILED measurements leaking in; cross-engine mismatches not excluded from routing; the
feature matrix built in a different column order than the models were trained on.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from rqr import common, data
from rqr.features import FEATURE_NAMES
from rqr.harness import fingerprint


def _write(lines, dataset="tsbs"):
    p = common.OUT / f"labels_{dataset}.jsonl"
    p.write_text("\n".join(json.dumps(l) for l in lines) + "\n")
    return p


def rec(qid, tier, ms, status="STABLE", epoch=1, ic="base", fp=None):
    return dict(qid=qid, tier=tier, index_config=ic, status=status, latency_ms=ms, canary_epoch=epoch,
                fingerprint=fp if fp is not None else fingerprint([(qid, 1.0)]))


def canary(epoch, drift):
    return dict(qid="canary", tier="hot", index_config="canary", status="STABLE", latency_ms=drift,
                canary_epoch=epoch, fingerprint=None)


def test_label_runs_split_where_the_epoch_goes_down():
    L = pd.DataFrame({"canary_epoch": [0, 0, 1, 2, 2, 0, 1, 1, 0]})
    assert data.label_runs(L).tolist() == [0, 0, 0, 0, 0, 1, 1, 1, 2]
    assert len(data.label_runs(pd.DataFrame({"canary_epoch": []}))) == 0


def test_bad_epochs_are_per_run_and_drop_the_epoch_before():
    L = pd.DataFrame([canary(1, 1.0), canary(2, 1.0), canary(3, 1.6),     # run 0: epoch 3 bad
                      canary(1, 1.0), canary(2, 1.0), canary(3, 1.0)])    # run 1: fine
    assert data.bad_epochs(L) == {(0, 3), (0, 2)}


def test_load_labels_end_to_end():
    lines = [canary(1, 1.0),
             rec("a", "hot", 5.0, epoch=1), rec("a", "cold", 9.0, epoch=1),
             rec("b", "hot", 7.0, epoch=1), rec("b", "cold", 3.0, status="CENSORED_TIMEOUT", epoch=1),
             rec("c", "hot", 4.0, epoch=1), rec("c", "cold", 4.0, epoch=1, fp=fingerprint([("other", 2.0)])),
             rec("d", "hot", None, status="FAILED", epoch=1), rec("d", "cold", 6.0, epoch=1),
             rec("a", "hot", 6.0, epoch=1),                                         # re-measured: keep the last
             rec("e", "hot", 8.0, ic="C1", epoch=1),
             canary(2, 1.0),
             rec("f", "hot", 1.0, epoch=2), rec("f", "cold", 1.0, epoch=2),        # measured in epoch 2 ...
             canary(3, 2.0)]                                                        # ... which ends with a bad check
    _write(lines)
    W, info = data.load_labels("tsbs")
    W = W.set_index("qid")
    assert W.loc["a", "y_hot"] == 6.0 and W.loc["a", "y_cold"] == 9.0
    assert W.loc["b", "cens_cold"] and W.loc["b", "y_cold"] == pytest.approx(common.TIMEOUT_S * 1000)
    assert W.loc["c", "mismatch"] and not W.loc["a", "mismatch"]
    assert np.isnan(W.loc["d", "y_hot"]), "FAILED labels must not be used"
    assert W.loc["e", "y_hot_C1"] == 8.0
    assert "f" not in W.index and info["dropped_for_bad_epochs"] == 2
    assert info["result_mismatch"] == 1 and info["n_measurements"] == len(lines) - 3


def test_routable_requires_eligible_both_labels_and_no_mismatch():
    df = pd.DataFrame({"eligible": [True, True, True, False, True],
                       "y_hot": [1.0, np.nan, 1.0, 1.0, 1.0], "y_cold": [1.0, 1.0, np.nan, 1.0, 1.0],
                       "mismatch": [False, False, False, False, True]})
    assert data.routable(df).index.tolist() == [0]


def test_feature_matrix_uses_the_trained_column_order():
    df = pd.DataFrame({k: [float(i)] for i, k in enumerate(FEATURE_NAMES)})
    shuffled = df[list(reversed(FEATURE_NAMES))]
    X = data.X_of(shuffled)
    assert X.tolist() == [list(map(float, range(19)))]
    Xi = data.X_of(shuffled, has_idx=[1])
    assert Xi[0, FEATURE_NAMES.index("has_supporting_index")] == 1.0


def test_missing_feature_column_fails_loudly():
    df = pd.DataFrame({k: [0.0] for k in FEATURE_NAMES[:-1]})
    with pytest.raises(KeyError):
        data.X_of(df)


@pytest.mark.threat
def test_routable_does_not_rely_on_deprecated_bool_inversion():
    """After the pools-labels merge, `mismatch` is an object column (True/False/NaN). routable() applies `~`
    to it, which inverts Python bools as integers (~True == -2). The result is right today only by bit
    coincidence, and Python has deprecated it; when it starts raising, routing breaks."""
    import warnings
    df = pd.DataFrame({"eligible": [True, True, True], "y_hot": [1.0, 1.0, 1.0], "y_cold": [1.0, 1.0, 1.0],
                       "mismatch": pd.Series([False, True, np.nan], dtype=object)})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = data.routable(df)
    assert out.index.tolist() == [0, 2]
    dep = [str(x.message)[:80] for x in w if issubclass(x.category, DeprecationWarning)]
    assert not dep, dep
