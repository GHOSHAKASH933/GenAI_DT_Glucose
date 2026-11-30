"""History follow-up: every history length is scored on the same windows, and K=8 matches the main layout."""
import numpy as np
import pytest

import p1_experiments as P
import p1_history as HI
from windowing import windows
from test_smoke import synthetic


def test_long_windows_share_targets_and_nest_histories():
    rec = synthetic(n_pat=1, n=200)[0]
    X, Y = HI.long_windows(rec, stride=2)
    H = P.H
    assert all(len(X[k]) == len(Y) for k in HI.KS) and len(Y) > 0
    for k in HI.KS:
        assert X[k].shape[1] == 3 * k + 2 * H
    # the last 8 steps of the 48-step history are the 8-step history, channel by channel
    a, b = X[8], X[48]
    for ch in range(3):
        assert np.allclose(a[:, ch * 8:(ch + 1) * 8], b[:, ch * 48 + 40:(ch + 1) * 48])
    assert np.allclose(a[:, 24:], b[:, 144:])          # planned inputs identical


def test_k8_windows_match_the_standard_layout():
    rec = synthetic(n_pat=1, n=200)[0]
    X, Y = HI.long_windows(rec, stride=1, ks=(8,))
    Xs, Ys = windows(rec, stride=1)
    # long_windows starts at t = 48, i.e. at standard window 40
    assert np.allclose(X[8], Xs[40:40 + len(Y)]) and np.allclose(Y, Ys[40:40 + len(Y)])


@pytest.mark.slow
def test_quick_run_scores_every_model_and_history():
    out = HI.run_seed(synthetic(n=300), 0, dict(HI.QUICK, stride=3))
    for m in HI.MODELS:
        for k in HI.KS:
            assert np.isfinite(out["models"][m][str(k)]["rmse_60"])
    assert np.isfinite(out["ridge_standard_windows"]["rmse_60"])
