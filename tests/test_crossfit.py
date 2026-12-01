"""Cross-fit follow-up: out-of-fold base predictions never use the patient they predict for."""
import numpy as np
import pytest

import p1_crossfit as CF
from p1_experiments import RidgeAR
from sklearn.model_selection import GroupKFold
from test_smoke import synthetic


def test_windows_carry_one_group_per_patient():
    recs = synthetic(n_pat=4, n=200)
    X, Y, G = CF.pack_groups(recs, stride=2)
    assert len(X) == len(Y) == len(G)
    assert len(np.unique(G)) == len({r["dtype"] + r["pid"] for r in recs})


def test_out_of_fold_ridge_matches_refits_without_the_patient():
    X, Y, G = CF.pack_groups(synthetic(n_pat=6, n=200), stride=2)
    oof = CF.oof_predict("ridge", X, Y, G, seed=0, E=1, folds=3)
    for a, b in GroupKFold(3).split(X, Y, G):
        assert not set(G[a]) & set(G[b])
        assert np.allclose(oof[b], RidgeAR(lam=5.0).fit(X[a], Y[a]).predict(X[b]), atol=1e-5)
    # out-of-fold residuals are larger than in-sample ones
    ins = Y - RidgeAR(lam=5.0).fit(X, Y).predict(X)
    assert ((Y - oof) ** 2).mean() > (ins ** 2).mean()


@pytest.mark.slow
def test_quick_run_scores_both_arms_of_every_hybrid():
    out = CF.run_seed(synthetic(n=300), 0, CF.QUICK)
    for name in CF.NAME.values():
        for arm in ("in_sample", "cross_fit"):
            assert np.isfinite(out["models"][f"{name}|{arm}"]["interval_raw"]["coverage"])
    for kind in CF.BASES:
        r = out["residual_rmse_60"][kind]
        assert r["cross_fit"] > 0 and r["in_sample"] > 0
