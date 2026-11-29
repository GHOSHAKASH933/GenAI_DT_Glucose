"""Realism follow-up: a quick run gives every source of variation, and the pairwise helper is right."""
import numpy as np
import pytest

import p1_experiments as P
import p1_realism_check as R
from test_smoke import synthetic


def test_mean_abs_pair_diff():
    assert R.mean_abs_pair_diff([1.0, 2.0, 4.0]) == pytest.approx((1 + 3 + 2) / 3)


@pytest.mark.slow
def test_quick_run_reports_every_source():
    out = R.run_seed(synthetic(), 0, dict(P.QUICK, stride=3), beta=0.5, other_beta=0.1)
    s = out["summary"]
    for k in ("twin_scoring", "gauss_scoring", "twin_training", "gauss_training", "twin_kl_mean", "twin_long_mean"):
        assert np.isfinite(s[k]) and s[k] >= 0
    assert len(out["twin"]) == 3 and len(out["twin"]["init_0"]) == R.N_SUBSETS
