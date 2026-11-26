"""Properties of the follow-up analyses (paper1/p1_followup.py)."""
import numpy as np

import p1_followup as F


def test_shuffle_keeps_every_marginal_and_breaks_trajectories():
    rng = np.random.default_rng(0)
    S, N, H = 64, 50, 8
    walk = np.cumsum(rng.normal(0, 5, (S, N, H)), axis=2) + 120     # smooth, strongly correlated paths
    sh = F.shuffle_steps(walk, np.random.default_rng(1))
    assert np.allclose(np.sort(sh, 0), np.sort(walk, 0))               # identical marginal at every (window, step)
    assert not np.allclose(sh, walk)
    corr = lambda s: np.corrcoef(s[:, :, 0].ravel(), s[:, :, -1].ravel())[0, 1]
    assert corr(walk) > 0.2 and abs(corr(sh)) < 0.1                   # dependence across steps is gone


def test_joint_event_probability_differs_from_shuffled_for_coherent_paths():
    """A path either dips below 70 or not. Shuffling steps independently raises the chance that some step dips."""
    S, N = 1000, 1
    level = np.where(np.arange(S) < 300, 65.0, 90.0)                   # 30% of draws are low for the whole hour
    s = np.repeat(level[:, None, None], 8, axis=2) + np.random.default_rng(2).normal(0, 1, (S, N, 8))
    p_joint = F.p_hypo(s)[0]
    p_shuf = F.p_hypo(F.shuffle_steps(s, np.random.default_rng(3)))[0]
    assert abs(p_joint - 0.30) < 0.02
    assert p_shuf > 0.6                                                # 1 - 0.7**4 = 0.76 for the four steps


def test_recalibration_repairs_a_known_miscalibration():
    rng = np.random.default_rng(4)
    true_p = rng.uniform(0, 0.3, 4000)
    ev = (rng.uniform(size=4000) < true_p).astype(int)
    reported = np.sqrt(true_p)                                         # systematically too high
    out = F.recalibrate(reported[:2000], ev[:2000], reported[2000:])
    brier = lambda p: float(((p - ev[2000:]) ** 2).mean())
    for meth in ("isotonic", "platt"):
        assert brier(out[meth]) < brier(reported[2000:])
        assert np.all((out[meth] >= 0) & (out[meth] <= 1))
