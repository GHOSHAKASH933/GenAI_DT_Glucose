"""Federated follow-up: the clients partition the training patients, and a quick run gives every arm."""
import numpy as np
import pytest

import p1_experiments as P
import p1_fedcheck as F
from test_smoke import synthetic


def test_clients_partition_the_training_windows():
    recs = synthetic()
    sp = P.split(recs, 0)
    site_data, test_xy = F.client_data(sp, 0, stride=3)
    n_clients = sum(len(x) for x, _ in site_data.values())
    assert n_clients == len(P.pack(sp["train"], 3)[0])
    assert set(site_data) == {"T1DM", "T2DM-1", "T2DM-2", "T2DM-3"}
    assert set(test_xy) <= set(site_data)


@pytest.mark.slow
def test_quick_run_reports_every_arm_for_every_client():
    out = F.run_seed(synthetic(), 0, dict(P.QUICK, stride=3), beta=0.1)
    assert set(out["rmse_60"]) == {"fedavg", "pooled_24", "pooled_restarts"}
    for arm in out["rmse_60"].values():
        assert all(np.isfinite(v) and v > 0 for v in arm.values())
