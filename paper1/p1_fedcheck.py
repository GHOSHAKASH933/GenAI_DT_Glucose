"""
Paper 1, federated follow-up: why was the centralised twin slightly worse than federated averaging
for the type 2 clients?

The two regimes differ in more than federation. The centralised twin is trained once for 25 epochs
with one cosine learning-rate schedule and a KL warm-up. Federated averaging runs 8 rounds of
3 local epochs, and every round restarts the optimiser and its cosine schedule. This script
separates the two by training on the pooled training windows of each split with

  pooled_24       one run of 24 epochs (the same number of epochs as federated averaging), and
  pooled_restarts 8 rounds of 3 epochs with the same restarts as federated averaging, i.e.
                  federated averaging with a single client that holds all the data.

It also retrains federated averaging and checks it against the stored result, so the comparison
uses the same splits, KL weights and seeds as p1_experiments.py.

    python paper1/p1_fedcheck.py --seeds 0-7 --out results/paper1_fedcheck.json
"""
from __future__ import annotations
import argparse, json, time
import numpy as np

import p1_experiments as P
from p1_experiments import (torch, CVAETwin, train_cvae, train_fedavg, load_all, pack, split,
                            point, errors, ROOT, CFG, QUICK)


def client_data(sp, seed, stride):
    """The four clients and their test patients, exactly as in p1_experiments.run_seed."""
    t2 = sorted({r["pid"] for r in sp["train"] if r["dtype"] == "T2DM"})
    rr = np.random.default_rng(seed + 7); rr.shuffle(t2)
    groups = {"T1DM": [r for r in sp["train"] if r["dtype"] == "T1DM"]}
    for j in range(3):
        ids = set(t2[j::3])
        groups[f"T2DM-{j+1}"] = [r for r in sp["train"] if r["dtype"] == "T2DM" and r["pid"] in ids]
    site_data = {k: pack(v, stride)[:2] for k, v in groups.items()}
    test_site = {"T1DM": [r for r in sp["test"] if r["dtype"] == "T1DM"], **{f"T2DM-{j+1}": [] for j in range(3)}}
    t2te = sorted({r["pid"] for r in sp["test"] if r["dtype"] == "T2DM"})
    for j, pid in enumerate(t2te):
        test_site[f"T2DM-{j % 3 + 1}"] += [r for r in sp["test"] if r["dtype"] == "T2DM" and r["pid"] == pid]
    test_xy = {k: pack(v, stride)[:2] for k, v in test_site.items() if v}
    return site_data, test_xy


def run_seed(recs, seed, cfg, beta):
    t0 = time.time()
    sp = split(recs, seed)
    site_data, test_xy = client_data(sp, seed, cfg["stride"])
    Xall = np.concatenate([x for x, _ in site_data.values()])
    Yall = np.concatenate([y for _, y in site_data.values()])
    cls = lambda: CVAETwin(z_dim=cfg["z_dim"])
    E24 = cfg["rounds"] * cfg["local_epochs"]

    models = {}
    models["fedavg"] = train_fedavg(site_data, seed=seed, rounds=cfg["rounds"], local_epochs=cfg["local_epochs"],
                                    cls=cls, beta=beta)
    torch.manual_seed(seed)
    models["pooled_24"] = train_cvae(cls(), Xall, Yall, epochs=E24, seed=seed, beta=beta)
    models["pooled_restarts"] = train_fedavg({"pooled": (Xall, Yall)}, seed=seed, rounds=cfg["rounds"],
                                             local_epochs=cfg["local_epochs"], cls=cls, beta=beta)
    out = {k: {site: errors(point(m, Xs), Ys)["rmse_60"] for site, (Xs, Ys) in test_xy.items()}
           for k, m in models.items()}
    print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return dict(seed=seed, beta=beta, n_pooled=int(len(Xall)), epochs_pooled=E24, rmse_60=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stored", default=str(ROOT / "results" / "paper1_results.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "paper1_fedcheck.json"))
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    lo, hi = map(int, a.seeds.split("-"))
    stored = {r["seed"]: r for r in json.load(open(a.stored))["runs"]}
    recs = load_all(a.data)
    runs = []
    for s in range(lo, hi + 1):
        beta = stored[s]["twin_beta"] if s in stored and not a.quick else cfg["betas"][0]
        r = run_seed(recs, s, cfg, beta)
        if s in stored and not a.quick:
            r["stored"] = {k: stored[s]["federated"][k] for k in ("fedavg", "centralised")}
        runs.append(r)
        json.dump(dict(config={k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, runs=runs),
                  open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
