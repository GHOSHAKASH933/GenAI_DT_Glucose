"""
Paper 1, realism follow-up: why does the plain CVAE twin's energy distance move so much between runs?

The extended benchmark found that the energy distance of the plain twin moved by about 0.4 between two
runs on the same splits, against about 0.1 for the Gaussian MLP, and named three untested candidates:
the latent variable, the KL weight and the short training schedule. The metric itself is a fourth: it
compares one sampled trajectory per window with the real one on a random subset of 600 test windows,
so it carries Monte Carlo noise of its own. On the same splits and KL weights as p1_experiments.py,
this script separates the sources for the plain twin, with the Gaussian MLP as a model without a latent:

  scoring   the same trained model scored on 10 random window subsets, each with fresh draws
  training  the same recipe retrained from two further initialisations, each scored on the same subsets
  kl        the plain twin retrained with the other KL weight of the grid (0.1 or 0.5)
  schedule  the plain twin trained for twice as many epochs (50 instead of 25)

    python paper1/p1_realism_check.py --seeds 0-7 --out results/paper1_realism_check.json
"""
from __future__ import annotations
import argparse, itertools, json, time
import numpy as np

import p1_experiments as P
from p1_experiments import torch, CVAETwin, train_cvae, samples_of, realism, pack, split, load_all, ROOT, CFG, QUICK
from p1_advanced import GaussMLP, train_gauss

N_SUBSETS = 10


def energies(model, Xte, Yte, seed):
    """Energy distance on N_SUBSETS window subsets, each scored with a fresh draw per window."""
    out = []
    for k in range(N_SUBSETS):
        torch.manual_seed(10_000 + 100 * seed + k)
        s = samples_of(model, Xte, 1)
        out.append(realism(s, Yte, np.random.default_rng(1000 * seed + k))["energy"])
    return np.array(out)


def mean_abs_pair_diff(v):
    return float(np.mean([abs(a - b) for a, b in itertools.combinations(v, 2)]))


def run_seed(recs, seed, cfg, beta, other_beta):
    t0 = time.time()
    sp = split(recs, seed)
    Xtr, Ytr, _ = pack(sp["train"], cfg["stride"])
    Xte, Yte, _ = pack(sp["test"], cfg["stride"])
    E = cfg["epochs"]
    cvae = lambda init, b=beta, ep=E: (torch.manual_seed(init),
                                       train_cvae(CVAETwin(z_dim=16), Xtr, Ytr, epochs=ep, seed=init, beta=b))[1]
    gauss = lambda init: (torch.manual_seed(init), train_gauss(GaussMLP(), Xtr, Ytr, E, init))[1]
    res = {"seed": seed, "beta": beta, "other_beta": other_beta, "epochs": E}
    twins = {f"init_{i}": energies(cvae(seed + 1000 * i), Xte, Yte, seed) for i in range(3)}
    gms = {f"init_{i}": energies(gauss(seed + 1000 * i), Xte, Yte, seed) for i in range(2)}
    res["twin"] = {k: v.tolist() for k, v in twins.items()}
    res["gauss_mlp"] = {k: v.tolist() for k, v in gms.items()}
    res["twin_kl"] = energies(cvae(seed, b=other_beta), Xte, Yte, seed).tolist()
    res["twin_long"] = energies(cvae(seed, ep=2 * E), Xte, Yte, seed).tolist()
    # summaries: scoring noise within one model, training noise between subset-averaged runs
    res["summary"] = {
        "twin_scoring": float(np.mean([mean_abs_pair_diff(v) for v in twins.values()])),
        "gauss_scoring": float(np.mean([mean_abs_pair_diff(v) for v in gms.values()])),
        "twin_training": mean_abs_pair_diff([v.mean() for v in twins.values()]),
        "gauss_training": mean_abs_pair_diff([v.mean() for v in gms.values()]),
        "twin_mean": float(np.mean([v.mean() for v in twins.values()])),
        "gauss_mean": float(np.mean([v.mean() for v in gms.values()])),
        "twin_kl_mean": float(np.mean(res["twin_kl"])),
        "twin_long_mean": float(np.mean(res["twin_long"])),
        "twin_kl_scoring": mean_abs_pair_diff(res["twin_kl"]),
        "twin_long_scoring": mean_abs_pair_diff(res["twin_long"]),
    }
    print(f"  seed {seed} done in {time.time() - t0:.0f}s {res['summary']}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "paper1_realism_check.json"))
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    lo, hi = map(int, a.seeds.split("-"))
    stored = {} if a.quick else {r["seed"]: r["twin_beta"] for r in
                                  json.load(open(ROOT / "results" / "paper1_results.json"))["runs"]}
    grid = sorted(CFG["betas"])
    recs = load_all(a.data)
    runs = []
    for s in range(lo, hi + 1):
        beta = stored.get(s, grid[-1])
        other = [b for b in grid if b != beta][0]
        runs.append(run_seed(recs, s, cfg, beta, other))
        json.dump(dict(config={k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()},
                       n_subsets=N_SUBSETS, runs=runs), open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
