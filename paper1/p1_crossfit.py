"""
Paper 1 follow-up: do the hybrid twins under-cover because their generators learn from in-sample residuals?

In the extended benchmark the residual generator of each hybrid twin (CVAE or diffusion, on a ridge or a
Transformer base) is trained on the residuals of a base model fitted to the same training windows. Those
residuals are smaller than the base model's error on new patients, so the generator may learn too narrow a
spread. This script trains each generator twice on the same splits and seeds:

  in_sample   residuals of the base fitted on all training windows (as in p1_advanced.py)
  cross_fit   out-of-fold residuals: the training patients are split into 5 groups, the base is refitted
              without each group and its residuals on that group are used (patient-level cross-fitting)

In both cases the base used at prediction time is the one fitted on all training windows, so only the
generator's training targets differ. Both arms are scored with summ_samples of p1_advanced.py.

    python paper1/p1_crossfit.py --start 0 --seeds 4 --out results/paper1_crossfit_0.json
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import p1_experiments as P
from p1_experiments import D, torch, RidgeAR, mg, pack, split, load_all, ROOT, train_cvae, CVAETwin
from windowing import windows
import p1_advanced as A
from p1_advanced import (TransformerGauss, MeanBase, CondDiffusion, fit, gauss_loss, summ_samples,
                         load_betas, K60)
from p1_hybrid import HybridTwin
from sklearn.model_selection import GroupKFold

BASES = ("ridge", "transformer")
GENS = ("cvae", "diffusion")
NAME = {("ridge", "cvae"): "hybrid", ("ridge", "diffusion"): "hybrid_diffusion",
        ("transformer", "cvae"): "tf_cvae", ("transformer", "diffusion"): "tf_diffusion"}


def pack_groups(recs, stride):
    xs, ys, gs = [], [], []
    for r in recs:
        x, y = windows(r, stride)
        if len(x):
            xs.append(x); ys.append(y); gs += [r["dtype"] + r["pid"]] * len(x)
    return np.concatenate(xs), np.concatenate(ys), np.asarray(gs)


def fit_base(kind, X, Y, seed, E):
    if kind == "ridge":
        return RidgeAR(lam=5.0).fit(X, Y)
    torch.manual_seed(seed)
    return MeanBase(fit(TransformerGauss(), X, Y, gauss_loss, E, seed, lr=1e-3))


def oof_predict(kind, X, Y, G, seed, E, folds):
    out = np.zeros_like(Y)
    for j, (a, b) in enumerate(GroupKFold(folds).split(X, Y, G)):
        out[b] = fit_base(kind, X[a], Y[a], seed + 100 * (j + 1), E).predict(X[b])
    return out


def fit_gen(gen, X, R, seed, cfg, beta):
    torch.manual_seed(seed)
    if gen == "cvae":
        return train_cvae(CVAETwin(z_dim=16), X, R, epochs=cfg["epochs"], seed=seed, beta=beta)
    return fit(CondDiffusion(R.std(0)), X, R, lambda m, x, y: m.loss(x, y), cfg["diff_epochs"], seed)


def rmse60(R):
    return float(np.sqrt(((R[:, A.K60] * D.G_SCALE) ** 2).mean()))


def run_seed(recs, seed, cfg):
    t0 = time.time()
    sp = split(recs, seed)
    Xtr, Ytr, Gtr = pack_groups(sp["train"], cfg["stride"])
    Xva, Yva, Tva = pack(sp["calib"], cfg["stride"])
    Xte, Yte, Tte = pack(sp["test"], cfg["stride"])
    beta = load_betas(seed, strict=not cfg.get("quick", False))["hybrid"]
    res = dict(seed=seed, beta=beta, residual_rmse_60={}, models={}, time={},
               n_windows=dict(train=len(Xtr), val=len(Xva), test=len(Xte)))
    for kind in BASES:
        t = time.time()
        base = fit_base(kind, Xtr, Ytr, seed, cfg["epochs"])
        R_in = (Ytr - base.predict(Xtr)).astype(np.float32)
        R_cf = (Ytr - oof_predict(kind, Xtr, Ytr, Gtr, seed, cfg["epochs"], cfg["folds"])).astype(np.float32)
        R_te = Yte - base.predict(Xte)
        res["residual_rmse_60"][kind] = dict(in_sample=rmse60(R_in), cross_fit=rmse60(R_cf), test=rmse60(R_te))
        res["time"][f"{kind}_base"] = round(time.time() - t, 1)
        print(f"  seed {seed} {kind:11s} residual RMSE 60: in-sample {rmse60(R_in):.2f} cross-fit {rmse60(R_cf):.2f} "
              f"test {rmse60(R_te):.2f} ({res['time'][f'{kind}_base']}s)", flush=True)
        for gen in GENS:
            for arm, R in (("in_sample", R_in), ("cross_fit", R_cf)):
                t = time.time()
                g = fit_gen(gen, Xtr, R, seed, cfg, beta)
                s = summ_samples(HybridTwin(base, g), Xva, Yva, Xte, Yte, Tte, cfg["n_samples"], seed,
                                 latent=False, Tva=Tva)
                key = f"{NAME[(kind, gen)]}|{arm}"
                res["models"][key] = s
                res["time"][key] = round(time.time() - t, 1)
                print(f"  seed {seed} {key:28s} rmse60={s['accuracy']['rmse_60']:.2f} "
                      f"raw cov={s['interval_raw']['coverage']:.3f} IS={s['interval_raw']['interval_score']:.1f} "
                      f"crps={s['prob']['crps_60']:.2f} ({res['time'][key]}s)", flush=True)
    res["seconds"] = round(time.time() - t0)
    print(f"  seed {seed} done in {res['seconds']}s", flush=True)
    return res


CFG = dict(epochs=25, diff_epochs=40, stride=2, n_samples=64, folds=5)
QUICK = dict(epochs=1, diff_epochs=1, stride=8, n_samples=8, folds=2, quick=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "paper1_crossfit.json"))
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    recs = load_all(a.data)
    print(f"cross-fit follow-up on {len(recs)} records; config {cfg}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(recs, s, cfg))
        with open(a.out, "w") as f:
            json.dump(dict(config=cfg, runs=runs), f, indent=1)
    print(f"wrote {a.out} ({len(runs)} seeds)")


if __name__ == "__main__":
    main()
