"""
Paper 1, external validation on a second cohort: the HUPA-UCM dataset (25 adults with type 1
diabetes, FreeStyle Libre 2, free-living; see realdata/hupa.py for the loader and exclusions).

Two arms per seed, both scored on the same HUPA test patients:

  within    the eleven forecasters of the extended benchmark (p1_advanced.py) retrained on the
            HUPA training patients with the same recipes. Nothing is tuned: the KL weight is fixed
            at 0.5, the value chosen on validation patients in every split of the Shanghai run.
            Conformal margins come from the HUPA validation patients.
  transfer  ridge regression, the Transformer, the ridge + CVAE hybrid and the diffusion twin trained
            on the Shanghai training patients of the same seed (p1_advanced.py's split) and applied to
            the HUPA test patients unchanged. Conformal margins again come from the HUPA validation
            patients, i.e. the models are recalibrated locally but not retrained.

As a check, ridge regression trained on the Shanghai split is also scored on the Shanghai test
patients, which must reproduce results/paper1_advanced.json.

    python paper1/p1_external.py --seeds 0-7 --out results/paper1_external.json
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import p1_experiments as P
from p1_experiments import (torch, CVAETwin, RidgeAR, GRUForecaster, GaussMLP, train_gauss, train_cvae,
                            train_point, mg, errors, pack, split, load_all, ROOT)
from p1_hybrid import HybridTwin
from p1_advanced import (fit, TransformerGauss, MeanBase, gauss_loss, QuantileNet, pinball, CondDiffusion,
                         summ_point, summ_samples, summ_quantile, hybrid_fit)
from realdata import hupa

BETA = 0.5


def within(sp, seed, cfg, res):
    Xtr, Ytr, _ = pack(sp["train"], cfg["stride"]); Xva, Yva, Tva = pack(sp["calib"], cfg["stride"])
    Xte, Yte, Tte = pack(sp["test"], cfg["stride"])
    E, n = cfg["epochs"], cfg["n_samples"]
    M = res["within"]
    res["n_windows"] = dict(train=len(Xtr), val=len(Xva), test=len(Xte))

    def done(name, t):
        res["time"][f"within_{name}"] = round(time.time() - t, 1)
        print(f"  seed {seed} within   {name:18s} {res['time'][f'within_{name}']:6.1f}s", flush=True)

    t = time.time(); ridge = RidgeAR(lam=5.0).fit(Xtr, Ytr)
    M["ridge"] = summ_point(mg(ridge.predict(Xte)), Yte, Tte); done("ridge", t)
    t = time.time(); torch.manual_seed(seed)
    gru = train_point(GRUForecaster(), Xtr, Ytr, epochs=E, seed=seed)
    with torch.no_grad():
        M["gru"] = summ_point(mg(gru(torch.as_tensor(Xte)).numpy()), Yte, Tte)
    done("gru", t)
    t = time.time(); torch.manual_seed(seed)
    gm = train_gauss(GaussMLP(), Xtr, Ytr, E, seed)
    M["gauss_mlp"] = summ_samples(gm, Xva, Yva, Xte, Yte, Tte, n, seed, Tva=Tva); done("gauss_mlp", t)
    t = time.time(); torch.manual_seed(seed)
    tf = fit(TransformerGauss(), Xtr, Ytr, gauss_loss, E, seed, lr=1e-3)
    M["transformer"] = summ_samples(tf, Xva, Yva, Xte, Yte, Tte, n, seed, Tva=Tva); done("transformer", t)
    t = time.time(); torch.manual_seed(seed)
    qn = fit(QuantileNet(), Xtr, Ytr, pinball, E, seed)
    M["cqr"] = summ_quantile(qn, Xva, Yva, Xte, Yte, Tte, Tva=Tva); done("cqr", t)
    t = time.time(); torch.manual_seed(seed)
    tw = P.train_cvae(CVAETwin(z_dim=16), Xtr, Ytr, epochs=E, seed=seed, beta=BETA)
    M["twin"] = summ_samples(tw, Xva, Yva, Xte, Yte, Tte, n, seed, latent=True, Tva=Tva); done("twin", t)
    t = time.time()
    hy = hybrid_fit(Xtr, Ytr, BETA, E, seed)
    M["hybrid"] = summ_samples(hy, Xva, Yva, Xte, Yte, Tte, n, seed, latent=True, Tva=Tva); done("hybrid", t)
    t = time.time(); torch.manual_seed(seed)
    df = fit(CondDiffusion(Ytr.std(0)), Xtr, Ytr, lambda m, x, y: m.loss(x, y), cfg["diff_epochs"], seed)
    M["diffusion"] = summ_samples(df, Xva, Yva, Xte, Yte, Tte, n, seed, Tva=Tva); done("diffusion", t)
    t = time.time(); torch.manual_seed(seed)
    R = (Ytr - hy.ridge.predict(Xtr)).astype(np.float32)
    dh = fit(CondDiffusion(R.std(0)), Xtr, R, lambda m, x, y: m.loss(x, y), cfg["diff_epochs"], seed)
    M["hybrid_diffusion"] = summ_samples(HybridTwin(hy.ridge, dh), Xva, Yva, Xte, Yte, Tte, n, seed, Tva=Tva)
    done("hybrid_diffusion", t)
    base = MeanBase(tf); R2 = (Ytr - base.predict(Xtr)).astype(np.float32)
    t = time.time(); torch.manual_seed(seed)
    tc = train_cvae(CVAETwin(z_dim=16), Xtr, R2, epochs=E, seed=seed, beta=BETA)
    M["tf_cvae"] = summ_samples(HybridTwin(base, tc), Xva, Yva, Xte, Yte, Tte, n, seed, latent=True, Tva=Tva); done("tf_cvae", t)
    t = time.time(); torch.manual_seed(seed)
    td = fit(CondDiffusion(R2.std(0)), Xtr, R2, lambda m, x, y: m.loss(x, y), cfg["diff_epochs"], seed)
    M["tf_diffusion"] = summ_samples(HybridTwin(base, td), Xva, Yva, Xte, Yte, Tte, n, seed, Tva=Tva); done("tf_diffusion", t)
    return Xva, Yva, Tva, Xte, Yte, Tte


def transfer(shanghai, seed, cfg, res, Xva, Yva, Tva, Xte, Yte, Tte):
    sp = split(shanghai, seed)
    Xtr, Ytr, _ = pack(sp["train"], cfg["stride"])
    Xst, Yst, _ = pack(sp["test"], cfg["stride"])
    E, n = cfg["epochs"], cfg["n_samples"]
    M = res["transfer"]

    def done(name, t):
        res["time"][f"transfer_{name}"] = round(time.time() - t, 1)
        print(f"  seed {seed} transfer {name:18s} {res['time'][f'transfer_{name}']:6.1f}s", flush=True)

    t = time.time(); ridge = RidgeAR(lam=5.0).fit(Xtr, Ytr)
    M["ridge"] = summ_point(mg(ridge.predict(Xte)), Yte, Tte)
    res["shanghai_ridge_rmse_60"] = errors(mg(ridge.predict(Xst)), Yst)["rmse_60"]; done("ridge", t)
    t = time.time(); torch.manual_seed(seed)
    tf = fit(TransformerGauss(), Xtr, Ytr, gauss_loss, E, seed, lr=1e-3)
    M["transformer"] = summ_samples(tf, Xva, Yva, Xte, Yte, Tte, n, seed, Tva=Tva); done("transformer", t)
    t = time.time()
    hy = hybrid_fit(Xtr, Ytr, BETA, E, seed)
    M["hybrid"] = summ_samples(hy, Xva, Yva, Xte, Yte, Tte, n, seed, latent=True, Tva=Tva); done("hybrid", t)
    t = time.time(); torch.manual_seed(seed)
    df = fit(CondDiffusion(Ytr.std(0)), Xtr, Ytr, lambda m, x, y: m.loss(x, y), cfg["diff_epochs"], seed)
    M["diffusion"] = summ_samples(df, Xva, Yva, Xte, Yte, Tte, n, seed, Tva=Tva); done("diffusion", t)


def run_seed(recs, shanghai, seed, cfg):
    t0 = time.time()
    sp = split(recs, seed)
    res = dict(seed=seed, beta=BETA, within={}, transfer={}, time={},
               test_patients=sorted(r["pid"] for r in sp["test"]),
               n_patients={k: len({r["pid"] for r in v}) for k, v in sp.items()})
    va_te = within(sp, seed, cfg, res)
    if shanghai is not None:
        transfer(shanghai, seed, cfg, res, *va_te)
    res["seconds"] = round(time.time() - t0)
    return res


CFG = dict(epochs=25, diff_epochs=40, stride=2, n_samples=64)
QUICK = dict(epochs=1, diff_epochs=1, stride=8, n_samples=8, quick=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-7", help="e.g. 0-3 or 4-7")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-transfer", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--out", default=str(ROOT / "results" / "paper1_external.json"))
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    cfg = QUICK if a.quick else CFG
    recs = hupa.load_all(a.data)
    shanghai = None if a.no_transfer else load_all(a.data)
    print(f"HUPA-UCM patients {len(recs)}", flush=True)
    runs = []
    for s in range(lo, hi + 1):
        runs.append(run_seed(recs, shanghai, s, cfg))
        json.dump(dict(config=cfg, cohort="HUPA-UCM", max_days=hupa.MAX_DAYS,
                       patients=[r["pid"] for r in recs], runs=runs), open(a.out, "w"), indent=1)
        print(f"seed {s} done in {runs[-1]['seconds']}s", flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
