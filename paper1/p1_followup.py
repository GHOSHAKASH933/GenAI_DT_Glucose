"""
Paper 1, follow-up analyses. Three questions the extended benchmark left open, on the same patient-level splits,
seeds and training recipes as p1_advanced.py:

F1  Why do diffusion models give better hypoglycaemia probabilities than Gaussian-head models?
    Hypothesis stated in the paper: the event (any of the next four 15-min values below 70 mg/dL) is a property of a
    whole trajectory, and a model that draws each step independently can have the right marginals and the wrong joint
    probability. Test: shuffle each model's samples across draws, independently at every step and window. This keeps
    every per-step marginal distribution and destroys the trajectories. If the hypothesis holds, the diffusion twin's
    calibration should get worse after shuffling and the Gaussian-head models' should not change (their samples are
    already independent across steps). A second check compares calibration of a single-step event (the 60-minute
    value below 70 mg/dL), where only the marginal matters.
F2  Can post-hoc recalibration on validation patients repair the Transformer's probabilities?
    Isotonic regression and Platt scaling are fitted on validation windows and applied to test windows, for the
    Transformer and, for a fair comparison, the diffusion twin.
F3  How much does the diffusion sampler lose with fewer DDIM steps?
    The trained diffusion twin is sampled with 5, 10, 15 (the paper's setting) and 30 steps.

    python paper1/p1_followup.py --seeds 0-7 --out results/paper1_followup.json
    python paper1/p1_followup.py --quick --seeds 0-0 --out results/quick_followup.json
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import p1_advanced as A
from p1_advanced import (torch, fit, TransformerGauss, CondDiffusion, gauss_loss, GaussMLP, train_gauss, hypo_full,
                         ece, pack, split, load_all, mg, crps, realism, samples_of, ROOT, K60)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


def shuffle_steps(s, rng):
    """Permute the sample axis independently for every (window, step): marginals kept, trajectories destroyed."""
    idx = np.argsort(rng.random(s.shape), axis=0)
    return np.take_along_axis(s, idx, axis=0)


def p_hypo(s):
    """Share of draws with any of the next 60-minute values below 70 mg/dL."""
    return (s[:, :, :K60 + 1].min(2) < 70).mean(0)


def single_step_calibration(s, Y):
    """Event at one step only (the 60-minute value below 70 mg/dL): depends on the marginal, not the joint."""
    ev = (mg(Y)[:, K60] < 70).astype(int)
    p = (s[:, :, K60] < 70).mean(0)
    return dict(brier=float(((p - ev) ** 2).mean()), ece=ece(p, ev), prevalence=float(ev.mean()))


def event(Y):
    return (mg(Y)[:, :K60 + 1].min(1) < 70).astype(int)


def risk(p, Y):
    h = hypo_full(p, Y, prob=p)
    return {k: h[k] for k in ("auroc", "brier", "ece", "sens_at_spec90") if k in h}


def lag1(s):
    d = np.diff(s[0], axis=1)
    return float(np.corrcoef(d[:, :-1].ravel(), d[:, 1:].ravel())[0, 1])


def recalibrate(p_val, ev_val, p_test):
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_val, ev_val)
    eps = 1e-4
    lg = lambda p: np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))[:, None]
    platt = LogisticRegression(C=1e6).fit(lg(p_val), ev_val)
    return {"isotonic": iso.predict(p_test), "platt": platt.predict_proba(lg(p_test))[:, 1]}


def diffusion_samples(model, X, n, steps, bs=4096):
    out = []
    with torch.no_grad():
        for b in range(0, len(X), bs):
            out.append(model.sample(torch.as_tensor(X[b:b + bs]), n_samples=n, steps=steps).numpy())
    return mg(np.concatenate(out, 1))


def time_one_window(model, x1, steps, reps):
    with torch.no_grad():
        model.sample(x1, n_samples=32, steps=steps)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter(); model.sample(x1, n_samples=32, steps=steps); ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1000)


def run_seed(recs, seed, cfg):
    t0 = time.time()
    sp = split(recs, seed)
    Xtr, Ytr, _ = pack(sp["train"], cfg["stride"]); Xva, Yva, _ = pack(sp["calib"], cfg["stride"])
    Xte, Yte, Tte = pack(sp["test"], cfg["stride"])
    E, n = cfg["epochs"], cfg["n_samples"]
    res = dict(seed=seed, n_windows=dict(train=len(Xtr), val=len(Xva), test=len(Xte)))

    # same recipes and seeding as p1_advanced.run_seed
    torch.manual_seed(seed); gm = train_gauss(GaussMLP(), Xtr, Ytr, E, seed)
    torch.manual_seed(seed); tf = fit(TransformerGauss(), Xtr, Ytr, gauss_loss, E, seed, lr=1e-3)
    torch.manual_seed(seed); df = fit(CondDiffusion(Ytr.std(0)), Xtr, Ytr, lambda m, x, y: m.loss(x, y),
                                      cfg["diff_epochs"], seed)

    # ---- F1: joint against marginal
    f1 = {}
    for name, mdl in (("gauss_mlp", gm), ("transformer", tf), ("diffusion", df)):
        torch.manual_seed(seed)
        s = samples_of(mdl, Xte, n)
        sh = shuffle_steps(s, np.random.default_rng(seed + 7))
        f1[name] = dict(whole=risk(p_hypo(s), Yte), shuffled=risk(p_hypo(sh), Yte),
                        lag1_whole=lag1(s), lag1_shuffled=lag1(sh),
                        single_step=single_step_calibration(s, Yte))
    res["f1"] = f1

    # ---- F2: recalibration on validation patients
    f2 = {}
    ev_va, ev_te = event(Yva), event(Yte)
    for name, mdl in (("transformer", tf), ("diffusion", df)):
        torch.manual_seed(seed + 1)
        pv = p_hypo(samples_of(mdl, Xva, n))
        torch.manual_seed(seed + 2)
        pt = p_hypo(samples_of(mdl, Xte, n))
        out = {"raw": risk(pt, Yte)}
        for meth, pr in recalibrate(pv, ev_va, pt).items():
            out[meth] = risk(pr, Yte)
        f2[name] = out
    res["f2"] = f2

    # ---- F3: DDIM steps
    f3 = {}
    x1 = torch.as_tensor(Xte[:1])
    torch.set_num_threads(1)
    for steps in cfg["steps"]:
        torch.manual_seed(seed)
        s = diffusion_samples(df, Xte, n, steps)
        c = crps(s, mg(Yte))[:, K60]
        rl = realism(s, Yte, np.random.default_rng(seed))
        f3[str(steps)] = dict(crps_60=float(c.mean()), rmse_60=float(np.sqrt(((s.mean(0)[:, K60] - mg(Yte)[:, K60]) ** 2).mean())),
                              energy=rl["energy"], lag1=rl["lag1_sampled"], **risk(p_hypo(s), Yte),
                              ms_32_draws=time_one_window(df, x1, steps, cfg["reps"]))
    torch.set_num_threads(2)
    res["f3"] = f3
    res["seconds"] = round(time.time() - t0)
    return res


CFG = dict(epochs=A.CFG["epochs"], diff_epochs=A.CFG["diff_epochs"], stride=A.CFG["stride"],
           n_samples=A.CFG["n_samples"], steps=(5, 10, 15, 30), reps=30)
QUICK = dict(epochs=2, diff_epochs=2, stride=6, n_samples=16, steps=(5, 15), reps=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "paper1_followup.json"))
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    cfg = QUICK if a.quick else CFG
    recs = load_all(str(ROOT / "data"))
    runs = []
    for s in range(lo, hi + 1):
        runs.append(run_seed(recs, s, cfg))
        json.dump(dict(config={k: list(v) if isinstance(v, tuple) else v for k, v in cfg.items()}, runs=runs),
                  open(a.out, "w"), indent=1)
        print(f"seed {s} total {runs[-1]['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
