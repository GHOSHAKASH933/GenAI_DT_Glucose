"""
Paper 1 follow-up: do the sequence models gain from a longer history?

The main benchmark gives every model 2 h of history (8 steps on the 15-min grid). This script
retrains ridge regression, the Gaussian MLP, the GRU and the Transformer with 2, 6 and 12 h of
history (K = 8, 24, 48) on the same patient splits and seeds. All history lengths are scored on
the same test windows: forecast starts that have 12 h of gap-free glucose before them, so a
difference between K values is not a difference in which windows are scored.

As a check, ridge regression with K = 8 is also fitted on the standard window set; it must
reproduce results/paper1_advanced.json exactly (ridge has no random parts).

    python paper1/p1_history.py --start 0 --seeds 8 --out results/paper1_history.json
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import p1_experiments as P
from p1_experiments import D, torch, nn, RidgeAR, GaussMLP, train_gauss, train_point, mlp, errors, mg, H, ROOT
from p1_experiments import pack, split, load_all
import p1_advanced as A

KS = (8, 24, 48)
KMAX = max(KS)


# ------------------------------------------------------------------ windows

def long_windows(rec, stride, ks=KS):
    """Windows whose forecast start has KMAX steps of gap-free glucose before it.
    Returns {K: X_K}, Y and the diabetes type, for the same forecast starts for every K."""
    g, i, c = rec["glucose"], rec["insulin"], rec["carbs"]
    Xs = {k: [] for k in ks}; Y = []
    for t in range(KMAX, len(g) - H + 1, stride):
        if np.isnan(g[t - KMAX:t + H]).any():
            continue
        for k in ks:
            Xs[k].append(D.encode_context(g[t - k:t], i[t - k:t], c[t - k:t], i[t:t + H], c[t:t + H]))
        Y.append((g[t:t + H] - D.G_MEAN) / D.G_SCALE)
    return {k: np.asarray(v, np.float32).reshape(len(Y), 3 * k + 2 * H) for k, v in Xs.items()}, \
        np.asarray(Y, np.float32).reshape(len(Y), H)


def long_pack(recs, stride, ks=KS):
    xs = {k: [] for k in ks}; ys, ts = [], []
    for r in recs:
        X, Y = long_windows(r, stride, ks)
        if len(Y):
            for k in ks:
                xs[k].append(X[k])
            ys.append(Y); ts += [r["dtype"]] * len(Y)
    return {k: np.concatenate(v) for k, v in xs.items()}, np.concatenate(ys), np.asarray(ts)


# ------------------------------------------------------------------ models with K steps of history

class TransformerK(A.TransformerGauss):
    """p1_advanced.TransformerGauss with K steps of history in place of the fixed 8."""

    def __init__(self, k, d=48, heads=4, layers=2):
        super().__init__(d, heads, layers)
        self.k = k
        self.pos = nn.Parameter(torch.randn(1, k, d) * 0.02)

    def forward(self, x):
        k = self.k
        seq = torch.stack([x[:, :k], x[:, k:2 * k], x[:, 2 * k:3 * k]], -1)
        h = self.enc(self.inp(seq) + self.pos)
        m, ls = self.head(torch.cat([h[:, -1], h.mean(1), x[:, 3 * k:]], -1)).chunk(2, -1)
        return m, ls.clamp(-6, 2)


class GRUK(P.GRUForecaster):
    """p1_experiments.GRUForecaster with K steps of history."""

    def __init__(self, k, hidden=64):
        super().__init__(hidden)
        self.k = k

    def forward(self, x):
        k = self.k
        seq = torch.stack([x[:, :k], x[:, k:2 * k], x[:, 2 * k:3 * k]], -1)
        _, h = self.gru(seq)
        return self.head(torch.cat([h[-1], x[:, 3 * k:]], -1))


def mean_pred(net, X, bs=4096):
    with torch.no_grad():
        out = [net(torch.as_tensor(X[b:b + bs])) for b in range(0, len(X), bs)]
    out = [o[0] if isinstance(o, tuple) else o for o in out]
    return mg(torch.cat(out).numpy())


def score(pred, Y, T):
    out = errors(pred, Y)
    e = pred[:, P.STEP[60]] - mg(Y)[:, P.STEP[60]]
    for dt in ("T1DM", "T2DM"):
        mk = T == dt
        out[f"rmse_60_{dt}"] = float(np.sqrt((e[mk] ** 2).mean())) if mk.any() else float("nan")
    return out


MODELS = ("ridge", "gauss_mlp", "gru", "transformer")


def train(name, k, Xtr, Ytr, seed, E):
    torch.manual_seed(seed)
    if name == "ridge":
        r = RidgeAR(lam=5.0).fit(Xtr, Ytr)
        return lambda X: mg(r.predict(X))
    if name == "gauss_mlp":
        net = train_gauss(GaussMLP(ctx_dim=3 * k + 2 * H), Xtr, Ytr, E, seed)
    elif name == "gru":
        net = train_point(GRUK(k), Xtr, Ytr, epochs=E, seed=seed)
    elif name == "transformer":
        net = A.fit(TransformerK(k), Xtr, Ytr, A.gauss_loss, E, seed, lr=1e-3)
    net.eval()
    return lambda X: mean_pred(net, X)


def run_seed(recs, seed, cfg, models=MODELS, ks=KS):
    t0 = time.time()
    sp = split(recs, seed)
    Xtr, Ytr, _ = long_pack(sp["train"], cfg["stride"], ks)
    Xte, Yte, Tte = long_pack(sp["test"], cfg["stride"], ks)
    res = dict(seed=seed, n_windows=dict(train=len(Ytr), test=len(Yte)), models={})
    # reproduction check: ridge, 2 h, the standard windows of the main benchmark
    Xs, Ys, _ = pack(sp["train"], cfg["stride"]); Xst, Yst, Tst = pack(sp["test"], cfg["stride"])
    res["ridge_standard_windows"] = score(mg(RidgeAR(lam=5.0).fit(Xs, Ys).predict(Xst)), Yst, Tst)
    res["n_windows"]["standard_test"] = len(Yst)
    for name in models:
        res["models"][name] = {}
        for k in ks:
            t = time.time()
            f = train(name, k, Xtr[k], Ytr, seed, cfg["epochs"])
            row = score(f(Xte[k]), Yte, Tte); row["seconds"] = round(time.time() - t, 1)
            res["models"][name][str(k)] = row
            print(f"  seed {seed} {name:12s} K={k:2d}  rmse60={row['rmse_60']:5.2f}  "
                  f"rmse120={row['rmse_120']:5.2f}  ({row['seconds']}s)", flush=True)
    print(f"  seed {seed} done in {time.time() - t0:.0f}s", flush=True)
    return res


CFG = dict(epochs=25, stride=2, ks=list(KS))
QUICK = dict(epochs=2, stride=6, ks=list(KS))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "results" / "paper1_history.json"))
    a = ap.parse_args()
    cfg = QUICK if a.quick else CFG
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    recs = load_all(a.data)
    print(f"history follow-up on {len(recs)} records; config {cfg}", flush=True)
    runs = []
    for s in range(a.start, a.start + a.seeds):
        runs.append(run_seed(recs, s, cfg))
        with open(a.out, "w") as f:
            json.dump(dict(config=cfg, models=list(MODELS), runs=runs), f, indent=1)
    print(f"wrote {a.out} ({len(runs)} seeds)")


if __name__ == "__main__":
    main()
