"""Prose for the extended benchmark. Every number comes from the result files. Directional claims are checked
against the data with `claim()`, which stops the build if the data contradict the sentence."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from common import c, m, wil, pv, dz, table
import adv_tables as AT

NM = {"ridge": "ridge regression", "gru": "the GRU", "gauss_mlp": "the Gaussian MLP", "transformer": "the Transformer",
      "cqr": "the quantile network", "twin": "the CVAE twin", "diffusion": "the diffusion twin",
      "hybrid": "the ridge + CVAE hybrid", "hybrid_diffusion": "the ridge + diffusion hybrid",
      "tf_cvae": "the Transformer + CVAE hybrid", "tf_diffusion": "the Transformer + diffusion hybrid"}
DISC = ["ridge", "gru", "gauss_mlp", "transformer", "cqr"]
GH = ("gauss_mlp", "transformer")                      # Gaussian-head models
DIF = ("diffusion", "hybrid_diffusion", "tf_diffusion")
CV = ("twin", "hybrid", "tf_cvae")
SHORT5 = ("diffusion", "hybrid_diffusion", "tf_diffusion", "hybrid", "tf_cvae")   # generator-based models that under-cover most


def claim(cond, msg):
    if not cond:
        raise AssertionError("narrative claim contradicted by the data: " + msg)


def span(vals, p=1, unit=""):
    lo, hi = min(vals), max(vals)
    return f"about {lo:.{p}f}{unit}" if f"{lo:.{p}f}" == f"{hi:.{p}f}" else f"{lo:.{p}f} to {hi:.{p}f}{unit}"


def adv_narrative(A, R, HY, LAT, g, h):
    T = {}
    a = AT.getter(A)
    n = len(A)
    mean = lambda v: float(np.nanmean(v))
    M = lambda k, *p: mean(a(k, *p))
    cnt = lambda x, y: int((np.asarray(x, float) < np.asarray(y, float)).sum())      # splits in which x is lower than y
    rm = lambda k: a(k, "accuracy", "rmse_60")
    cr = lambda k: a(k, "prob", "crps_60")
    en = lambda k: a(k, "realism", "energy")
    lag = lambda k: a(k, "realism", "lag1_sampled")
    ISc = lambda k: a(k, "interval_conf", "interval_score")
    au = lambda k: a(k, "hypo", "auroc")
    br = lambda k: a(k, "hypo", "brier")
    ec = lambda k: a(k, "hypo", "ece")
    lag_real = M("gauss_mlp", "realism", "lag1_real")

    # ----------------------------------------------------------------- accuracy and distributions
    lo_d = min(M(k, "accuracy", "rmse_60") for k in DISC); hi_d = max(M(k, "accuracy", "rmse_60") for k in DISC)
    best_d = min(DISC, key=lambda k: M(k, "accuracy", "rmse_60"))
    claim(hi_d - lo_d < 1.5, "the five discriminative models should lie within 1.5 mg/dL at 60 minutes")
    claim(M("twin", "accuracy", "rmse_60") - hi_d > 3, "the CVAE twin should be clearly worse than the discriminative models")
    claim(M("diffusion", "accuracy", "rmse_60") - hi_d < 1.0, "the diffusion twin should be in line with the discriminative models")
    pt_tr = wil(rm("transformer"), rm("ridge")); pt_tg = wil(rm("transformer"), rm("gru"))
    d_tr = M("transformer", "accuracy", "rmse_60") - M("ridge", "accuracy", "rmse_60")
    d_tg = M("transformer", "accuracy", "rmse_60") - M("gru", "accuracy", "rmse_60")
    claim(d_tr < 0 and d_tg > 0, "the Transformer should be slightly better than ridge regression and slightly worse than the GRU")
    gain_best = M("ridge", "accuracy", "rmse_60") - M(best_d, "accuracy", "rmse_60")
    cr_best = min(("gauss_mlp", "transformer", "twin", "diffusion", "hybrid", "hybrid_diffusion", "tf_cvae", "tf_diffusion"), key=lambda k: M(k, "prob", "crps_60"))
    is_best = min(AT.ORDER[2:], key=lambda k: M(k, "interval_conf", "interval_score"))
    covs = [M(k, "interval_conf", "coverage") for k in AT.ORDER if np.isfinite(M(k, "interval_conf", "coverage"))]
    isc_group = [M(k, "interval_conf", "interval_score") for k in GH + DIF]
    T["adv_acc_text"] = (
        f"Table~\\ref{{tab:adv_acc}} compares eleven models. Persistence and the plain MLP of the first round are not repeated. The first result is that point accuracy has "
        f"largely saturated. Ridge regression, the GRU, the Gaussian MLP, the Transformer and the quantile network all had "
        f"a 60-minute RMSE between {lo_d:.1f} and {hi_d:.1f} mg/dL, and {NM[best_d]} was nominally the best, {gain_best:.1f} mg/dL "
        f"({100 * gain_best / M('ridge', 'accuracy', 'rmse_60'):.1f}\\%) ahead of ridge regression. The Transformer, "
        f"the model most often expected to win, was {abs(d_tr):.2f} mg/dL below ridge regression ({pv(pt_tr)}; "
        f"lower in {cnt(rm('transformer'), rm('ridge'))} of {n} splits) and {abs(d_tg):.2f} mg/dL above the GRU ({pv(pt_tg)}). "
        f"Simple models are known to be hard to beat on short series~\\cite{{Zeng2023}}. Here the history is "
        f"only eight steps long and most of the remaining error comes from what the record does not contain, such as unlogged "
        f"meals and activity, so extra capacity has little to work with. Twelve hours of history instead of two "
        f"helped the GRU and the Transformer a little further, mainly for type 2 patients (Section~\\ref{{sec:hist}}).\n\n"
        f"The second result concerns the generators. The plain CVAE twin was the outlier, with an RMSE of "
        f"{c(rm('twin'))} mg/dL. The diffusion twin, which has the same inputs and no linear base, reached {c(rm('diffusion'))} mg/dL, "
        f"in line with the discriminative models and lower than the CVAE in {cnt(rm('diffusion'), rm('twin'))} of {n} splits. Its CRPS "
        f"({c(cr('diffusion'))} mg/dL) was within {M('diffusion','prob','crps_60') - M(cr_best,'prob','crps_60'):.2f} mg/dL of the best value, "
        f"{c(cr(cr_best))} for {NM[cr_best]}. The accuracy penalty of the CVAE is therefore a property of that generator and "
        f"not of generative twins in general. A linear base repaired much of it: the ridge + CVAE hybrid reached "
        f"{c(rm('hybrid'))} mg/dL and the Transformer + CVAE hybrid {c(rm('tf_cvae'))}. For diffusion the base made little difference "
        f"({c(rm('hybrid_diffusion'))} with ridge and {c(rm('tf_diffusion'))} with the Transformer). After split-conformal correction "
        f"every model covered between {min(covs):.3f} and {max(covs):.3f} of the test values. The interval score separated them more: "
        f"it was lowest for {NM[is_best]} ({c(ISc(is_best))} mg/dL) and highest for the CVAE twin ({c(ISc('twin'))}). The Gaussian-head "
        f"models and the diffusion models were close to each other, between {min(isc_group):.0f} and {max(isc_group):.0f} mg/dL.")
    T["adv_acc_numbers"] = dict(lo_d=lo_d, hi_d=hi_d)

    # ----------------------------------------------------------------- risk and realism
    au_lo = min(M(k, "hypo", "auroc") for k in AT.ORDER); au_hi = max(M(k, "hypo", "auroc") for k in AT.ORDER)
    au_best = max(AT.ORDER, key=lambda k: M(k, "hypo", "auroc"))
    au_worst = min(AT.ORDER, key=lambda k: M(k, "hypo", "auroc"))
    sens = lambda k: M(k, "hypo", "sens_at_spec90")
    claim(all(M(k, "realism", "lag1_sampled") < 0 for k in GH), "Gaussian-head samples should have negative lag-one autocorrelation")
    claim(all(M(k, "realism", "energy") < min(M(x, "realism", "energy") for x in GH) / 2 for k in DIF),
          "diffusion samples should be at least twice as close to real trajectories as Gaussian-head samples")
    claim(all(M(k, "realism", "energy") < min(M(x, "realism", "energy") for x in GH) / 2 for k in ("hybrid", "tf_cvae")),
          "the CVAE hybrids should be at least twice as close to real trajectories as Gaussian-head samples")
    claim(all(0 < M(k, "realism", "lag1_sampled") < lag_real for k in CV), "CVAE draws should be smoother than Gaussian-head draws but rougher than real traces")
    claim(all(M(k, "realism", "lag1_sampled") > lag_real for k in DIF), "diffusion draws should be smoother than real traces")
    en_best = min(("twin", "diffusion", "hybrid", "hybrid_diffusion", "tf_cvae", "tf_diffusion"), key=lambda k: M(k, "realism", "energy"))
    p_en = wil(en("hybrid_diffusion"), en("diffusion"))
    p_ed = wil(en("diffusion"), en("hybrid"))
    claim(M("transformer", "hypo", "auroc") > M("diffusion", "hypo", "auroc"), "the Transformer should rank hypoglycaemia better than the diffusion twin")
    claim(max(M(k, "hypo", "brier") for k in DIF) < min(M(k, "hypo", "brier") for k in GH), "diffusion models should have lower Brier scores than the Gaussian-head models")
    claim(max(M(k, "hypo", "ece") for k in DIF) < min(M(k, "hypo", "ece") for k in GH), "diffusion models should have lower ECE than the Gaussian-head models")
    claim(M("transformer", "hypo", "ece") > M("gauss_mlp", "hypo", "ece") - 0.003, "the Transformer should be no better calibrated than the Gaussian MLP")
    claim(all(abs(M(k, "realism_latent", "energy") - M(k, "realism", "energy")) < 0.3 for k in CV),
          "latent-only and whole CVAE draws should be about equally far from real trajectories")
    l1, l2 = M("gauss_mlp", "realism", "lag1_sampled"), M("transformer", "realism", "lag1_sampled")
    lag_gh_txt = (f"an autocorrelation of {l1:.2f} (the same for both models)" if f"{l1:.2f}" == f"{l2:.2f}"
                  else f"autocorrelations of {l1:.2f} and {l2:.2f}")
    all_split = all(cnt(br(k), br(x)) == n and cnt(ec(k), ec(x)) == n for k in DIF for x in GH)
    claim(all_split, "every diffusion model should have lower Brier score and ECE than both Gaussian-head models in every split")
    # Figure tradeoff sentence: accuracy groups and realism order
    claim(max(AT.ORDER, key=lambda k: M(k, "accuracy", "rmse_60")) == "twin", "the plain CVAE twin should be the least accurate model")
    claim(all(M(k, "accuracy", "rmse_60") < hi_d + 1.0 for k in DIF + ("hybrid", "tf_cvae")),
          "diffusion models and CVAE hybrids should be within 1 mg/dL of the discriminative models")
    claim(max(M(k, "realism", "energy") for k in DIF + ("hybrid", "tf_cvae")) < M("twin", "realism", "energy")
          < min(M(k, "realism", "energy") for k in GH), "the plain CVAE twin should lie between the two groups in realism")
    n_au = cnt(au("diffusion"), au("transformer"))
    claim(n_au == n, "the Transformer should have the higher AUROC than the diffusion twin in every split")
    T["adv_risk_text"] = (
        f"Discrimination of hypoglycaemia was high for every model (Table~\\ref{{tab:adv_risk}}). AUROC ran from "
        f"{au_lo:.3f} for {NM[au_worst]} to {au_hi:.3f} for {NM[au_best]}, and sensitivity at 90\\% specificity from "
        f"{min(sens(k) for k in AT.ORDER):.2f} to {max(sens(k) for k in AT.ORDER):.2f}. The generative twins did not beat the "
        f"discriminative models on ranking: the Transformer reached {c(au('transformer'), 3)} and the diffusion twin {c(au('diffusion'), 3)}.\n\n"
        f"The probabilities were a different matter. The Gaussian MLP and the Transformer, whose samples are independent from step to step, "
        f"had Brier scores of {c(br('gauss_mlp'), 3)} and {c(br('transformer'), 3)} and ECEs of {c(ec('gauss_mlp'), 3)} and {c(ec('transformer'), 3)}. "
        f"The three diffusion models were better on both counts in each of the {n} splits, with Brier scores of {span([M(k, 'hypo', 'brier') for k in DIF], 3)} and ECEs of "
        f"{span([M(k, 'hypo', 'ece') for k in DIF], 3)} (Figure~\\ref{{fig:calib}}b). The Transformer ranked best, but its probabilities were no "
        f"better calibrated than the Gaussian MLP's. A plausible reason for the gap is that hypoglycaemia within an hour is a statement about a whole "
        f"trajectory, any one of four steps below 70 mg/dL. A model that draws each step independently can get the marginal distributions right "
        f"and the joint probability wrong. Section~\\ref{{sec:fu}} tests this directly.\n\n"
        f"The sharpest difference is in the trajectories themselves. Real 15-minute increments have a lag-one autocorrelation of "
        f"{lag_real:.2f}. A single predictive draw from the Gaussian MLP or the Transformer has {lag_gh_txt}, because each step is sampled independently, and its energy "
        f"distance to real trajectories is {c(en('gauss_mlp'), 2)} and {c(en('transformer'), 2)}. For the diffusion twin the two numbers are {c(lag('diffusion'), 2)} and "
        f"{c(en('diffusion'), 2)}, for the ridge + diffusion hybrid {c(lag('hybrid_diffusion'), 2)} and {c(en('hybrid_diffusion'), 2)}, and for the "
        f"Transformer + diffusion hybrid {c(lag('tf_diffusion'), 2)} and {c(en('tf_diffusion'), 2)}. The CVAE family adds independent noise at "
        f"every step as well. Its draws are smoother than the Gaussian-head ones but rougher than real traces (autocorrelation {span([M(k, 'realism', 'lag1_sampled') for k in CV], 2)}), "
        f"with energy distances of {c(en('twin'), 2)} for the plain twin, {c(en('hybrid'), 2)} for the ridge + CVAE hybrid and {c(en('tf_cvae'), 2)} "
        f"for the Transformer + CVAE hybrid. Latent-only draws from the CVAE models were no closer to real trajectories than whole draws "
        f"({c(a('hybrid','realism_latent','energy'), 2)} for the ridge + CVAE hybrid against {c(en('hybrid'), 2)}), so the observation noise that "
        f"whole draws add did not cost them realism. This qualifies a statement in the earlier results: latent-only CVAE scenarios are far "
        f"closer to real glucose than Gaussian-head samples, and diffusion samples are at least as close. {NM[en_best].capitalize()} had the lowest "
        f"energy distance, but the margins among the diffusion models and the CVAE hybrids were small next to the spread across splits. "
        f"Adding a ridge base moved the energy distance of the diffusion samples from {m(en('diffusion'), 2)} to {m(en('hybrid_diffusion'), 2)} "
        f"({pv(p_en)}; lower in {cnt(en('hybrid_diffusion'), en('diffusion'))} of {n} splits), and the diffusion twin was closer to real "
        f"trajectories than the ridge + CVAE hybrid in {cnt(en('diffusion'), en('hybrid'))} of {n} splits ({pv(p_ed)}). "
        f"Figure~\\ref{{fig:tradeoff}} sets this distance against point accuracy for every model. The Gaussian-head models are accurate "
        f"but far from real trajectories, the plain CVAE twin is the least accurate and lies between the two groups in realism, and "
        f"the diffusion models and the CVAE hybrids are both accurate and close to real trajectories. "
        f"Figure~\\ref{{fig:scen_adv}} shows the difference that the numbers summarise: the Transformer's samples zigzag around a smooth mean, "
        f"whereas the diffusion samples are smooth and fan out into rising, flat and falling courses.")
    T["adv_risk_numbers"] = dict(au_lo=au_lo, au_hi=au_hi)

    # ----------------------------------------------------------------- calibration
    raw90 = lambda k: float(np.mean([r["models"][k]["calibration"]["0.9"] for r in A]))
    Qm = lambda k: M(k, "interval_conf", "Q")
    close5 = ("gauss_mlp", "transformer", "cqr", "twin")
    claim(all(raw90(k) < 0.9 for k in AT.SAMPLERS + ("cqr",)), "every raw 90% interval should under-cover")
    claim(max(raw90(k) for k in SHORT5) < min(raw90(k) for k in close5), "the five diffusion and hybrid models should under-cover more than the other four")
    claim(min(Qm(k) for k in SHORT5) > max(Qm(k) for k in close5), "the five diffusion and hybrid models should need larger conformal margins")
    T["cal_text"] = (
        f"Before correction, the 90\\% intervals at 60 minutes were too narrow for every model (Figure~\\ref{{fig:calib}}a). Coverage was "
        f"between {min(raw90(k) for k in close5):.2f} and {max(raw90(k) for k in close5):.2f} for the Gaussian MLP, the Transformer, the quantile "
        f"network and the plain CVAE twin, and lower, between {min(raw90(k) for k in SHORT5):.2f} and {max(raw90(k) for k in SHORT5):.2f}, for the "
        f"diffusion twin and the four hybrids. The conformal margin added to each end of the interval followed a similar order: about "
        f"{Qm('gauss_mlp'):.1f} and {Qm('transformer'):.1f} mg/dL for the Gaussian MLP and the Transformer, {Qm('cqr'):.1f} for the quantile "
        f"network, {Qm('twin'):.1f} for the plain twin and {min(Qm(k) for k in SHORT5):.1f} to {max(Qm(k) for k in SHORT5):.1f} mg/dL for the other five. "
        f"The hybrids fit their generators to in-sample residuals of the base, which understate its error on new patients, but the diffusion "
        f"twin has no base and under-covers about as much, so that cannot be the whole explanation; a follow-up with cross-fitted "
        f"residuals (Section~\\ref{{sec:cf}}) confirmed that it explains only a small part. After correction every model covered "
        f"between {min(covs):.3f} and {max(covs):.3f} of the test values (Table~\\ref{{tab:adv_acc}}), so a generative twin can be "
        f"made usable at a given level, and the size of the correction is worth reporting with it.")

    # ----------------------------------------------------------------- subgroups and ranges
    t1 = lambda k: M(k, "rmse_60_T1DM"); t2 = lambda k: M(k, "rmse_60_T2DM")
    cov1 = lambda k: M(k, "interval_conf", "coverage_T1DM"); cov2 = lambda k: M(k, "interval_conf", "coverage_T2DM")
    claim(all(t1(k) > t2(k) for k in AT.ORDER), "type 1 errors should exceed type 2 errors for every model")
    hyp = lambda k: M(k, "rmse_60_hypo"); eu = lambda k: M(k, "rmse_60_eu"); hy_ = lambda k: M(k, "rmse_60_hyper")
    claim(all(hy_(k) > eu(k) for k in AT.ORDER), "errors above 180 mg/dL should exceed errors in range")
    rho = float(spearmanr([t1(k) for k in AT.ORDER], [t2(k) for k in AT.ORDER])[0])
    claim(rho > 0.6, "the model ranking should be similar for type 1 and type 2 patients")
    covgap = [cov2(k) - cov1(k) for k in AT.ORDER if np.isfinite(cov1(k))]
    T["sub_text"] = (
        f"Errors were larger for type 1 than for type 2 patients for every model (Table~\\ref{{tab:sub}}): "
        f"the 60-minute RMSE of {NM[best_d]} was {t1(best_d):.1f} mg/dL for type 1 and {t2(best_d):.1f} for type 2. The ranking of the "
        f"models was much the same in the two groups (Spearman correlation {rho:.2f}), so the gaps between models reported above do not hide a subgroup in which "
        f"one model is better. Accuracy also depends on the glycaemic range of the value being predicted. For observed values above "
        f"180 mg/dL the RMSE of {NM[best_d]} was {hy_(best_d):.1f} mg/dL, in range {eu(best_d):.1f}, and below 70 mg/dL {hyp(best_d):.1f}. "
        f"Part of that pattern is mechanical, because stratifying on the observed value puts the windows in which the forecast regressed "
        f"toward the mean into the tails. The low range is the one that matters for safety, and the sample there is small. After the pooled "
        f"conformal correction, coverage was lower for type 1 patients than for type 2 patients in {sum(x > 0 for x in covgap)} of "
        f"{len(covgap)} models, by {min(covgap):.3f} to {max(covgap):.3f}. As in the core results, the type 1 group is more variable and "
        f"the type 2 patients dominate the calibration set. The next subsection calibrates each type separately.")

    # ----------------------------------------------------------------- ablation
    ab = lambda k, f="rmse_60": [r["ablation"][k][f] for r in A]
    names_ab = ("no_insulin", "no_meals", "no_planned", "glucose_only")
    d_ab = {k: mean(ab(k)) - mean(ab("full")) for k in names_ab}
    d_abr = {k: mean(ab(k, "ridge_rmse_60")) - mean(ab("full", "ridge_rmse_60")) for k in names_ab}
    p_ab = {k: wil(ab(k), ab("full")) for k in d_ab}
    claim(all(d_ab[k] > -0.2 and d_abr[k] > -0.2 for k in names_ab) and max(d_ab.values()) < 1.5, "removing inputs should cost less than 1.5 mg/dL and never help by more than 0.2")
    claim(all(abs(d_ab[k] - d_abr[k]) < 0.15 for k in names_ab), "ridge regression should react to the ablations like the hybrid twin")
    T["abl_text"] = (
        f"Removing inputs showed how little the models lean on the logged treatment (Table~\\ref{{tab:abl}}). Without insulin "
        f"the hybrid twin's 60-minute RMSE changed by {d_ab['no_insulin']:+.2f} mg/dL ({pv(p_ab['no_insulin'])}), without meals by "
        f"{d_ab['no_meals']:+.2f} ({pv(p_ab['no_meals'])}), without the planned inputs by {d_ab['no_planned']:+.2f} "
        f"({pv(p_ab['no_planned'])}), and from glucose history alone by {d_ab['glucose_only']:+.2f} ({pv(p_ab['glucose_only'])}). Ridge "
        f"regression behaved the same way ({d_abr['no_insulin']:+.2f}, {d_abr['no_meals']:+.2f}, {d_abr['no_planned']:+.2f} and {d_abr['glucose_only']:+.2f}). "
        f"The hybrid rows of Tables~\\ref{{tab:abl}} and~\\ref{{tab:size}} are means of 32 draws, so they "
        f"sit about {mean(ab('full')) - M('hybrid', 'accuracy', 'rmse_60'):.1f} mg/dL above the 64-draw value in Table~\\ref{{tab:adv_acc}}, and "
        f"they should be compared with one another and not with ridge regression. Insulin entries are sparse and coarse in these records, "
        f"meals have no carbohydrate amounts, and the horizon is two hours, so most of what the models know comes from the glucose trace. "
        f"This is also a warning about what the twin has learned: a model that forecasts almost as well without the insulin channel "
        f"cannot be expected to say what a different dose would do.")
    sz = lambda f, k: [r["train_size"][str(f)][k] if k == "ridge_rmse_60" else r["train_size"][str(f)]["hybrid"][k] for r in A]
    fr = [float(f) for f in A[0]["train_size"]]
    full_h = [r["ablation"]["full"]["rmse_60"] for r in A]; full_r = [r["models"]["ridge"]["accuracy"]["rmse_60"] for r in A]
    small = fr[0]
    gaps_sz = [mean(sz(f, "rmse_60")) - mean(sz(f, "ridge_rmse_60")) for f in fr] + [mean(full_h) - mean(full_r)]
    sampling_gap = mean(full_h) - M("hybrid", "accuracy", "rmse_60")
    claim(min(gaps_sz) > 0, "the hybrid twin should stay behind ridge regression at every training size")
    T["size_text"] = (
        f"Accuracy depended weakly on the number of training patients (Table~\\ref{{tab:size}}, Figure~\\ref{{fig:abl}}b). "
        f"Ridge regression trained on {int(round(100 * small))}\\% of the training patients had a 60-minute RMSE of "
        f"{m(sz(small, 'ridge_rmse_60'))} mg/dL, against {m(full_r)} with all of them. The hybrid twin went from "
        f"{m(sz(small, 'rmse_60'))} to {m(full_h)} mg/dL, a gain of {mean(sz(small, 'rmse_60')) - mean(full_h):.2f} mg/dL. "
        f"The hybrid twin stayed {span(gaps_sz)} mg/dL behind ridge regression at every size, so there is no sign "
        f"that it catches up with more data. That gap is about the size of the sampling noise in a point forecast made from 32 draws: "
        f"the same trained hybrid scored {sampling_gap:.1f} mg/dL worse with 32 draws than with the 64 of Table~\\ref{{tab:adv_acc}}. "
        f"With so few type 1 patients, the subsets contain very few of them, and the results for that group should be read with care.")

    # ----------------------------------------------------------------- cost
    L = lambda k, f="latency_ms": LAT[k][f]
    claim(L("diffusion") > 3 * L("twin"), "diffusion sampling should cost several times the CVAE")
    T["lat_text"] = (
        f"The models differ widely in cost (Table~\\ref{{tab:lat}}). Drawing 32 scenarios for one window took {L('twin'):.2f} ms with the "
        f"CVAE, {L('transformer'):.2f} ms with the Transformer and {L('diffusion'):.2f} ms with the diffusion twin, which runs its "
        f"network 15 times per draw. These timings come from a separate benchmark of all models on an otherwise idle CPU, so the CVAE's time differs from the {float(np.mean(g('edge', 'twin', 'ms'))):.2f} ms of Table~\\ref{{tab:edge}}, which was measured inside the training runs while other runs shared the machine. The Transformer + diffusion hybrid, which needs both networks, took {L('tf_diffusion'):.2f} ms. All of "
        f"forecasters ({L('ridge'):.3f} ms for ridge regression) are far cheaper, and a diffusion sampler would be the part to compress. "
        f"Section~\\ref{{sec:fu}} tries fewer sampling steps. I did not try a distilled sampler.")
    return T


def adv_framing(A, R, HY, LAT, g, h, T):
    """Introduction paragraph, abstract, discussion and conclusion. All numbers are read from the result files and the
    directional statements are checked with claim()."""
    F = {}
    a = AT.getter(A); n = len(A)
    mean = lambda v: float(np.nanmean(v))
    M = lambda k, *p: mean(a(k, *p))
    cnt = lambda x, y: int((np.asarray(x, float) < np.asarray(y, float)).sum())
    rm = lambda k: M(k, "accuracy", "rmse_60")
    lo_d, hi_d = T["adv_acc_numbers"]["lo_d"], T["adv_acc_numbers"]["hi_d"]
    lag_real = M("gauss_mlp", "realism", "lag1_real")
    en = lambda k: M(k, "realism", "energy")
    lag = lambda k: M(k, "realism", "lag1_sampled")
    en_g = mean([en(k) for k in GH]); lag_g = mean([lag(k) for k in GH])
    claim(en_g / en("diffusion") > 3, "diffusion samples should be several times closer to real trajectories than Gaussian-head samples")
    claim(lag("diffusion") > lag_real > 0, "diffusion samples should be smoother than real traces")
    winners = [min(DISC, key=lambda k: a(k, "accuracy", "rmse_60")[i]) for i in range(n)]
    n_win = len(set(winners))
    order_txt = ("which of them comes first changes from split to split" if n_win >= 2 else
                 f"{NM[winners[0]]} was first in every split")
    best_d = min(DISC, key=lambda k: rm(k))
    gain_best = rm("ridge") - rm(best_d)
    d_tr = rm("transformer") - rm("ridge")
    d_tf_c = rm("tf_cvae") - rm("hybrid"); d_tf_d = rm("tf_diffusion") - rm("hybrid_diffusion")
    claim(d_tf_c < 0 and d_tf_d < 0 and abs(d_tf_c) < 1.0 and abs(d_tf_d) < 1.0, "the Transformer base should help by less than 1 mg/dL")
    claim(rm("hybrid") < rm("twin") - 3, "a ridge base should repair most of the CVAE penalty")
    claim(abs(rm("diffusion") - rm("hybrid_diffusion")) < 1.0, "a base should matter little for diffusion accuracy")

    P = lambda k: g("personalisation", k)
    pop, p4 = P("population"), P("4d")
    claim(mean(p4) > mean(pop) - 0.3, "fine-tuning should not have improved the forecast by more than 0.3 mg/dL")
    E = lambda k, f: g("edge", k, f)
    claim(mean(E("twin_int8", "ms")) > 0.9 * mean(E("twin", "ms")), "int8 should not have sped up inference")
    claim(mean(E("twin_int8", "kb")) < 0.6 * mean(E("twin", "kb")), "int8 should have reduced size")
    Fd = lambda reg, s_: [r["federated"][reg][s_] for r in R]
    t2c = ["T2DM-1", "T2DM-2", "T2DM-3"]
    claim(mean([mean(Fd("local_only", s_)) - mean(Fd("fedavg_personalised", s_)) for s_ in t2c]) > 0.5, "federation should have helped the type 2 clients")
    claim(mean(Fd("fedavg_personalised", "T1DM")) - mean(Fd("local_only", "T1DM")) > -0.5, "federation should not have helped the type 1 client")
    claim(max(AT.ORDER, key=lambda k: M(k, "hypo", "auroc")) == "transformer", "the Transformer should have the highest AUROC")
    claim(M("transformer", "hypo", "ece") > M("diffusion", "hypo", "ece"), "the Transformer should have a larger ECE than the diffusion twin")
    runtorun = {
        "twin": (np.abs(np.array(g("realism", "twin", "energy")) - np.array(a("twin", "realism", "energy"))),
                 np.abs(np.array(g("accuracy", "twin", "rmse_60")) - np.array(a("twin", "accuracy", "rmse_60")))),
        "gauss_mlp": (np.abs(np.array(g("realism", "gauss_mlp", "energy")) - np.array(a("gauss_mlp", "realism", "energy"))),
                      np.abs(np.array(g("accuracy", "gauss_mlp", "rmse_60")) - np.array(a("gauss_mlp", "accuracy", "rmse_60")))),
    }
    rr_en = {k: float(v[0].mean()) for k, v in runtorun.items()}
    rr_rm = {k: float(v[1].mean()) for k, v in runtorun.items()}
    claim(rr_en["twin"] > 2 * rr_en["gauss_mlp"], "the CVAE energy distance should vary more between training runs than the Gaussian MLP's")
    claim(max(rr_rm.values()) < 1.0, "RMSE should be reproducible across the two training runs to within 1 mg/dL on average")
    F["run_variability"] = (rr_en, rr_rm)

    # follow-up (p1_realism_check.py): where does the plain twin's run-to-run change in energy distance come from?
    RC = json.load(open(Path(__file__).resolve().parents[2] / "results" / "paper1_realism_check.json"))["runs"]
    S = lambda k: np.array([r["summary"][k] for r in RC])
    nrc = len(RC)
    ts, gs, tt, gt = S("twin_scoring"), S("gauss_scoring"), S("twin_training"), S("gauss_training")
    t0 = np.array([np.mean(r["twin"]["init_0"]) for r in RC])          # same initialisation as the long run
    tl, tk = S("twin_long_mean"), S("twin_kl_mean")
    claim(all(r["beta"] == RC[0]["beta"] for r in RC), "the text assumes the grid chose the same KL weight on every split")
    claim((ts > gs).sum() >= nrc - 1, "scoring should move the twin more than the Gaussian MLP")
    claim(ts.mean() > 0.8 * rr_en["twin"], "scoring noise alone should be about the size of the run-to-run change")
    claim(abs(tt.mean() - gt.mean()) < 0.15, "retraining should move both models by about the same amount")
    claim(2 <= (tl < t0).sum() <= nrc - 2 and abs(tl.mean() - t0.mean()) < 0.2, "the longer schedule should not change the energy distance consistently")
    claim((tk > 3 * S("twin_mean")).all(), "the other KL weight should be much worse on every split")
    rc_text = (
        f"That contrast is not like for like. Because of the order in which the main experiment drew its random subsets, the Gaussian "
        f"MLP was scored on the same windows in both runs and the twin on different ones. A follow-up on the same splits scored every "
        f"model on ten random subsets of windows, each with fresh draws. Between two such scorings of one trained model the twin moved by "
        f"{ts.mean():.2f} on average and the Gaussian MLP by {gs.mean():.2f} (more for the twin in {int((ts > gs).sum())} of {nrc} splits, "
        f"{pv(wil(ts, gs))}), so scoring alone produces a change of the size seen between the two runs. Retrained from other "
        f"initialisations and averaged over the ten subsets, the twin moved by {tt.mean():.2f} and the Gaussian MLP by {gt.mean():.2f} "
        f"(more for the twin in {int((tt > gt).sum())} of {nrc} splits): retraining adds about as much to one as to the other. Training "
        f"for 50 epochs instead of 25 from the same initialisation gave {tl.mean():.2f} against {t0.mean():.2f} (lower in "
        f"{int((tl < t0).sum())} of {nrc} splits). The KL weight matters for the level, not the spread: trained with "
        f"{RC[0]['other_beta']:g} instead of {RC[0]['beta']:g}, the twin scored {tk.mean():.1f}, worse in all {nrc} splits. What makes "
        f"the twin look unstable is mostly the measurement. One draw per window from the CVAE is noisier to score than one from the "
        f"Gaussian MLP, and 600 windows do not average it out, so a single energy distance of a CVAE twin is best averaged over "
        f"several subsets, as here. ")

    ab = lambda k, f="rmse_60": [r["ablation"][k][f] for r in A]
    d_ins = mean(ab("no_insulin")) - mean(ab("full"))
    claim(abs(d_ins) < 1.0, "removing insulin should change the hybrid twin's RMSE by less than 1 mg/dL")
    fr = [float(f) for f in A[0]["train_size"]]
    small = fr[0]
    sz_small = mean([r["train_size"][str(small)]["hybrid"]["rmse_60"] for r in A])
    d_size = sz_small - mean([r["ablation"]["full"]["rmse_60"] for r in A])
    claim(abs(d_size) < 1.5, "training size should matter by less than 1.5 mg/dL between the smallest subset and all patients")

    def infl(k):      # extra RMSE from using the mean of 64 draws, from the raw 90% interval width under a normal shape
        v = []
        for r in A:
            mm = r["models"][k]; rm_ = mm["accuracy"]["rmse_60"]; sd = mm["interval_raw"]["width"] / 3.29
            v.append(rm_ - np.sqrt(max(rm_ ** 2 - sd ** 2 / 64, 0.0)))
        return mean(v)
    inf_all = [infl(k) for k in AT.SAMPLERS]
    claim(max(inf_all) < 0.4, "sampling noise in the point forecast should be below 0.4 mg/dL")
    prev = mean([100 * x for x in g("hypo", "twin", "prevalence")])
    au_tf, au_df = M("transformer", "hypo", "auroc"), M("diffusion", "hypo", "auroc")
    br_tf, br_df = M("transformer", "hypo", "brier"), M("diffusion", "hypo", "brier")
    ec_tf, ec_df = M("transformer", "hypo", "ece"), M("diffusion", "hypo", "ece")
    raw90 = lambda k: float(np.mean([r["models"][k]["calibration"]["0.9"] for r in A]))
    raw_lo = min(raw90(k) for k in AT.SAMPLERS + ("cqr",)); raw_hi = max(raw90(k) for k in AT.SAMPLERS + ("cqr",))
    sh_lo = min(raw90(k) for k in SHORT5); sh_hi = max(raw90(k) for k in SHORT5)
    Qs5 = mean([M(k, "interval_conf", "Q") for k in SHORT5]); Qg = mean([M(k, "interval_conf", "Q") for k in GH])
    covgap = [M(k, "interval_conf", "coverage_T2DM") - M(k, "interval_conf", "coverage_T1DM") for k in AT.ORDER if np.isfinite(M(k, "interval_conf", "coverage_T1DM"))]
    claim(all(x > 0 for x in covgap), "every model should cover type 1 patients less well than type 2 patients")
    L = lambda k: LAT[k]["latency_ms"]
    en_cvh = [en(k) for k in ("hybrid", "tf_cvae")]
    en_dif = [en(k) for k in DIF]
    claim(max(en_dif) < min(en_cvh) < en("twin") < en_g, "energy distance should order as diffusion, CVAE hybrids, plain CVAE twin, Gaussian-head samples")

    # ------------------------------------------------------------- introduction, what the paper found
    F["intro_contrib"] = (
        f"The main findings are easy to state. Point accuracy is saturated: five discriminative models, including a "
        f"Transformer, lie within {hi_d - lo_d:.1f} mg/dL of one another at 60 minutes. The poor accuracy of the plain CVAE turns "
        f"out to belong to the CVAE and not to generative twins, because a diffusion twin forecasts as well as the discriminative "
        f"models and its samples are as smooth as real glucose traces. A Transformer ranks hypoglycaemia best, but the diffusion models "
        f"give better raw probabilities.{T['fu_intro']} Conformal intervals pooled over all patients leave type 1 patients under-covered, and a "
        f"separate correction for each diabetes type repairs that on average. Adapting the twin to a new patient, which twin proposals treat as a defining "
        f"feature, did not help, and federated training helped only clients with similar patients. I report these results with "
        f"their intervals and with the cases in which they went against what I expected. Code and result files are open.")

    # ------------------------------------------------------------- abstract
    F["abstract"] = (
        f"Generative models are often proposed as the core of patient digital twins, but claims about their accuracy, "
        f"personalisation and deployment are rarely tested on real records. I benchmarked thirteen glucose forecasters, among them "
        f"conditional variational autoencoder (CVAE), diffusion and Transformer twins, on the ShanghaiT1DM and ShanghaiT2DM data "
        f"(112 patients) over {n} patient-level splits. Point accuracy was saturated: five discriminative models, "
        f"including a Transformer, had a 60-minute RMSE between {lo_d:.1f} and {hi_d:.1f} mg/dL. The plain CVAE twin was worse "
        f"({rm('twin'):.1f} mg/dL) but a diffusion twin was not ({rm('diffusion'):.1f} mg/dL): the penalty belongs to the "
        f"generator. Gaussian-head samples zigzagged, whereas diffusion samples were smooth and lay closer to observed "
        f"trajectories (energy distance {en('diffusion'):.2f} against {en_g:.1f}). The Transformer "
        f"ranked hypoglycaemia best (AUROC {au_tf:.3f}), but the diffusion twin gave better raw probabilities (Brier score "
        f"{br_df:.3f} against {br_tf:.3f}){T['fu_abs']}. Raw 90\\% intervals under-covered for every model ({raw_lo:.2f} to {raw_hi:.2f}) and "
        f"pooled conformal correction still under-covered type 1 patients; {T['mond_abs']}.{T.get('ext_abs', '')} Fine-tuning, "
        f"federated averaging and int8 quantisation brought little. Code is open.")

    # ------------------------------------------------------------- discussion
    F["discussion"] = (
        f"I read the extended benchmark as an attempt to find out whether the poor showing of the plain CVAE was the fault of that "
        f"generator or of the idea. It was the generator. A Transformer gained {abs(d_tr):.1f} mg/dL on ridge regression and did not "
        f"beat the GRU, and a diffusion twin removed the accuracy penalty altogether. What the generative models add is a distribution "
        f"over whole trajectories, and that is where the models differed.\n\n"
        f"Point accuracy is the least exciting result and perhaps the most useful for someone choosing a model. Ridge regression, "
        f"the GRU, the Gaussian MLP, the Transformer and the quantile network are within {hi_d - lo_d:.1f} mg/dL of one another at 60 "
        f"minutes, and {order_txt}. The best of them, {NM[best_d]}, is {gain_best:.1f} mg/dL ({100 * gain_best / rm('ridge'):.1f}\\%) better "
        f"than ridge regression. With eight steps of history and no carbohydrate "
        f"amounts, most of what a more flexible model could use is not in the record, which fits earlier reports that linear models "
        f"are hard to beat on short series~\\cite{{Zeng2023,Xie2020}}.{T.get('hist_disc', '')}{T.get('ext_disc', '')} For a point forecast on data like these, ridge regression comes "
        f"close, and anything heavier has to justify itself with another property. One detail works slightly against the sampling "
        f"models. Their point forecast is the mean of 64 draws, which adds sampling noise of roughly {min(inf_all):.1f} to {max(inf_all):.1f} mg/dL "
        f"to the 60-minute RMSE (estimated from the width of their raw intervals, assuming a normal shape). Ridge regression and the GRU "
        f"do not pay this, and it is too small to change the picture.\n\n"
        f"The property that separates the generative models from the rest is the shape of their samples. A draw from the Gaussian "
        f"MLP or the Transformer has an increment autocorrelation of {lag_g:.2f}, "
        f"against {lag_real:.2f} in real traces, because every step is drawn on its own. Diffusion draws have "
        f"{min(lag(k) for k in DIF):.2f} to {max(lag(k) for k in DIF):.2f}, a little smoother than real traces if anything. The CVAE models, "
        f"which add independent noise at each step, have {min(lag(k) for k in CV):.2f} to {max(lag(k) for k in CV):.2f}, rougher than real traces. "
        f"In energy distance the diffusion models ({min(en_dif):.2f} to {max(en_dif):.2f}) and the CVAE hybrids ({min(en_cvh):.2f} to {max(en_cvh):.2f}) "
        f"are both several times closer to real trajectories than the Gaussian-head samples ({en_g:.1f}), and the plain CVAE twin ({en('twin'):.2f}) is "
        f"in between. The nominal lead of diffusion over the CVAE hybrids was not consistent across splits. The plain twin also looked less stable. "
        f"The energy distance of the plain twin was {c(a('twin', 'realism', 'energy'), 2)}, and when the model was trained and scored a second "
        f"time on the same splits, the value moved by {rr_en['twin']:.2f} on average, against "
        f"{rr_en['gauss_mlp']:.2f} for the Gaussian MLP. Accuracy moved by {rr_rm['twin']:.2f} mg/dL for the plain twin between the two runs. "
        f"{rc_text}The energy distance is also a statistical proxy, and no clinician has looked at these "
        f"trajectories.\n\n"
        f"As sampled, the Transformer had the better AUROC for hypoglycaemia ({au_tf:.3f} against {au_df:.3f} for the diffusion twin), "
        f"and the diffusion twin the better Brier score ({br_df:.3f} against {br_tf:.3f}) and a much smaller ECE ({ec_df:.3f} against "
        f"{ec_tf:.3f}). {T['fu_disc_hypo'].replace('@@PREV@@', f'{prev:.0f}')}\n\n"
        f"The base model and the generator do different jobs. A CVAE needs a base: a ridge base lowered its 60-minute RMSE from "
        f"{rm('twin'):.1f} to {rm('hybrid'):.1f} mg/dL. A diffusion model does not. It reached {rm('diffusion'):.1f} mg/dL alone and "
        f"{rm('hybrid_diffusion'):.1f} with a ridge base, and the base did not change its energy distance consistently ({en('diffusion'):.2f} "
        f"without, {en('hybrid_diffusion'):.2f} with; lower with the base in {cnt(a('hybrid_diffusion', 'realism', 'energy'), a('diffusion', 'realism', 'energy'))} of {n} splits). "
        f"My reading is that the CVAE, as trained here, struggles to learn the whole trajectory by itself and the base removes that burden, "
        f"whereas the diffusion model can learn it unaided. The Transformer as a base lowered the RMSE by {abs(d_tf_c):.1f} mg/dL for the CVAE and "
        f"{abs(d_tf_d):.1f} for diffusion against the ridge base, about what it gains over ridge regression alone, so the accuracy of the base "
        f"passes through to the hybrid.\n\n"
        f"Every model's raw 90\\% interval was too narrow ({raw_lo:.2f} to {raw_hi:.2f} at the 60-minute horizon). The shortfall was "
        f"largest for the diffusion twin and the four hybrids ({sh_lo:.2f} to {sh_hi:.2f}), and the conformal margin that repaired it averaged "
        f"{Qs5:.1f} mg/dL on each side for them against {Qg:.1f} for the Gaussian-head models.{T.get('cf_disc', '')} After correction the pooled coverage was close to 90\\%, but "
        f"type 1 patients were covered less often than type 2 patients for every model, by {min(covgap):.3f} to {max(covgap):.3f}. "
        f"{T['mond_disc']}\n\n"
        f"Several properties that twin proposals present as selling points did not appear in these data. Fine-tuning to a new patient, "
        f"the feature most often described as personalisation, left the 60-minute RMSE on the evaluation half of each record at {m(pop)} before and {m(p4)} mg/dL after "
        f"four days of adaptation. Federated averaging helped clients with similar patients and not the type 1 client. Integer "
        f"quantisation saved memory and not time. The input ablation points the same way: removing insulin changed the hybrid twin's "
        f"RMSE by {d_ins:+.2f} mg/dL. A model that forecasts as well without the insulin channel has not learned much about "
        f"what insulin does, and it cannot be used to ask what a different dose would have done. Accuracy also changed little between "
        f"the smallest training subset and all training patients ({d_size:+.2f} mg/dL for the hybrid twin), so the number of training "
        f"patients is probably not what limits it here. Missing carbohydrate amounts and activity are better candidates, which I have "
        f"not tested. None of these negative results is general. Other data, longer horizons or richer inputs could change them. "
        f"They do show that such properties need to be measured, and the released pipeline makes that straightforward.\n\n"
        f"The diffusion twin pays for its samples with computation. Drawing 32 scenarios took {L('diffusion'):.1f} ms against "
        f"{L('twin'):.1f} ms for the CVAE and {L('ridge'):.3f} ms for one ridge forecast. That is irrelevant on a server and matters "
        f"on a wearable device.{T['fu_disc_steps']}\n\n"
        f"A last point concerns scope. This twin forecasts glucose given the treatment that was recorded. It has not been shown to predict "
        f"what would happen under a different dose, and in routine care dose and outcome are confounded~\\cite{{Kyriacou2016}}. Using such a twin to choose "
        f"treatment would need separate validation of its causal behaviour. A companion study~\\cite{{Ghosh2026decline}} ran the "
        f"Transformer and diffusion recipes used here on simulated patients whose true insulin effect is known. Neither showed the "
        f"attenuated dose-response of the CVAE, but both overestimated the effect when trained on explored doses, and their conformal "
        f"intervals were calibrated either way. Good accuracy and calibration, as reported here, therefore say nothing about how a "
        f"twin responds to a change of dose.")

    # ------------------------------------------------------------- conclusion
    F["conclusion"] = (
        f"I compared thirteen forecasters on real CGM records from 112 patients and checked the main findings on a second cohort. Point accuracy was saturated, and a Transformer gained "
        f"only {abs(d_tr):.1f} mg/dL on ridge regression.{T.get('hist_concl', '')} The accuracy penalty of the CVAE twin was specific to the CVAE: a diffusion twin matched "
        f"the discriminative models, and both diffusion and CVAE-hybrid samples lay far closer to real trajectories than Gaussian-head samples. "
        f"The Transformer ranked hypoglycaemia best, whereas the diffusion models gave the more reliable raw probabilities, partly "
        f"because they sample whole trajectories.{T['fu_concl']} "
        f"Raw prediction intervals under-covered for every model.{T.get('cf_concl', '')} A pooled conformal correction fixed the average but not the gap between "
        f"type 1 and type 2 patients, and a separate correction for each type closed that gap on average, though it rested on two "
        f"or three type 1 patients per split. Personalisation did not help, federated averaging helped only similar clients and quantisation "
        f"saved memory but not time.{T.get('ext_concl', '')} A generative twin is worth its cost when whole trajectories or risk probabilities are needed. For "
        f"point forecasts, ridge regression comes close. What I would do next is test larger cohorts with reliable carbohydrate "
        f"amounts, and pretrained forecasters. A causal check, the subject of the "
        f"companion study~\\cite{{Ghosh2026decline}}, has to come before any use of such a twin for treatment decisions.")
    return F


def mond_narrative(RR, A):
    """Per-type (Mondrian) conformal correction. `RR` holds the runs that store pooled and per-type intervals
    (the extended benchmark itself since the 28 Nov 2026 rerun); `A` is kept for the call signature."""
    T = {}
    n = len(RR)
    a = AT.getter(RR)
    mean = lambda v: float(np.nanmean(v))
    K = AT.MOND
    pt1 = {k: np.array(a(k, "interval_conf", "coverage_T1DM")) for k in K}
    mt1 = {k: np.array(a(k, "interval_mondrian", "coverage_T1DM")) for k in K}
    pt2 = {k: np.array(a(k, "interval_conf", "coverage_T2DM")) for k in K}
    mt2 = {k: np.array(a(k, "interval_mondrian", "coverage_T2DM")) for k in K}
    isp = {k: np.array(a(k, "interval_conf", "interval_score")) for k in K}
    ism = {k: np.array(a(k, "interval_mondrian", "interval_score")) for k in K}
    q1 = {k: mean(a(k, "interval_mondrian", "Q_T1DM")) for k in K}
    q2 = {k: mean(a(k, "interval_mondrian", "Q_T2DM")) for k in K}
    up = {k: int((mt1[k] > pt1[k]).sum()) for k in K}
    p_up = {k: wil(mt1[k], pt1[k]) for k in K}
    claim(all(mean(mt1[k]) > mean(pt1[k]) for k in K), "per-type correction should raise type 1 coverage for every model")
    claim(all(mean(mt1[k]) > 0.885 for k in K), "per-type correction should bring type 1 coverage close to 0.90")
    claim(all(abs(mean(ism[k]) - mean(isp[k])) < 1.5 for k in K), "the interval score should barely change")
    claim(all(mean(mt2[k]) <= mean(pt2[k]) + 0.001 for k in K), "type 2 coverage should not rise")
    claim(all(q1[k] > q2[k] for k in K), "the type 1 margin should be wider than the type 2 margin")
    n_all = sum(up[k] == n for k in K)
    seeds_t1 = np.concatenate([mt1[k] for k in K])
    rng =lambda d: f"{min(d.values()):.3f} to {max(d.values()):.3f}"
    odd = [k for k in K if up[k] < n]
    odd_txt = ("" if not odd else
               " and in " + ", ".join(f"{up[k]} of {n} for {NM[k]}" for k in odd))
    T["mond_text"] = (
        f"Table~\\ref{{tab:mond}} repeats the interval analysis with a separate conformal correction for each diabetes type, "
        f"computed in the same runs of the extended benchmark as the pooled correction.\n\n"
        f"With the pooled correction, type 1 patients were covered at {rng({k: mean(pt1[k]) for k in K})}. With a correction "
        f"of their own they were covered at {rng({k: mean(mt1[k]) for k in K})}, close to the 0.90 target. The gain was "
        f"positive in all {n} splits for {n_all} of the {len(K)} models (Wilcoxon $p={min(p_up.values()):.4f}$, the "
        f"smallest value {n} splits allow){odd_txt}. Type 2 coverage fell slightly, from {mean([mean(pt2[k]) for k in K]):.3f} to "
        f"{mean([mean(mt2[k]) for k in K]):.3f} on average over models, because the type 2 margin no "
        f"longer has to stretch for the more variable type 1 windows. The interval score over all test windows hardly changed (by at most "
        f"{max(abs(mean(ism[k]) - mean(isp[k])) for k in K):.1f} mg/dL), so the per-type correction moves coverage to where it was "
        f"missing without making the intervals worse on average. The price is width for type 1 patients: their margin was "
        f"{min(q1.values()):.1f} to {max(q1.values()):.1f} mg/dL on each side, against {min(q2.values()):.1f} to "
        f"{max(q2.values()):.1f} for type 2. The correction is also less stable than the pooled one. Each validation split "
        f"holds only two or three type 1 patients, and the type 1 coverage of a single split ranged from {seeds_t1.min():.2f} "
        f"to {seeds_t1.max():.2f} across models and splits. On average the per-type correction does what it should, but on "
        f"any one split it rests on very few people.")
    T["mond_abs"] = (f"a per-type correction raised their coverage to "
                     f"{min(mean(mt1[k]) for k in K):.2f}--{max(mean(mt1[k]) for k in K):.2f}")
    T["mond_disc"] = (
        f"Calibrating each diabetes type separately closed that gap on average. Type 1 coverage rose to between "
        f"{min(mean(mt1[k]) for k in K):.3f} and {max(mean(mt1[k]) for k in K):.3f} for every model, at an unchanged interval score, but the type 1 margin rested on "
        f"two or three validation patients per split and varied accordingly. A twin that reports a conformal interval should "
        f"say how far it was widened, for which patient group, and from how many patients that margin was estimated.")
    T["mond_numbers"] = dict(mt1_lo=min(mean(mt1[k]) for k in K), mt1_hi=max(mean(mt1[k]) for k in K))
    return T


def fu_narrative(FU):
    """Follow-up analyses (p1_followup.py): joint against marginal, recalibration, DDIM steps."""
    T = {}
    n = len(FU)
    mean = lambda v: float(np.mean(v))
    f = lambda *p: AT.fu_get(FU, *p)
    M = lambda *p: mean(f(*p))
    cnt = lambda x, y: int((np.asarray(x, float) > np.asarray(y, float)).sum())     # splits in which x is larger

    # ---- F1
    for k in GH:
        claim(abs(M("f1", k, "shuffled", "brier") - M("f1", k, "whole", "brier")) < 0.001 and
              abs(M("f1", k, "shuffled", "ece") - M("f1", k, "whole", "ece")) < 0.003,
              "shuffling should leave the Gaussian-head models unchanged (their steps are already independent)")
        claim(M("f1", k, "single_step", "ece") < M("f1", k, "whole", "ece") / 1.5,
              "Gaussian-head models should be better calibrated for the single-step event than for the hour")
    db = M("f1", "diffusion", "shuffled", "brier") - M("f1", "diffusion", "whole", "brier")
    de = M("f1", "diffusion", "shuffled", "ece") - M("f1", "diffusion", "whole", "ece")
    claim(db > 0.0005 and de > 0.001, "shuffling should make the diffusion twin's probabilities worse")
    gh_b = mean([M("f1", k, "whole", "brier") for k in GH]); gh_e = mean([M("f1", k, "whole", "ece") for k in GH])
    share_b = db / (gh_b - M("f1", "diffusion", "whole", "brier"))
    share_e = de / (gh_e - M("f1", "diffusion", "whole", "ece"))
    claim(0.1 < share_b < 0.9 and 0.05 < share_e < 0.9, "shuffling should explain part, not all, of the gap")
    n_b = cnt(f("f1", "diffusion", "shuffled", "brier"), f("f1", "diffusion", "whole", "brier"))
    n_e = cnt(f("f1", "diffusion", "shuffled", "ece"), f("f1", "diffusion", "whole", "ece"))
    claim(abs(M("f1", "diffusion", "shuffled", "auroc") - M("f1", "diffusion", "whole", "auroc")) < 0.01,
          "shuffling should barely change the ranking")
    ss = {k: M("f1", k, "single_step", "ece") for k in ("gauss_mlp", "transformer", "diffusion")}

    # ---- F2
    rb = lambda k, meth: M("f2", k, meth, "brier"); re_ = lambda k, meth: M("f2", k, meth, "ece")
    ra = lambda k, meth: M("f2", k, meth, "auroc")
    best = min(("isotonic", "platt"), key=lambda meth: rb("transformer", meth))
    claim(rb("transformer", best) < rb("transformer", "raw") - 0.003, "recalibration should improve the Transformer's Brier score")
    claim(rb("transformer", best) <= rb("diffusion", "raw") + 0.0005, "recalibrated Transformer should match the raw diffusion twin")
    claim(abs(ra("transformer", best) - ra("transformer", "raw")) < 0.003, "recalibration should leave AUROC unchanged")
    claim(ra("transformer", best) > ra("diffusion", best), "the Transformer should still rank better after both are recalibrated")
    n_rb = cnt(f("f2", "transformer", "raw", "brier"), f("f2", "transformer", best, "brier"))
    meth_name = {"isotonic": "isotonic regression", "platt": "Platt scaling"}

    # ---- F3
    s = lambda st, k: M("f3", st, k)
    rel = lambda st: mean([a / b for a, b in zip(f("f3", st, "ms_32_draws"), f("f3", "15", "ms_32_draws"))])
    claim(s("5", "rmse_60") > s("15", "rmse_60") + 5, "5 steps should break the sampler")
    claim(s("10", "rmse_60") - s("15", "rmse_60") < 1.0 and s("10", "crps_60") - s("15", "crps_60") < 0.4,
          "10 steps should be close to 15")
    claim(rel("10") < 0.75, "10 steps should be markedly cheaper than 15")
    claim(abs(s("30", "rmse_60") - s("15", "rmse_60")) < 0.3, "30 steps should leave the RMSE where it was")
    claim(s("30", "energy") < s("15", "energy"), "30 steps should bring samples closer to real trajectories")

    T["fu_table"] = AT.fu_tables(FU)
    T["fu_text"] = (
        f"Table~\\ref{{tab:fu_joint}} tests the explanation offered above for the better probabilities of the diffusion models. The Gaussian-head models were well calibrated for a single-step event, the 60-minute value below 70 mg/dL "
        f"(ECE {ss['gauss_mlp']:.3f} for the Gaussian MLP and {ss['transformer']:.3f} for the Transformer, against {ss['diffusion']:.3f} for "
        f"the diffusion twin), and poorly calibrated for the hour-long event ({M('f1', 'gauss_mlp', 'whole', 'ece'):.3f} and "
        f"{M('f1', 'transformer', 'whole', 'ece'):.3f}). Their per-step distributions are about right and their probability for the whole "
        f"trajectory is not. Shuffling their draws changed nothing, as it should, because their steps are already drawn independently. "
        f"Shuffling the diffusion twin's draws, which keeps every per-step distribution and removes only the dependence between steps, "
        f"raised its Brier score from {M('f1', 'diffusion', 'whole', 'brier'):.4f} to {M('f1', 'diffusion', 'shuffled', 'brier'):.4f} "
        f"(higher in {n_b} of {n} splits) and its ECE from {M('f1', 'diffusion', 'whole', 'ece'):.3f} to "
        f"{M('f1', 'diffusion', 'shuffled', 'ece'):.3f} (higher in {n_e} of {n}). That accounts for about {100 * share_b:.0f}\\% of the "
        f"gap in Brier score to the Gaussian-head models and {100 * share_e:.0f}\\% of the gap in ECE. Coherent trajectories are therefore "
        f"part of the explanation but not all of it; the rest lies in the per-step distributions over the hour, which shuffling does not "
        f"touch.\n\n"
        f"The gap in probabilities can also simply be removed (Table~\\ref{{tab:fu_recal}}). Recalibrating the Transformer's probabilities "
        f"with {meth_name[best]}, fitted on validation patients, lowered its Brier score from {rb('transformer', 'raw'):.4f} to "
        f"{rb('transformer', best):.4f} (lower in {n_rb} of {n} splits) and its ECE from {re_('transformer', 'raw'):.3f} to "
        f"{re_('transformer', best):.3f}, level with the diffusion twin ({rb('diffusion', 'raw'):.4f} before and "
        f"{rb('diffusion', best):.4f} after the same correction). Its AUROC stayed at {ra('transformer', best):.3f}, against "
        f"{ra('diffusion', best):.3f} for the diffusion twin, so after recalibration the Transformer matched the diffusion twin on "
        f"probabilities and still ranked better. Isotonic regression and Platt scaling gave similar results.\n\n"
        f"Finally, the diffusion sampler can be cut from 15 to 10 steps at little cost (Table~\\ref{{tab:fu_steps}}). With 10 steps the "
        f"60-minute RMSE rose from {s('15', 'rmse_60'):.2f} to {s('10', 'rmse_60'):.2f} mg/dL, the CRPS from {s('15', 'crps_60'):.2f} to "
        f"{s('10', 'crps_60'):.2f} and the energy distance from {s('15', 'energy'):.2f} to {s('10', 'energy'):.2f}, while sampling took "
        f"{rel('10'):.2f} of the time. Five steps were too few: the RMSE rose to {s('5', 'rmse_60'):.1f} mg/dL and the samples lost their "
        f"shape. Thirty steps took {rel('30'):.1f} times as long as 15. They brought the samples somewhat closer to real trajectories "
        f"(energy distance {s('30', 'energy'):.2f} against {s('15', 'energy'):.2f}) and left the RMSE where it was "
        f"({s('30', 'rmse_60'):.2f} against {s('15', 'rmse_60'):.2f} mg/dL). The time ratios were measured in one process on a shared machine and are approximate.")
    T["fu_abs"] = (f"; recalibrating the Transformer on validation patients closed that gap (Brier score "
                   f"{rb('transformer', best):.3f})")
    T["fu_disc_hypo"] = (
        f"For hypoglycaemia the follow-up analyses settle the choice. The diffusion models' raw probabilities are better partly because "
        f"they sample whole trajectories, and the hour-long event depends on the joint course of four values. But recalibrating the "
        f"Transformer on validation patients, a step that costs nothing at prediction time, brought its Brier score to "
        f"{rb('transformer', best):.4f}, level with the diffusion twin, while it kept the higher AUROC ({ra('transformer', best):.3f} against "
        f"{ra('diffusion', best):.3f}). A recalibrated Transformer is the better hypoglycaemia model here, and any sampling model whose "
        f"probabilities are shown to a person should be recalibrated first. The event rate was about @@PREV@@\\% of windows, and I looked at "
        f"one threshold and one horizon.")
    T["fu_disc_steps"] = (f" Ten sampling steps instead of 15 cut that time to about {rel('10'):.2f} of its value at a cost of "
                          f"{s('10', 'rmse_60') - s('15', 'rmse_60'):.1f} mg/dL in RMSE (Section~\\ref{{sec:fu}}).")
    T["fu_concl"] = (f" Recalibration on validation patients closed that gap, so a recalibrated Transformer, which ranks "
                     f"better, was the better hypoglycaemia model.")
    T["fu_intro"] = (f" Part of that advantage comes from sampling whole trajectories, and recalibrating the Transformer removes it.")
    return T



HK = (("ridge", "Ridge regression"), ("gauss_mlp", "Gaussian MLP"), ("gru", "GRU"), ("transformer", "Transformer"))


def hist_narrative(HI, A):
    """History follow-up (p1_history.py): ridge, Gaussian MLP, GRU and Transformer with 2, 6 and 12 h of history,
    all scored on the same test windows. `A` is the extended benchmark, used for the reproduction check."""
    T = {}
    n = len(HI)
    mean = lambda v: float(np.mean(v))
    g = lambda k, K, met: [r["models"][k][str(K)][met] for r in HI]
    M = lambda k, K, met: mean(g(k, K, met))
    d = lambda k, met, K=48: np.asarray(g(k, K, met)) - np.asarray(g(k, 8, met))
    sg = lambda x: f"{x:+.2f}".replace("-", "$-$")                 # signed, with a proper minus
    nb = lambda x: int((np.asarray(x) < 0).sum())                       # splits in which the longer history was better
    # reproduction: ridge with 8 steps on the standard windows must match the extended benchmark
    rep = max(abs(r["ridge_standard_windows"]["rmse_60"] - a["models"]["ridge"]["accuracy"]["rmse_60"]) for r, a in zip(HI, A))
    claim(rep < 0.01, "ridge regression should reproduce the extended benchmark")
    share = mean([r["n_windows"]["test"] / r["n_windows"]["standard_test"] for r in HI])
    SEQ = ("gru", "transformer")
    for k in SEQ:
        claim(nb(d(k, "rmse_60")) == n and nb(d(k, "rmse_120")) == n, f"{k} should gain from 12 h in every split")
        claim(nb(d(k, "rmse_60_T2DM")) == n, f"{k} should gain for type 2 patients in every split")
        claim(abs(mean(d(k, "rmse_60_T1DM"))) < 0.5, f"{k} should change little for type 1 patients")
    claim(mean(d("gauss_mlp", "rmse_60")) > -0.1, "the Gaussian MLP should not gain at 60 minutes from 12 h")
    claim(mean(d("gauss_mlp", "rmse_120")) < 0, "the Gaussian MLP should gain at 120 minutes")
    claim(mean(d("ridge", "rmse_60")) > -0.4 and nb(d("ridge", "rmse_60")) == n, "ridge should gain a little")
    claim(mean(d("ridge", "rmse_60_T1DM")) > 0 and mean(d("gauss_mlp", "rmse_60_T1DM")) > 0,
          "ridge and the Gaussian MLP should do slightly worse for type 1 patients with 12 h")
    gap = lambda k, K: np.asarray(g("ridge", K, "rmse_60")) - np.asarray(g(k, K, "rmse_60"))
    claim(mean(gap("gru", 48)) > mean(gap("gru", 8)) and mean(gap("transformer", 48)) > mean(gap("transformer", 8)),
          "the margin of the sequence models over ridge should widen with history")
    d24 = lambda k: mean(d(k, "rmse_60", 24)) / mean(d(k, "rmse_60"))
    claim(d24("gru") > 0.6 and d24("transformer") < d24("gru"), "six hours should give most of the GRU's gain, less of the Transformer's")
    claim(0.5 < abs(mean(d("gru", "rmse_60"))) / mean(gap("gru", 8)) < 2,
          "the GRU's gain from 12 h should be about the size of its margin over ridge with 2 h")
    best48 = min(SEQ, key=lambda k: M(k, 48, "rmse_60"))
    p_seq = max(wil(g(k, 48, "rmse_60"), g(k, 8, "rmse_60")) for k in SEQ)

    rows = []
    for k, lab in HK:
        r60 = " & ".join(m(g(k, K, "rmse_60"), 2) for K in (8, 24, 48))
        r120 = " & ".join(m(g(k, K, "rmse_120"), 2) for K in (8, 24, 48))
        dd = d(k, "rmse_60")
        rows.append(f"{lab} & {r60} & {r120} & {sg(mean(dd))} ({nb(dd)}/{n}) & {sg(mean(d(k, 'rmse_60_T1DM')))} & "
                    f"{sg(mean(d(k, 'rmse_60_T2DM')))}")
    T["hist_table"] = AT.wide(table(
        "Point accuracy with 2, 6 and 12 hours of history, all scored on the same test windows (forecast starts with 12 "
        "gap-free hours before them). RMSE in mg/dL, mean over seeds. The last three columns give the change in 60-minute "
        "RMSE from 2 to 12 hours, overall (with the number of splits in which 12 hours was better) and for each diabetes "
        "type; negative values mean that the longer history helped.", "tab:hist", "lccccccccc",
        r"& \multicolumn{3}{c}{\textbf{RMSE 60}} & \multicolumn{3}{c}{\textbf{RMSE 120}} & \multicolumn{3}{c}{\textbf{Change at 60 min, 2 to 12 h}}\\ "
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\textbf{Model} & 2 h & 6 h & 12 h & 2 h & 6 h & 12 h & all & type 1 & type 2",
        rows, size=r"\scriptsize"))
    T["hist_text"] = (
        f"The models of the main comparison see two hours of history. Table~\\ref{{tab:hist}} gives four of them six and twelve. "
        f"The windows used here are about {100 * share:.0f}\\% of the test windows of the main benchmark. Refitted on the standard "
        f"windows, ridge regression with two hours reproduced Table~\\ref{{tab:adv_acc}} exactly in every split, and on the new "
        f"windows the ranking with two hours was the same as there: the GRU at {c(g('gru', 8, 'rmse_60'), 2)} mg/dL and the "
        f"Transformer at {c(g('transformer', 8, 'rmse_60'), 2)}, both ahead of ridge regression at {c(g('ridge', 8, 'rmse_60'), 2)}.\n\n"
        f"Both sequence models used the longer history. With twelve hours the GRU reached {c(g('gru', 48, 'rmse_60'), 2)} mg/dL "
        f"at 60 minutes and the Transformer {c(g('transformer', 48, 'rmse_60'), 2)}. These gains of {abs(mean(d('gru', 'rmse_60'))):.2f} "
        f"and {abs(mean(d('transformer', 'rmse_60'))):.2f} mg/dL appeared in all {n} splits ({pv(p_seq)} for each). At 120 minutes "
        f"the gains were larger, {abs(mean(d('gru', 'rmse_120'))):.1f} and {abs(mean(d('transformer', 'rmse_120'))):.1f} mg/dL. "
        f"Ridge regression gained only {abs(mean(d('ridge', 'rmse_60'))):.2f} mg/dL at 60 minutes. The Gaussian MLP, which reads the "
        f"history as one flat vector, did not gain at 60 minutes ({sg(mean(d('gauss_mlp', 'rmse_60')))} mg/dL, better in "
        f"{nb(d('gauss_mlp', 'rmse_60'))} of {n} splits), though it gained {abs(mean(d('gauss_mlp', 'rmse_120'))):.1f} mg/dL at "
        f"120 minutes. With the same history on both sides, the margin of the sequence models over ridge regression therefore widened, "
        f"from {mean(gap('gru', 8)):.2f} to {mean(gap('gru', 48)):.2f} mg/dL for the GRU and from {mean(gap('transformer', 8)):.2f} to "
        f"{mean(gap('transformer', 48)):.2f} mg/dL for the Transformer, about {100 * mean(gap(best48, 48)) / M('ridge', 48, 'rmse_60'):.0f}\\% "
        f"of the error. Six hours gave most of the GRU's gain and somewhat less of the Transformer's.\n\n"
        f"The gain came from the type 2 patients. For them the 60-minute RMSE fell by {abs(mean(d('gru', 'rmse_60_T2DM'))):.2f} mg/dL "
        f"with the GRU and {abs(mean(d('transformer', 'rmse_60_T2DM'))):.2f} with the Transformer, in every split. For the type 1 "
        f"patients it changed by {sg(mean(d('gru', 'rmse_60_T1DM')))} and {sg(mean(d('transformer', 'rmse_60_T1DM')))} mg/dL, and "
        f"ridge regression and the Gaussian MLP did slightly worse for them with the longer history. One reading is that twelve "
        f"hours tell a model about the slower, day-level state of a type 2 patient, whereas type 1 glucose over the next two hours "
        f"depends mostly on recent insulin and meals, which two hours already cover; with two or three type 1 patients per test "
        f"group, this was not tested further. Longer history helps the sequence models, then, but modestly: for the GRU, going from two to "
        f"twelve hours of history was worth about as much as replacing ridge regression with the GRU had been with two hours.")
    T["hist_disc"] = (
        f" Twelve hours of history instead of two widened the margin of the GRU and the Transformer over ridge regression to "
        f"{mean(gap('gru', 48)):.1f} and {mean(gap('transformer', 48)):.1f} mg/dL (Section~\\ref{{sec:hist}}), so the short window "
        f"was part of the reason for the saturation, but not most of it.")
    T["hist_concl"] = (
        f" With twelve hours of history instead of two, the GRU and the Transformer gained another "
        f"{abs(mean(d('gru', 'rmse_60'))):.1f} and {abs(mean(d('transformer', 'rmse_60'))):.1f} mg/dL at 60 minutes, mainly for "
        f"type 2 patients.")
    T["hist_share"] = f"{100 * share:.0f}"
    return T


CFK = (("hybrid", "Ridge + CVAE"), ("hybrid_diffusion", "Ridge + diffusion"),
       ("tf_cvae", "Transformer + CVAE"), ("tf_diffusion", "Transformer + diffusion"))


def crossfit_narrative(CF, A):
    """Cross-fit follow-up (p1_crossfit.py): the generators of the four hybrids trained on in-sample or on
    cross-fitted (out-of-fold) residuals of their base. `A` is the extended benchmark, used for the reproduction check."""
    T = {}
    n = len(CF)
    mean = lambda v: float(np.mean(v))
    MET = {"rmse": ("accuracy", "rmse_60"), "cov": ("interval_raw", "coverage"), "width": ("interval_raw", "width"),
           "is": ("interval_raw", "interval_score"), "crps": ("prob", "crps_60"), "ccov": ("interval_conf", "coverage"),
           "cis": ("interval_conf", "interval_score")}
    g = lambda k, arm, met: [r["models"][f"{k}|{arm}"][MET[met][0]][MET[met][1]] for r in CF]
    d = lambda k, met: np.asarray(g(k, "cross_fit", met)) - np.asarray(g(k, "in_sample", met))
    up = lambda x: int((np.asarray(x) > 0).sum())
    rr = lambda b, kind: mean([r["residual_rmse_60"][b][kind] for r in CF])
    sg = lambda x, p=3: f"{x:+.{p}f}".replace("-", "$-$")
    ub = lambda x, p=2: f"{np.ceil(x * 10 ** p - 1e-9) / 10 ** p:.{p}f}"   # upper bound, rounded up, for "within"/"less than"
    # reproduction: the in-sample arm repeats the recipe of the extended benchmark
    rep = {k: max(abs(r["models"][f"{k}|in_sample"]["accuracy"]["rmse_60"] - a["models"][k]["accuracy"]["rmse_60"])
                  for r, a in zip(CF, A)) for k, _ in CFK}
    exact = [k for k, _ in CFK if rep[k] < 1e-3]
    claim(set(exact) == {"hybrid_diffusion", "tf_cvae", "tf_diffusion"} and rep["hybrid"] < 0.05,
          "the in-sample arm should reproduce the extended benchmark (three exactly, the ridge + CVAE hybrid closely)")
    # residuals: in-sample understates the test error, the Transformer's much more than ridge's
    for b in ("ridge", "transformer"):
        claim(rr(b, "in_sample") < rr(b, "cross_fit") < rr(b, "test"), f"{b} residuals should grow from in-sample to cross-fit to test")
    gap_in = {b: rr(b, "test") - rr(b, "in_sample") for b in ("ridge", "transformer")}
    gap_cf = {b: rr(b, "test") - rr(b, "cross_fit") for b in ("ridge", "transformer")}
    claim(gap_in["transformer"] > 1.5 * gap_in["ridge"], "the Transformer's in-sample residuals should understate its error more than ridge's")
    TF = ("tf_cvae", "tf_diffusion"); RG = ("hybrid", "hybrid_diffusion")
    for k in TF:
        claim(up(d(k, "cov")) == n and up(-d(k, "is")) == n, f"{k}: cross-fitting should raise raw coverage and lower the interval score in every split")
        claim(0.005 < mean(d(k, "cov")) < 0.02, f"{k}: the coverage gain should be about one point")
    claim(all(abs(mean(d(k, "cov"))) < 0.005 for k in RG), "the ridge hybrids' coverage should barely change")
    claim(max(abs(mean(d(k, "rmse"))) for k, _ in CFK) < 0.1, "cross-fitting should not change point accuracy")
    claim(max(abs(mean(d(k, "ccov"))) for k, _ in CFK) < 0.003 and max(abs(mean(d(k, "cis"))) for k, _ in CFK) < 0.2,
          "after conformal correction the two arms should agree")
    cv_cf = [mean(g(k, "cross_fit", "cov")) for k, _ in CFK]
    claim(max(cv_cf) < 0.86, "every hybrid should still under-cover after cross-fitting")
    dif_raw = mean([a["models"]["diffusion"]["interval_raw"]["coverage"] for a in A])
    claim(dif_raw < min(cv_cf), "the diffusion twin without a base should under-cover at least as much as the cross-fitted hybrids")
    share = {k: mean(d(k, "cov")) / (0.9 - mean(g(k, "in_sample", "cov"))) for k, _ in CFK}
    claim(max(share.values()) < 0.25, "cross-fitting should close less than a quarter of any hybrid's coverage gap")
    p_tf = max(wil(g(k, "cross_fit", "cov"), g(k, "in_sample", "cov")) for k in TF)

    rows = []
    for j, (k, lab) in enumerate(CFK):
        for arm, alab in (("in_sample", "in-sample"), ("cross_fit", "cross-fitted")):
            rows.append(f"{lab if arm == 'in_sample' else ''} & {alab} & {m(g(k, arm, 'rmse'), 2)} & {m(g(k, arm, 'cov'), 3)} & "
                        f"{m(g(k, arm, 'width'), 1)} & {m(g(k, arm, 'is'), 1)} & {m(g(k, arm, 'crps'), 2)} & "
                        f"{m(g(k, arm, 'ccov'), 3)} & {m(g(k, arm, 'cis'), 1)}")
        if j == 1:
            rows.append(r"\midrule")
    T["cf_table"] = AT.wide(table(
        "The four hybrid twins with generators trained on in-sample or on cross-fitted residuals of their base, at 60 minutes. "
        "Mean over seeds. RMSE, interval width, interval score and CRPS in mg/dL; raw and conformal coverage of the central 90\\% "
        "interval. Lower is better except for coverage, which should be 0.90.", "tab:cf", "llccccccc",
        r"& & & \multicolumn{4}{c}{\textbf{Raw 90\% interval and CRPS}} & \multicolumn{2}{c}{\textbf{Conformal}}\\ "
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-9}\textbf{Hybrid} & \textbf{Residuals} & \textbf{RMSE} & coverage & width & "
        r"int.\ score & CRPS & coverage & int.\ score",
        rows, size=r"\scriptsize").replace("\\midrule \\\\", "\\midrule"))
    T["cf_text"] = (
        f"The generator of each hybrid learns the spread of its base model's errors from the training windows, on which the base "
        f"itself was fitted. Those in-sample residuals are smaller than the errors on new patients. For ridge regression the difference "
        f"was small: the 60-minute residual RMSE was {rr('ridge', 'in_sample'):.2f} mg/dL in-sample, {rr('ridge', 'cross_fit'):.2f} "
        f"cross-fitted and {rr('ridge', 'test'):.2f} on the test patients. For the Transformer, which has more freedom to fit its "
        f"training data, it was larger: {rr('transformer', 'in_sample'):.2f} in-sample against {rr('transformer', 'cross_fit'):.2f} "
        f"cross-fitted and {rr('transformer', 'test'):.2f} on the test patients. Cross-fitting therefore removed about "
        f"{100 * (1 - gap_cf['transformer'] / gap_in['transformer']):.0f}\\% of the Transformer's understatement of its test error.\n\n"
        f"With in-sample residuals the four hybrids reproduced Table~\\ref{{tab:adv_acc}}, three of them exactly and the ridge + CVAE "
        f"hybrid to within {ub(rep['hybrid'])} mg/dL. Trained on cross-fitted residuals, the generators of the two Transformer hybrids "
        f"produced raw 90\\% intervals about {mean([mean(d(k, 'width')) for k in TF]):.1f} mg/dL wider (Table~\\ref{{tab:cf}}), and "
        f"their coverage rose from {mean(g('tf_cvae', 'in_sample', 'cov')):.3f} to {mean(g('tf_cvae', 'cross_fit', 'cov')):.3f} (CVAE) "
        f"and from {mean(g('tf_diffusion', 'in_sample', 'cov')):.3f} to {mean(g('tf_diffusion', 'cross_fit', 'cov')):.3f} (diffusion), "
        f"in all {n} splits ({pv(p_tf)} for each). Their interval scores fell by {abs(mean(d('tf_cvae', 'is'))):.1f} and "
        f"{abs(mean(d('tf_diffusion', 'is'))):.1f}. For the ridge hybrids the coverage changed by only "
        f"{sg(mean(d('hybrid', 'cov')))} and {sg(mean(d('hybrid_diffusion', 'cov')))}, as the small difference between their "
        f"residuals predicts. Point accuracy and CRPS moved by less than {ub(max(abs(mean(d(k, 'rmse'))) for k, _ in CFK))} and "
        f"{ub(max(abs(mean(d(k, 'crps'))) for k, _ in CFK))} mg/dL, and after conformal correction the two arms agreed to within "
        f"{ub(max(abs(mean(d(k, 'ccov'))) for k, _ in CFK), 3)} in coverage, because the conformal margin absorbs whatever the generator "
        f"leaves out.\n\n"
        f"In-sample residuals are therefore a real but small part of the hybrids' under-coverage. Cross-fitting closed at most "
        f"{100 * max(share.values()):.0f}\\% of the gap between raw coverage and 90\\%, and every cross-fitted hybrid still covered "
        f"only {min(cv_cf):.2f} to {max(cv_cf):.2f}. The diffusion twin, which has no base and so no residuals to misjudge, covered "
        f"{dif_raw:.3f}. Most of the shortfall comes from the generators, whose samples are too concentrated, and not from what "
        f"they were trained on. A hybrid with a flexible base should still be trained on cross-fitted residuals, since the step "
        f"costs only five extra fits of the base and improved the raw intervals in every split, but it does not replace conformal correction.")
    T["cf_disc"] = (
        f" Training the hybrids' generators on cross-fitted rather than in-sample residuals of the base raised their raw coverage by "
        f"at most {max(mean(d(k, 'cov')) for k, _ in CFK):.3f} (Section~\\ref{{sec:cf}}), so the intervals are too narrow mainly "
        f"because of the generators themselves.")
    T["cf_concl"] = " Training the hybrids' generators on cross-fitted residuals of their base narrowed that shortfall only slightly."
    return T


TRANSFER = ("ridge", "transformer", "hybrid", "diffusion")


def ext_narrative(EX, A, COH):
    """External validation on HUPA-UCM (p1_external.py). `A` is the Shanghai benchmark (paper1_advanced.json),
    `COH` the aggregate cohort description (results/hupa_cohort.json)."""
    T = {}
    n = len(EX)
    mean = lambda v: float(np.mean(v))
    path = lambda d, p: d if not p else path(d[p[0]], p[1:])
    w = lambda k, *p: [path(r["within"][k], p) for r in EX]
    tr = lambda k, *p: [path(r["transfer"][k], p) for r in EX]
    sh = lambda k, *p: mean([path(r["models"][k], p) for r in A])
    W = lambda k, *p: mean(w(k, *p))
    nb = lambda x: int((np.asarray(x) < 0).sum())
    O = AT.ORDER
    rmse = {k: np.asarray(w(k, "accuracy", "rmse_60")) for k in O}
    # reproduction: the Shanghai-trained ridge regression of the transfer arm is the one of the extended benchmark
    rep = max(abs(r["shanghai_ridge_rmse_60"] - a["models"]["ridge"]["accuracy"]["rmse_60"]) for r, a in zip(EX, A))
    claim(rep < 0.01, "the transfer arm's ridge regression should reproduce the Shanghai benchmark")
    claim(all(r["n_patients"]["test"] == EX[0]["n_patients"]["test"] for r in EX), "every split should hold the same number of test patients")
    # saturation and the CVAE penalty replicate
    rest = [k for k in O if k != "twin"]
    lo_r, hi_r = min(rmse[k].mean() for k in rest), max(rmse[k].mean() for k in rest)
    claim(hi_r - lo_r < 1.0, "the ten models other than the plain CVAE should lie within 1 mg/dL on HUPA")
    d_tw = rmse["twin"] - rmse["ridge"]
    claim(nb(-d_tw) == n and d_tw.mean() > 3, "the plain CVAE twin should be clearly worse than ridge regression in every split")
    best = min(O, key=lambda k: rmse[k].mean())
    d_best = rmse[best] - rmse["ridge"]
    claim(best == "gru" and nb(d_best) == n, "the GRU should be the most accurate model and beat ridge regression in every split")
    rho = float(spearmanr([rmse[k].mean() for k in O], [sh(k, "accuracy", "rmse_60") for k in O])[0])
    claim(rho > 0.5, "the ranking should resemble the Shanghai ranking")
    claim(W("ridge", "accuracy", "rmse_60") > sh("ridge", "rmse_60_T1DM") + 3, "HUPA should be harder than even the Shanghai type 1 patients")
    # realism and hypoglycaemia probabilities replicate
    en = lambda k: W(k, "realism", "energy")
    claim(max(en(k) for k in DIF) < min(en(k) for k in ("hybrid", "tf_cvae")) < en("twin") < min(en(k) for k in GH),
          "energy distance should order as on Shanghai: diffusion, CVAE hybrids, plain CVAE, Gaussian heads")
    lag_real = W("twin", "realism", "lag1_real")
    claim(all(W(k, "realism", "lag1_sampled") < 0 for k in GH) and all(W(k, "realism", "lag1_sampled") > lag_real for k in DIF),
          "Gaussian-head samples should zigzag and diffusion samples should be smoother than real traces")
    br = lambda k: W(k, "hypo", "brier"); ec = lambda k: W(k, "hypo", "ece"); au = lambda k: W(k, "hypo", "auroc")
    claim(max(br(k) for k in DIF) < min(br(k) for k in GH) and max(ec(k) for k in DIF) < min(ec(k) for k in GH),
          "diffusion models should have better raw hypoglycaemia probabilities than the Gaussian-head models")
    claim(au("transformer") > au("diffusion"), "the Transformer should rank hypoglycaemia better than the diffusion twin")
    claim(abs(au("transformer") - au("ridge")) < 0.01 and abs(au("transformer") - au("gru")) < 0.01,
          "the Transformer, ridge regression and the GRU should rank hypoglycaemia about equally")
    raw = {k: W(k, "interval_raw", "coverage") for k in AT.SAMPLERS + ("cqr",)}
    conf = {k: W(k, "interval_conf", "coverage") for k in AT.SAMPLERS + ("cqr",)}
    claim(max(raw.values()) < 0.9 and min(conf.values()) > 0.9, "raw intervals should under-cover and conformal ones reach 90%")
    # transfer
    dT = {k: np.asarray(tr(k, "accuracy", "rmse_60")) - rmse[k] for k in TRANSFER}
    claim(abs(dT["transformer"].mean()) < 0.3 and abs(dT["diffusion"].mean()) < 0.5, "the Transformer and diffusion twin should transfer almost without loss")
    claim(0.3 < dT["ridge"].mean() < 1.5 and 0.3 < dT["hybrid"].mean() < 1.5, "ridge regression and the hybrid should lose under 1.5 mg/dL in transfer")
    rawT = {k: mean(tr(k, "interval_raw", "coverage")) for k in TRANSFER[1:]}
    confT = {k: mean(tr(k, "interval_conf", "coverage")) for k in TRANSFER[1:]}
    claim(all(rawT[k] < raw[k] - 0.05 for k in TRANSFER[1:]), "transferred models should under-cover much more than retrained ones")
    claim(min(confT.values()) > 0.9, "local conformal correction should restore coverage for transferred models")
    claim(mean(tr("transformer", "hypo", "brier")) < br("transformer"), "the transferred Transformer should have a lower Brier score than the retrained one")

    def row(k, lab, src="within"):
        f = w if src == "within" else tr
        cells = [c(f(k, "accuracy", "rmse_60"), 2), f"{sh(k, 'accuracy', 'rmse_60'):.2f}" if src == "within" else
                 f"{mean(f(k, 'accuracy', 'rmse_60')) - W(k, 'accuracy', 'rmse_60'):+.2f}".replace("-", "$-$")]
        has = "prob" in EX[0][src][k]
        cells += [m(f(k, "prob", "crps_60"), 2) if has else "--"]
        cells += [m(f(k, "interval_raw", "coverage"), 3) if "interval_raw" in EX[0][src][k] else "--",
                  m(f(k, "interval_conf", "coverage"), 3) if "interval_conf" in EX[0][src][k] else "--",
                  m(f(k, "hypo", "auroc"), 3), m(f(k, "hypo", "brier"), 4) if "brier" in EX[0][src][k]["hypo"] else "--"]
        return f"{lab} & " + " & ".join(cells)

    rows = [row(k, AT.LABEL[k]) for k in O]
    rows += [r"\midrule", r"\multicolumn{8}{l}{\emph{Trained on Shanghai, applied to the same HUPA test patients; second column: change in RMSE against retraining}}"]
    rows += [row(k, AT.LABEL[k], "transfer") for k in TRANSFER]
    T["ext_table"] = AT.wide(table(
        "External validation on HUPA-UCM (19 patients with type 1 diabetes, 8 patient-level splits, four test patients each). "
        "Upper part: every model retrained on HUPA training patients with the Shanghai recipe; RMSE 60 with a bootstrap 95\\% "
        "interval over splits, and the Shanghai value for comparison. Lower part: models trained on the Shanghai training patients "
        "of the same seed, applied unchanged. Conformal intervals use the HUPA validation patients throughout. RMSE and CRPS in "
        "mg/dL at 60 minutes; coverage of the central 90\\% interval; AUROC and Brier score for hypoglycaemia within 60 minutes.",
        "tab:ext", "lccccccc",
        r"\textbf{Model} & \textbf{RMSE 60} & \textbf{Shanghai} & \textbf{CRPS} & \textbf{Raw cov.} & \textbf{Conf.\ cov.} & "
        r"\textbf{AUROC} & \textbf{Brier}",
        rows, size=r"\scriptsize").replace("\\midrule \\\\", "\\midrule"))
    co = COH
    T["ext_n"] = str(co["n_patients"]); T["ext_files"] = str(co["n_files"])
    T["ext_methods"] = (
        f"To test whether the findings carry over to other patients, devices and a different health system, I repeated the "
        f"benchmark on the HUPA-UCM dataset~\\cite{{Hidalgo2024,Hidalgo2024data}}, collected in the Madrid region of Spain from {co['n_files']} adults with "
        f"type 1 diabetes in free-living conditions. Glucose was measured with a FreeStyle Libre 2 every 15 minutes, insulin came "
        f"from pumps or a logging app for multiple daily injections, and carbohydrate intake was recorded. The published files put "
        f"all channels on a 5-minute grid, and the providers filled gaps in the glucose series by linear interpolation. I therefore "
        f"kept only the values on the sensor's own quarter-hour grid and treated a value as a reading only if it was a whole number, "
        f"since sensor readings are integers and interpolated ones generally are not; gaps were then handled as for the Shanghai "
        f"records. The insulin channel holds bolus insulin, and basal insulin is left out as before. The carbohydrate field mixes "
        f"servings of 10~g with what are evidently grams for a few patients, so meals again enter as events, which also keeps the "
        f"inputs identical to the Shanghai models'. Three records run for 89 to 573 days, so each patient contributes at most the "
        f"first {co['max_days']} days, the length of the longest Shanghai record, and patients with fewer recorded boluses or meals "
        f"than days were excluded. This left {co['n_patients']} patients and {co['days_total']:.0f} days, with "
        f"{100 * co['tir']:.0f}\\% of glucose values in range and {100 * co['tbr']:.1f}\\% below 70 mg/dL. I split the patients "
        f"60/20/20 with the same {n} seeds, "
        f"so each test group held {EX[0]['n_patients']['test']} patients. Two arms were scored on the same test patients. In the first, "
        f"all eleven models of the extended benchmark were retrained on the HUPA training patients with the same recipes and nothing "
        f"tuned; the KL weight was fixed at 0.5, the value chosen on validation patients in every Shanghai split. In the second, "
        f"ridge regression, the Transformer, the ridge + CVAE hybrid and the diffusion twin were trained on the Shanghai training "
        f"patients of the same seed and applied unchanged. Conformal margins came from the HUPA validation patients in both arms.")
    prev_h = 100 * W("twin", "hypo", "prevalence")
    T["ext_text"] = (
        f"HUPA-UCM was harder than Shanghai (Table~\\ref{{tab:ext}}). Ridge regression reached {c(w('ridge', 'accuracy', 'rmse_60'), 1)} "
        f"mg/dL at 60 minutes against {sh('ridge', 'accuracy', 'rmse_60'):.1f} on Shanghai and {sh('ridge', 'rmse_60_T1DM'):.1f} for the "
        f"Shanghai type 1 patients alone, and hypoglycaemia followed {prev_h:.0f}\\% of windows against "
        f"{100 * sh('twin', 'hypo', 'prevalence'):.0f}\\%. The findings about models nevertheless "
        f"held. The ten models other than the plain CVAE twin lay within {hi_r - lo_r:.1f} mg/dL of one another ({lo_r:.1f} to "
        f"{hi_r:.1f}). The GRU was again the most accurate, {abs(d_best.mean()):.2f} mg/dL ahead of ridge regression in all {n} splits, "
        f"and the plain CVAE twin again the least accurate, {d_tw.mean():.1f} mg/dL behind it in every split, whereas the "
        f"diffusion twin and the hybrids stayed with the other models. The ranking of the eleven models correlated with the Shanghai ranking (Spearman "
        f"$\\rho={rho:.2f}$).\n\n"
        f"The probabilistic findings replicated as well. Gaussian--head samples zigzagged (lag--one autocorrelation of increments "
        f"{W('transformer', 'realism', 'lag1_sampled'):.2f}" + ("" if W('transformer', 'realism', 'lag1_sampled') >= 0 else "--") + "), diffusion samples were slightly smoother than real traces "
        f"({min(W(k, 'realism', 'lag1_sampled') for k in DIF):.2f} to {max(W(k, 'realism', 'lag1_sampled') for k in DIF):.2f} against "
        f"{lag_real:.2f}), and the energy distance ordered the models as before, from the diffusion models "
        f"({min(en(k) for k in DIF):.2f} to {max(en(k) for k in DIF):.2f}) through the CVAE hybrids and the plain twin to the "
        f"Gaussian heads ({min(en(k) for k in GH):.1f} to {max(en(k) for k in GH):.1f}). For hypoglycaemia the Transformer ranked "
        f"windows about as well as ridge regression and the GRU (AUROC {au('transformer'):.3f}), while the diffusion models gave the "
        f"better raw probabilities (Brier score {min(br(k) for k in DIF):.3f} to {max(br(k) for k in DIF):.3f} against "
        f"{br('transformer'):.3f} for the Transformer; expected calibration error {max(ec(k) for k in DIF):.3f} or less against "
        f"{min(ec(k) for k in GH):.3f} or more). Raw 90\\% intervals under-covered for every model ({min(raw.values()):.2f} to "
        f"{max(raw.values()):.2f}), and conformal correction on four validation patients brought coverage to "
        f"{min(conf.values()):.2f} to {max(conf.values()):.2f}, slightly above the target.\n\n"
        f"Models trained on Shanghai, where 100 of the 112 patients have type 2 diabetes, transferred well in accuracy. Applied unchanged to "
        f"the HUPA test patients, the Transformer was {abs(dT['transformer'].mean()):.2f} mg/dL from its retrained counterpart and the "
        f"diffusion twin {abs(dT['diffusion'].mean()):.2f}; ridge regression and the ridge + CVAE hybrid lost "
        f"{dT['ridge'].mean():.1f} and {dT['hybrid'].mean():.1f} mg/dL. Their uncertainty did not transfer. The raw 90\\% intervals "
        f"of the transferred generative models covered only {min(rawT.values()):.2f} to {max(rawT.values()):.2f} of the HUPA test values, "
        f"against {min(raw[k] for k in TRANSFER[1:]):.2f} to {max(raw[k] for k in TRANSFER[1:]):.2f} after retraining, as "
        f"expected when glucose varies more in the new patients than in the old. Conformal margins from four local validation "
        f"patients restored coverage to {span(list(confT.values()), 2)}. A twin built on one cohort can therefore be moved to another for "
        f"point forecasts, but its intervals have to be recalibrated on the new patients first. With four test patients per split "
        f"and the same 19 patients reused across splits, these comparisons are less precise than those on Shanghai.")
    T["ext_disc"] = (
        f" The same picture appeared in a second cohort of type 1 patients from Spain (Section~\\ref{{sec:ext}}): errors were "
        f"larger, but the models other than the plain CVAE again lay within {hi_r - lo_r:.1f} mg/dL of one another.")
    T["ext_concl"] = (
        f" On a second cohort, HUPA-UCM, the ranking, the CVAE penalty, the realism of diffusion samples and their better "
        f"hypoglycaemia probabilities all replicated, and Shanghai-trained models transferred with little loss in accuracy but "
        f"needed local recalibration of their intervals.")
    T["ext_abs"] = (f" Findings replicated on a second cohort (HUPA-UCM, {co['n_patients']} type 1 patients); Shanghai-trained "
                    f"models transferred after local recalibration.")
    return T
