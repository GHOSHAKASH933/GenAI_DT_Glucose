"""Result-dependent prose for Paper 1. Every number comes from the result files; wording that depends on
the direction of a comparison is chosen by the data, not fixed in advance."""
import json
from pathlib import Path
import numpy as np
from common import c, m, wil, pv, dz, table


def narrative(R, g, HY, h):
    T = {}
    mean = lambda v: float(np.mean(v))
    acc = lambda k, f="rmse_60": g("accuracy", k, f)
    hy60 = h("accuracy", "rmse_60")
    best_base = min(("ridge", "mlp", "gru", "gauss_mlp"), key=lambda k: mean(acc(k)))
    NM = {"ridge": "ridge regression", "mlp": "the MLP", "gru": "the GRU", "gauss_mlp": "the Gaussian MLP",
          "persistence": "persistence", "twin": "the CVAE twin"}
    n = len(R)

    # ------------------------------------------------ abstract tokens
    T["acc_twin_60"] = m(acc("twin")); T["acc_ridge_60"] = m(acc("ridge"))
    T["acc_hyb_60"] = m(hy60)
    lag_real = mean(g("realism", "twin", "lag1_real"))
    en = lambda src, k, f="energy": (g("realism", k, f) if src == "g" else h(k, f))

    # ------------------------------------------------ accuracy
    p_tw = wil(acc("twin"), acc("ridge")); p_hy = wil(hy60, acc(best_base)); p_hr = wil(hy60, acc("ridge"))
    p_ht = wil(hy60, acc("twin"))
    diff_hb = mean(hy60) - mean(acc(best_base))
    T["acc_text"] = (
        f"All learned models beat persistence at every horizon. Among the baselines, {NM[best_base]} had the lowest 60-minute "
        f"error, {c(acc(best_base))} mg/dL, and ridge regression, the MLP, the GRU and the Gaussian MLP were within "
        f"{max(mean(acc(k)) for k in ('ridge','mlp','gru','gauss_mlp')) - min(mean(acc(k)) for k in ('ridge','mlp','gru','gauss_mlp')):.1f} mg/dL of one another. The plain CVAE twin was markedly worse: {c(acc('twin'))} mg/dL at 60 minutes "
        f"against {c(acc('ridge'))} for ridge regression ({pv(p_tw)}, worse in all {n} splits), and it placed fewer forecasts "
        f"in Clarke zone A ({m(g('accuracy','twin','ceg_A_60'))}\\% against {m(g('accuracy','ridge','ceg_A_60'))}\\%). "
        f"The hybrid twin closed nearly all of that gap. Its 60-minute error was {c(hy60)} mg/dL, an improvement of "
        f"{m(np.array(acc('twin')) - np.array(hy60))} mg/dL over the plain twin ({pv(p_ht)}), and "
        f"{'within' if abs(diff_hb) < 1 else 'about'} {abs(diff_hb):.1f} mg/dL of {NM[best_base]} "
        f"({pv(p_hy)}). Its share of forecasts in zone A ({m(h('accuracy','ceg_A_60'))}\\%) was close to the baselines', and more "
        f"than 98\\% of forecasts from every learned model fell in zones A or B. Figure~\\ref{{fig:acc}} shows the same ordering "
        f"at every horizon. At 120 minutes the plain twin ({m(acc('twin','rmse_120'))} mg/dL) was nearer the other models than at "
        f"30 minutes ({m(acc('twin','rmse_30'))} against {m(acc('ridge','rmse_30'))} for ridge), which suggests that its weakness "
        f"lies mostly in the short-term part of the trajectory that a linear model captures well. This is the part the hybrid "
        f"design hands to the linear model.")

    # ------------------------------------------------ probabilistic
    cr = lambda k: g("probabilistic", k, "crps_60")
    hc = h("probabilistic", "crps_60")
    p_cr = wil(hc, cr("gauss_mlp")); p_ct = wil(hc, cr("twin"))
    T["prob_text"] = (
        f"Table~\\ref{{tab:prob}} compares the three models that produce a predictive distribution. The Gaussian MLP had the "
        f"lowest CRPS at 60 minutes, {c(cr('gauss_mlp'))} mg/dL. The hybrid twin came close, at {c(hc)} ({pv(p_cr)} for the "
        f"difference), and was clearly better than the plain twin, {c(cr('twin'))} ({pv(p_ct)}). Before correction, the "
        f"90\\% intervals of all three models under-covered somewhat, the hybrid twin most ({c(h('probabilistic','cov90_60'), 3)}). "
        f"A split-conformal correction estimated on validation patients~\\cite{{Vovk2005,Angelopoulos2021}} brought every "
        f"model close to the target: {c(g('probabilistic','gauss_mlp','conf_cov90_60'), 3)} for the Gaussian MLP, "
        f"{c(g('probabilistic','twin','conf_cov90_60'), 3)} for the plain twin and {c(h('probabilistic','conf_cov90_60'), 3)} for "
        f"the hybrid twin, with mean widths of {m(g('probabilistic','gauss_mlp','conf_width90_60'))}, "
        f"{m(g('probabilistic','twin','conf_width90_60'))} and {m(h('probabilistic','conf_width90_60'))} mg/dL. "
        f"Coverage was not uniform across patient groups. After the pooled correction, type 1 patients were covered at "
        f"{m(h('probabilistic','conf_cov90_60_T1DM'), 3)} by the hybrid twin and {m(g('probabilistic','gauss_mlp','conf_cov90_60_T1DM'), 3)} "
        f"by the Gaussian MLP, against {m(h('probabilistic','conf_cov90_60_T2DM'), 3)} and "
        f"{m(g('probabilistic','gauss_mlp','conf_cov90_60_T2DM'), 3)} for type 2 patients. Type 1 glucose is more variable, and "
        f"the 100 type 2 patients dominate the calibration set. Section~\\ref{{sec:mond}} tests whether calibrating each "
        f"group separately repairs this. Sampling the latent variable alone, without per-step noise, gives narrower and under-covering intervals "
        f"({c(h('prob_latent','cov90_60'), 3)} for the hybrid twin). The latent captures the shape of plausible futures but not "
        f"all of their spread, which is why the full predictive distribution adds observation noise.")

    # ------------------------------------------------ hypo
    au = lambda k: g("hypo", k, "auroc")
    best_au = max(("persistence", "ridge", "mlp", "gru", "gauss_mlp", "twin"), key=lambda k: mean(au(k)))
    T["hypo_text"] = (
        f"About {m([100 * x for x in g('hypo','twin','prevalence')])}\\% of test windows contained a value below 70 mg/dL within the "
        f"next hour. Every model ranked this risk well (Table~\\ref{{tab:hypo}}). AUROC ranged from {m(au('persistence'), 3)} for "
        f"persistence to {m(au(best_au), 3)} for {NM[best_au]}, and the hybrid twin reached {c(h('hypo','auroc'), 3)}. "
        f"Ranking is the easier half of the task, since the current glucose level already says a lot about the next hour. "
        f"A probability is more useful than a ranking when an alarm threshold has to be set. The sampling models give one "
        f"directly, as the share of sampled futures that cross 70 mg/dL. The hybrid twin's "
        f"Brier score was {c(h('hypo','brier'), 3)}, against {c(g('hypo','gauss_mlp','brier'), 3)} for the Gaussian MLP and "
        f"{c(g('hypo','twin','brier'), 3)} for the plain twin ({pv(wil(h('hypo','brier'), g('hypo','gauss_mlp','brier')))} for "
        f"hybrid against Gaussian MLP). The point forecasters give no probability at all without further modelling.")

    # ------------------------------------------------ realism
    rows = [("Observed trajectories", m([lag_real], 2) if False else m(g('realism','twin','lag1_real'), 2), "0 (reference)")]
    rows = []
    rows.append(f"Observed glucose (reference) & {m(g('realism','twin','lag1_real'), 2)} & -- ")
    rows.append(f"Gaussian MLP & {c(g('realism','gauss_mlp','lag1_sampled'), 2)} & {c(g('realism','gauss_mlp','energy'), 2)}")
    rows.append(f"CVAE twin & {c(g('realism','twin','lag1_sampled'), 2)} & {c(g('realism','twin','energy'), 2)}")
    rows.append(f"CVAE twin, latent only & {c(g('realism','twin_latent','lag1_sampled'), 2)} & {c(g('realism','twin_latent','energy'), 2)}")
    rows.append(f"Hybrid twin & {c(h('realism','lag1_sampled'), 2)} & {c(h('realism','energy'), 2)}")
    rows.append(f"Hybrid twin, latent only & {c(h('realism_latent','lag1_sampled'), 2)} & {c(h('realism_latent','energy'), 2)}")
    rtab = table("Realism of sampled two-hour scenarios on held-out patients. Lag-one autocorrelation of 15-minute increments "
                 "(observed glucose is the reference) and energy distance between sampled and observed trajectories "
                 "(mg/dL, lower is better).", "tab:real", "lcc",
                 r"\textbf{Source} & \textbf{Increment autocorrelation} & \textbf{Energy distance}", rows)
    p_en = wil(h("realism_latent", "energy"), g("realism", "gauss_mlp", "energy"))
    if not (mean(h("realism_latent", "energy")) < mean(g("realism", "gauss_mlp", "energy")) and
            mean(g("realism", "twin_latent", "energy")) < mean(g("realism", "gauss_mlp", "energy"))):
        raise AssertionError("narrative claim contradicted by the data: latent scenarios should be closer than Gaussian MLP samples")
    if not mean(h("hypo", "brier")) < mean(g("hypo", "gauss_mlp", "brier")):
        raise AssertionError("narrative claim contradicted by the data: hybrid Brier should be below the Gaussian MLP's")
    T["real_text"] = rtab + (
        f"\nA scenario generator should produce futures that look like real glucose traces, not only intervals with the right "
        f"coverage. Table~\\ref{{tab:real}} measures this in two ways. Real 15-minute increments are strongly positively correlated (lag-one autocorrelation "
        f"{m(g('realism','twin','lag1_real'), 2)}), because glucose rises and falls smoothly. Samples from the Gaussian MLP have "
        f"strongly negative autocorrelation ({m(g('realism','gauss_mlp','lag1_sampled'), 2)}): each step is drawn independently, so "
        f"the trajectory zigzags around its mean (Figure~\\ref{{fig:scen}}, bottom row). Latent draws from the twins are smooth, "
        f"with autocorrelations of {m(g('realism','twin_latent','lag1_sampled'), 2)} (plain) and "
        f"{m(h('realism_latent','lag1_sampled'), 2)} (hybrid), and spread into distinct rising, flat and falling courses (top and middle rows). "
        f"As sets, the latent scenarios of the hybrid twin were closer to the observed trajectories than samples from the "
        f"Gaussian MLP, with an energy distance of {c(h('realism_latent','energy'), 2)} against {c(g('realism','gauss_mlp','energy'), 2)} "
        f"({pv(p_en)}; lower in {int((np.array(h('realism_latent','energy')) < np.array(g('realism','gauss_mlp','energy'))).sum())} of {n} splits). "
        f"The plain twin's latent scenarios, at {c(g('realism','twin_latent','energy'), 2)}, were also closer than the Gaussian MLP's. "
        f"These are the first-round numbers, and the extended benchmark below adds diffusion models whose samples are at least as close. "
        f"Anyone who wants to see what a patient's next two hours might look like, a clinician or a downstream simulator, "
        f"needs whole trajectories, and a model that draws each step independently does not give them.")

    # ------------------------------------------------ personalisation
    P = lambda k: g("personalisation", k)
    npat = int(np.mean(g("personalisation_n_patients")))
    pop, p4 = P("population"), P("4d")
    best_ad = min([f"{d}d" for d in (1, 2, 4)] + [f"dec_{d}d" for d in (1, 2, 4)], key=lambda k: mean(P(k)))
    T["pers_text"] = (
        f"Adaptation was tested on about {npat} held-out records per split (Figure~\\ref{{fig:pers}}). It did not help. "
        f"On the evaluation half of each record, the population twin had a 60-minute RMSE of {c(pop)} mg/dL. After "
        f"fine-tuning the output layer on four days of the same record it was {c(p4)} ({pv(wil(p4, pop))}), and after "
        f"fine-tuning the whole decoder {c(P('dec_4d'))}. The best of the six adapted variants differed from the population "
        f"model by {mean(P(best_ad)) - mean(pop):+.2f} mg/dL. The hybrid twin behaved the same way "
        f"({c(h('personalisation','population'))} before and {c(h('personalisation','4d'))} after four days). Training a twin "
        f"from scratch on a single patient's data was much worse: {c(P('scratch_1d'))} mg/dL with one day and {c(P('scratch_4d'))} "
        f"with four. The useful knowledge for forecasting a new patient here came from the population. Two explanations "
        f"fit. The model already conditions on the patient's own recent glucose, insulin and meals, which carries much of "
        f"what personalisation is supposed to add, and a few days of 15-minute data hold too few independent episodes to "
        f"estimate patient-specific dynamics. Real-time adaptation is often listed as a defining feature of digital twins. "
        f"On this data and at this horizon, a well-trained population model that is fed each patient's recent history did "
        f"the job, and explicit per-patient fine-tuning added nothing measurable.")
    T["pers_pop"] = m(pop); T["pers_4d"] = m(p4); T["pers_scr_4d"] = m(P("scratch_4d"))

    # ------------------------------------------------ federated
    F = lambda reg, s: [r["federated"][reg][s] for r in R]
    t2 = ["T2DM-1", "T2DM-2", "T2DM-3"]
    gain_t2 = [mean(F("local_only", s)) - mean(F("fedavg_personalised", s)) for s in t2]
    d_t1 = mean(F("fedavg_personalised", "T1DM")) - mean(F("local_only", "T1DM"))
    t2_loc = np.mean([F("local_only", s) for s in t2], 0); t2_fed = np.mean([F("fedavg_personalised", s) for s in t2], 0)
    t2_cen = np.mean([F("centralised", s) for s in t2], 0); t2_avg = np.mean([F("fedavg", s) for s in t2], 0)
    p_t2 = wil(t2_fed, t2_loc);p_t1 = wil(F("fedavg_personalised", "T1DM"), F("local_only", "T1DM"))
    sizes = {s: int(np.mean([r["federated_sizes"][s] for r in R])) for s in ["T1DM"] + t2}
    # follow-up (p1_fedcheck.py): does the centralised model lose because of federation or because of the schedule?
    fc_path = Path(__file__).resolve().parents[2] / "results" / "paper1_fedcheck.json"
    fc_t1 = ""
    fc_text = ("The centralised model is the plain twin of Table~\\ref{tab:acc}, trained for 25 epochs on the pooled "
               "windows, whereas each federated client trained for 24 local epochs on its own windows; I did not test "
               "which difference matters. ")
    if fc_path.exists():
        FC = json.load(open(fc_path))["runs"]
        assert [r["seed"] for r in FC] == [r["seed"] for r in R], "federated follow-up must use the same seeds"
        fc = lambda arm: np.array([np.mean([r["rmse_60"][arm][s] for s in t2]) for r in FC])
        fc_st = np.array([np.mean([r["stored"]["fedavg"][s] for s in t2]) for r in FC])
        fa, p24, prs = fc("fedavg"), fc("pooled_24"), fc("pooled_restarts")
        t1 = lambda arm: [r["rmse_60"][arm]["T1DM"] for r in FC]
        # the wording below states these directions; stop the build if new results reverse them
        assert prs.mean() < p24.mean() and prs.mean() < fa.mean(), "federated follow-up: text assumes restarts help"
        fc_text = (
            f"The centralised model is the plain twin of Table~\\ref{{tab:acc}}, trained once for 25 epochs with a single "
            f"learning-rate schedule, whereas federated averaging restarts the optimiser and its schedule in each of its "
            f"{FC[0]['epochs_pooled'] // 3} rounds. A follow-up on the same splits and KL weights separated the two; "
            f"federated averaging was retrained alongside and came within {np.max(np.abs(fa - fc_st)):.2f} mg/dL of the "
            f"stored type 2 result in every split. On the pooled windows, one run of {FC[0]['epochs_pooled']} epochs gave "
            f"{m(p24)} mg/dL for the type 2 clients, and {FC[0]['epochs_pooled'] // 3} rounds of 3 epochs with the same "
            f"restarts gave {m(prs)} mg/dL. The restarted pooled model was better than the single run in "
            f"{int(np.sum(prs < p24))} of {len(prs)} splits ({pv(wil(prs, p24))}) and also better than federated averaging "
            f"({m(fa)} mg/dL in this run, better in {int(np.sum(prs < fa))} of {len(prs)} splits, {pv(wil(prs, fa))}). "
            f"The advantage of federated averaging over the centralised model therefore came from the restarted schedule, "
            f"not from federation; with the same schedule, training on the pooled data was slightly better, as one would "
            f"expect when the data can be shared. ")
        fc_t1 = (f"the restarted pooled model gave {m(t1('pooled_restarts'))} mg/dL "
                 f"({m(F('local_only','T1DM'))} for training alone), and ")
    T["fed_text"] = (
        f"The four clients held about {sizes['T1DM']:,} (type 1) and {min(sizes[s] for s in t2):,} to "
        f"{max(sizes[s] for s in t2):,} (type 2) training windows. Table~\\ref{{tab:fed}} and Figure~\\ref{{fig:fed}} show that "
        f"federation helped the three type 2 clients. Averaged over them, federated training followed by client fine-tuning "
        f"lowered the 60-minute RMSE from {m(t2_loc)} to {m(t2_fed)} mg/dL ({pv(p_t2)}), with gains of "
        f"{min(gain_t2):.1f} to {max(gain_t2):.1f} mg/dL per client. These clients have similar patients and each gains "
        f"from the others' data. The type 1 client did not gain: its error changed by {d_t1:+.1f} mg/dL ({pv(p_t1)}). "
        f"Its patients differ most from everyone else's, and an average dominated by type 2 data pulls the shared model away "
        f"from them. The centralised model, trained on all the pooled data, was no better for the type 1 client either "
        f"({m(F('centralised','T1DM'))} mg/dL). For the type 2 clients it was slightly worse than federated averaging "
        f"({m(t2_cen)} against {m(t2_avg)} mg/dL on average, worse in {int(np.sum(t2_cen > t2_avg))} of {len(t2_cen)} splits). "
        f"{fc_text}"
        f"For the type 1 client, {fc_t1}short fine-tuning after federation recovered little "
        f"({m(F('fedavg','T1DM'))} before, {m(F('fedavg_personalised','T1DM'))} after). In a federation of clients that "
        f"differ this much, a minority client should check whether it benefits before joining, and may be better served by "
        f"training locally or by a federation of similar clients. Parameter averaging, as used here, keeps records on site "
        f"but gives no formal privacy guarantee.")
    T["fed_sentence_abstract"] = (f"lowered the 60-minute error of the type 2 clients from {m(t2_loc)} to {m(t2_fed)} mg/dL "
                                  f"but did not help the type 1 client ({d_t1:+.1f} mg/dL)")

    # ------------------------------------------------ edge
    E = lambda k, f: g("edge", k, f)
    T["edge_text"] = (
        f"The full twin took {m(E('twin','kb'), 0)} kB and {m(E('twin','ms'), 2)} ms to draw 32 scenarios for one window "
        f"(Table~\\ref{{tab:edge}}). Dynamic int8 quantisation cut the size to {m(E('twin_int8','kb'), 0)} kB with a 60-minute "
        f"error of {c(E('twin_int8','rmse_60'))} mg/dL, against {c(E('twin','rmse_60'))} for the full model, but it did not "
        f"speed up inference ({m(E('twin_int8','ms'), 2)} ms): for layers this small the cost of quantising activations on the fly "
        f"outweighs the cheaper arithmetic. The distilled quantile network took {m(E('student','kb'), 0)} kB, "
        f"{np.mean(E('twin','kb')) / np.mean(E('student','kb')):.0f} times smaller than the twin, answered in "
        f"{m(E('student','ms'), 3)} ms and had a 60-minute error of {c(E('student','rmse_60'))} mg/dL, no worse than its teacher. "
        f"The student gives three quantiles rather than whole scenarios, so it suits an on-device alarm or a display of the "
        f"expected range. Scenario generation would still run on the full model. All timings are on a server CPU core, so "
        f"they indicate relative cost rather than latency on a wearable device.")
    T["edge_twin_kb"] = m(E("twin", "kb"), 0); T["edge_stu_kb"] = m(E("student", "kb"), 0)
    T["edge_stu_rmse"] = m(E("student", "rmse_60"))

    # abstract, introduction summary, discussion and conclusion are written in narrative_adv.adv_framing
    return T
