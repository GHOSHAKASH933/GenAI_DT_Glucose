# GenAI_DT_Glucose

Code, results and manuscript source for **"Generative Digital Twins for Glucose Forecasting: A Reproducible Benchmark against Transformer and Diffusion Models on Real Patient Data"** (Akash Ghosh, Centre for AI and Machine Learning, Indian Statistical Institute, Kolkata; prepared for *MDPI Computers*).

A patient digital twin is often described as a generative model that can show many plausible futures for one person. Twin papers tend to claim more than they measure, so this repository tests those claims on real continuous glucose monitoring (CGM) records and keeps every number reproducible.

## What is in the study

- **Data:** ShanghaiT1DM and ShanghaiT2DM (Zhao et al., *Scientific Data* 2023): 112 patients, 125 records, CGM every 15 minutes with insulin and meal entries. Not copied here; see `data/README.md`.
- **Task:** forecast the next two hours of glucose from the previous two hours plus the insulin and meals recorded in the forecast window, and sample plausible trajectories.
- **Models (13):** ridge regression, GRU, Gaussian MLP, Transformer with a Gaussian head, quantile network with conformalised quantile regression (CQR), CVAE twin, diffusion twin, and hybrid twins that pair a base model (ridge or Transformer) with a generator (CVAE or diffusion) for the residual. Persistence and an MLP are in the core study.
- **Protocol:** whole patients go to train, validation or test (60/20/20, stratified by diabetes type); 8 random splits; bootstrap intervals and Wilcoxon tests across splits.
- **Measured:** accuracy at 30/60/120 min, Clarke error grid, CRPS, interval score and coverage (raw, pooled split-conformal and per-type Mondrian conformal), hypoglycaemia AUROC/Brier/sensitivity at fixed specificity/calibration, scenario realism, per-patient adaptation, 4-client federated training, int8 and distillation, subgroup and glycaemic-range breakdowns, input ablations, training-set size, latency.

## Results at a glance

Mean over 8 patient-level splits (seeds 0-7). RMSE, CRPS and interval score in mg/dL.

| Model | RMSE 60 | CRPS 60 | Interval score (conformal) | Coverage | AUROC hypo | Brier hypo | ECE hypo | Energy dist. | Latency (ms) |
|---|---|---|---|---|---|---|---|---|---|
| Ridge regression | 25.4 | – | – | – | 0.969 | – | – | – | 0.05 |
| GRU | 24.7 | – | – | – | 0.968 | – | – | – | 0.42 |
| Gaussian MLP | 25.0 | 12.8 | 106.5 | 0.908 | 0.970 | 0.024 | 0.031 | 2.24 | 0.18 |
| Transformer, Gaussian head | 25.0 | 12.7 | 105.2 | 0.911 | 0.974 | 0.022 | 0.030 | 2.23 | 0.60 |
| Quantile network + CQR | 24.8 | – | 101.9 | 0.895 | 0.941 | – | – | – | 0.11 |
| CVAE twin | 31.1 | 16.6 | 143.1 | 0.909 | 0.936 | 0.024 | 0.033 | 1.17 | 0.21 |
| Diffusion twin | 25.2 | 12.8 | 107.1 | 0.909 | 0.955 | 0.016 | 0.007 | 0.43 | 4.68 |
| Ridge + CVAE | 25.6 | 13.4 | 117.5 | 0.907 | 0.959 | 0.019 | 0.020 | 0.65 | 0.34 |
| Ridge + diffusion | 25.5 | 13.0 | 110.7 | 0.908 | 0.958 | 0.016 | 0.007 | 0.44 | 4.76 |
| Transformer + CVAE | 25.0 | 13.0 | 115.0 | 0.904 | 0.955 | 0.019 | 0.015 | 0.59 | 0.88 |
| Transformer + diffusion | 25.0 | 12.8 | 108.9 | 0.907 | 0.952 | 0.017 | 0.007 | 0.45 | 5.27 |

Values are means over splits; the paper reports bootstrap intervals and per-split counts. Reading the table:

- Ridge regression, the GRU, the Gaussian MLP, the Transformer and the quantile network sit within 0.6 mg/dL of each other at 60 minutes.
- The plain CVAE twin is the odd one out (31.1 mg/dL). The diffusion twin, with no linear base, is not (25.2), so the accuracy penalty comes from the CVAE and not from generative twins as a class.
- Gaussian-head samples zigzag from step to step, while diffusion samples are smooth and about five times closer to real trajectories in energy distance.
- For hypoglycaemia the Transformer ranks best (AUROC) and the diffusion models give the better raw probabilities (Brier score, ECE). Part of that advantage comes from sampling whole trajectories: shuffling the diffusion samples step by step, which keeps every per-step distribution, worsens its calibration in 8 of 8 splits and covers about 30% of the gap. Recalibrating the Transformer on validation patients (isotonic regression) brings its Brier score from 0.022 to 0.016, level with the diffusion twin, at an unchanged AUROC.
- Raw 90% intervals under-cover for every model. Pooled split-conformal correction fixes the average but leaves type 1 patients at 0.84–0.88. A separate (Mondrian) correction for each diabetes type brings them to 0.89–0.91, higher in all 8 splits for 8 of 9 models, with an unchanged interval score. The catch is that each validation split holds only two or three type 1 patients, so on a single split type 1 coverage ranges from 0.83 to 0.98.
- Adapting to a new patient, federated averaging for dissimilar clients and int8 quantisation did not give the gains that twin proposals usually claim (details in the paper).

![Accuracy against scenario realism](results/figures/fig6_tradeoff.png)
![Calibration](results/figures/fig7_calibration.png)
![Sampled scenarios](results/figures/fig8_scenarios_adv.png)


## Reproducing

```bash
pip install -r requirements.txt
# put the Shanghai files into data/ (see data/README.md)
make test          # 24 unit tests and a synthetic end-to-end smoke test, about 30 s
make quick         # 2-epoch pass of the extended benchmark on the real data
make experiments   # full study, 8 seeds; several hours on 2 CPU cores
make followup      # follow-up analyses (joint vs marginal, recalibration, DDIM steps), 8 seeds in 4 processes
make summary       # headline table as results/summary.md
make paper         # tables, figures and main.tex from results/*.json (needs the manuscript files, see below)
```

CPU only; no GPU is used. Seeds are fixed, and the result files in `results/` are the single source of truth for the manuscript. No number in the paper is typed by hand: `paper1/paper/fill_p1.py` writes them from the JSON files and stops if a reference or placeholder is missing.

## Layout

```
genai_dt/         shared library: windowing constants, CVAE twin, baselines, federated training
realdata/         loader for the Shanghai records (15-minute grid, glucose/insulin/meal channels)
paper1/           experiments
  p1_experiments.py   core study: accuracy, probabilistic quality, hypoglycaemia, realism,
                      adaptation, federated training, edge compression
  p1_hybrid.py        hybrid twin (ridge + CVAE residual)
  p1_advanced.py      Transformer, diffusion, CQR, base x generator hybrids, subgroup and
                      calibration analyses, ablations, training-set size
  p1_followup.py      follow-up: joint against marginal hypoglycaemia probabilities, recalibration,
                      number of DDIM sampling steps
  p1_fedcheck.py      follow-up: centralised against federated training with the same learning-rate restarts
  p1_realism_check.py follow-up: where the CVAE twin's run-to-run change in energy distance comes from
  p1_history.py       follow-up: ridge, Gaussian MLP, GRU and Transformer with 2, 6 and 12 h of history
  p1_crossfit.py      follow-up: hybrid generators trained on in-sample or cross-fitted residuals of their base
  p1_external.py      external validation on the HUPA-UCM cohort (retrained and Shanghai-trained models)
  merge_runs.py       merges result files from parallel processes
  latency_bench.py    latency and parameter counts on an idle CPU thread
  windowing.py        windows and patient-level splits
  summarise.py        headline table (Markdown) from the result files
paper1/paper/     table, figure and LaTeX-assembly scripts and references; the manuscript text itself is not
                  published here (it is held back until after the journal's similarity check)
results/          JSON results and logs of every run, summary.md and three key figures
tests/            unit tests and a smoke test
```

## Changes since the submitted version

- **Per-type (Mondrian) conformal intervals.** `p1_advanced.py` now stores, next to the pooled split-conformal interval
  (`interval_conf`), an interval whose correction is computed separately for type 1 and type 2 validation windows
  (`interval_mondrian`, with `Q_T1DM`, `Q_T2DM` and the number of validation windows per type). Since the full rerun
  below, both come from the same runs (`results/paper1_advanced.json`); the separate second run of the extended
  benchmark is no longer needed and has been removed. The per-type results are in the table at the end of
  `results/summary.md` and in a new subsection of the paper.
- **Full rerun (28 Nov 2026).** Every experiment except the latency benchmark was run again with 8 seeds on the current
  copy of the ShanghaiT1DM/T2DM files, and `results/` now holds that run. The data had been downloaded again after the
  earlier results were made and gives about 0.2% more training windows (validation and test windows are unchanged).
  Ridge regression and the GRU reproduce exactly; the other models moved by about 0.1 mg/dL, and no conclusion changed.
  The scenario-realism (energy distance) results moved the most: the diffusion twin's samples came out closer to real
  traces (0.43 against 0.59 before). `results/paper1_latency.json` is kept from the earlier run on an idle machine; the
  timings in the edge-deployment table are measured inside the training runs and were slower in this rerun because
  other jobs shared the machine. One follow-up process ran out of memory at seed 1; that seed was rerun on its own
  (`paper1_followup_a_seed1.log`).
- **Follow-up analyses** (`paper1/p1_followup.py`, `results/paper1_followup.json`, logs `paper1_followup_*.log`). They
  answer three questions the paper had left open, on the same splits and training recipes, retraining the Gaussian MLP,
  the Transformer and the diffusion twin:
  1. *Why are diffusion probabilities better calibrated?* Gaussian-head models are well calibrated for a single-step
     event (ECE about 0.011) and poorly for the hour-long event (about 0.03). Shuffling the diffusion samples across draws
     at each step raises its Brier score from 0.0160 to 0.0181 and its ECE from 0.007 to 0.013 in 8 of 8 splits. That is
     about 30% of the gap to the Gaussian-head models; the rest lies in the per-step distributions.
  2. *Can recalibration fix the Transformer?* Yes. Isotonic regression fitted on validation patients lowers its Brier
     score from 0.0222 to 0.0162 and its ECE from 0.030 to 0.004 (8 of 8 splits), level with the diffusion twin, with
     AUROC unchanged at 0.973.
  3. *Can the diffusion sampler be made cheaper?* Ten DDIM steps take a little over half the time of 15 and cost 0.4 mg/dL
     in RMSE. Five steps break the sampler.
- **Federated follow-up** (`paper1/p1_fedcheck.py`, `results/paper1_fedcheck.json`, logs `paper1_fedcheck_*.log`).
  The centralised twin was slightly worse than federated averaging for the type 2 clients (29.1 against 28.3 mg/dL).
  Federated averaging restarts its learning-rate schedule in each of its 8 rounds, so the follow-up trained on the
  pooled data with the same 8 rounds of 3 epochs: 28.1 mg/dL, better than federated averaging retrained in the same run
  (28.4) and than one 24-epoch run (29.5), in 8 of 8 splits each. The gap came from the restarted schedule, not from
  federation. The retrained federated model came within 0.11 mg/dL of the stored type 2 result in every split.
- **Realism follow-up** (`paper1/p1_realism_check.py`, `results/paper1_realism_check.json`, logs `paper1_realism_*.log`).
  The plain twin's energy distance had moved by 0.44 between two runs against 0.08 for the Gaussian MLP, but the
  Gaussian MLP had been scored on the same window subset both times and the twin had not. Scored on ten subsets with
  fresh draws, one trained twin moves by 0.46 between scorings and the Gaussian MLP by 0.26 (8 of 8 splits). Retraining
  adds about the same for both (0.35 and 0.33), 50 epochs instead of 25 changes nothing (1.37 against 1.38), and the
  other KL weight (0.1) is far worse (10.5). The apparent instability is mostly measurement noise.
- **History follow-up** (`paper1/p1_history.py`, `results/paper1_history.json`, logs `paper1_history_*.log`).
  Ridge regression, the Gaussian MLP, the GRU and the Transformer retrained with 2, 6 and 12 h of history, all scored
  on the same test windows (forecast starts with 12 gap-free hours before them, about 96% of the standard test
  windows). Ridge regression with 2 h refitted on the standard windows reproduces `paper1_advanced.json` exactly.
  With 12 h instead of 2 h the GRU's 60-minute RMSE fell from 24.72 to 23.95 mg/dL and the Transformer's from 24.80
  to 24.12 (8 of 8 splits each; 2.0 and 1.9 mg/dL at 120 minutes). Ridge regression gained 0.25 mg/dL and the
  Gaussian MLP none at 60 minutes. The gain came from the type 2 patients; type 1 patients did not gain. Longer
  history helps the sequence models, but modestly: their margin over ridge regression grew from about 0.6 to
  about 1.1 mg/dL.
  ```
  python paper1/p1_history.py --start 0 --seeds 8 --out results/paper1_history.json   # about 30 minutes per seed
  ```
- **Cross-fit follow-up** (`paper1/p1_crossfit.py`, `results/paper1_crossfit.json`, logs `paper1_crossfit_*.log`).
  The generators of the four hybrids (ridge or Transformer base, CVAE or diffusion generator) trained on in-sample
  residuals of the base, as in the main runs, or on cross-fitted residuals (base refitted on 4 of 5 patient groups,
  residuals taken on the fifth). The in-sample arm reproduces `paper1_advanced.json` (three hybrids exactly, the
  ridge + CVAE hybrid to within 0.05 mg/dL). In-sample residuals understate the test error little for ridge
  (60-minute residual RMSE 24.81 in-sample, 25.05 cross-fitted, 25.39 on test patients) and more for the Transformer
  (23.60, 24.57, 24.83). Cross-fitting raised raw 90% coverage of the Transformer hybrids from 0.828 to 0.840 (CVAE)
  and 0.820 to 0.832 (diffusion), 8 of 8 splits, and lowered their interval scores; the ridge hybrids changed by
  0.003 at most. RMSE and conformal coverage did not change. So in-sample residuals explain under a fifth of the
  hybrids' under-coverage; the rest comes from the generators.
  ```
  python paper1/p1_crossfit.py --start 0 --seeds 8 --out results/paper1_crossfit.json   # about 25 minutes per seed
  ```
- **External validation on a second cohort** (`paper1/p1_external.py`, `realdata/hupa.py`, `results/paper1_external.json`,
  `results/hupa_cohort.json`, logs `paper1_external_*.log`). HUPA-UCM (Mendeley Data, CC BY 4.0; see `data/README.md`):
  19 of 25 adults with type 1 diabetes after the loader's exclusions, first 14 days each, same 8 seeds, four test
  patients per split. The eleven models retrained on HUPA with the Shanghai recipe (KL weight fixed at 0.5) are harder
  pressed (ridge 37.2 mg/dL at 60 minutes against 25.4 on Shanghai), but the findings replicate: the ten models other
  than the plain CVAE lie within 0.8 mg/dL, the GRU is best (8/8 splits ahead of ridge), the CVAE twin is 4.7 mg/dL
  behind (8/8), the ranking correlates with Shanghai (Spearman 0.71), diffusion samples are again the most realistic and
  give the best raw hypoglycaemia probabilities. Ridge, the Transformer, the hybrid and the diffusion twin trained on
  Shanghai and applied unchanged lose 0.05 to 0.9 mg/dL, but the raw coverage of the generative ones falls to 0.69 to
  0.80; conformal margins from four local validation patients restore about 0.92.
  ```
  python paper1/p1_external.py --seeds 0-7 --out results/paper1_external.json   # about 8 minutes per seed
  python realdata/hupa.py data --json > results/hupa_cohort.json
  ```
- The paper now cites the companion study (below) where it leaves the treatment question to separate work.
- `.gitignore` no longer hides the run logs in `results/`, and keeps the manuscript files and Overleaf zips out of the
  repository.
- `paper1/summarise.py` was broken by an editing error in the previous commit. It is fixed, and a test now runs it.

## Companion paper

The same author's second study, *When a Digital Twin Should Decline to Answer: Treatment-Effect Validity, Positivity
and Calibrated Abstention in Generative Digital Twins* (code in the separate repository
`GenAI_DT_Decline`), asks a different question. This benchmark compares forecasters and asks how accurate and how
well calibrated they are. The companion paper asks whether a generative twin learns the causal effect of insulin and
whether it can be trusted to choose doses. It works mainly in simulation, where the true effect is known, and it uses
the Shanghai records only to check direction of effect, action support and coverage. The two papers share the data
loader and the CVAE implementation. They do not share experiments, tables or figures.

## Limits worth knowing

Only 12 patients have type 1 diabetes, all splits draw on one pool of 112 patients, and there is no external validation cohort yet. Meals carry no carbohydrate amounts. The neural baselines are small and were not tuned beyond a fixed recipe. The twin forecasts glucose given the insulin and meals that were actually recorded; it has not been evaluated for choosing doses and must not be used that way. This is research code and not a medical device.


## Licence and citation

Code: MIT (`LICENSE`). The Shanghai data keep their own CC BY 4.0 licence and must be cited as Zhao et al. (2023). Citation metadata is in `CITATION.cff`.
