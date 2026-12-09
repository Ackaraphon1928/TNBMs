# Rejurun Trajectory Lab v4 — TNBM only

The experiment trains only the **TNBM/MPS tensors**, then draws joint trajectories from the Born probabilities and decodes them using a fixed formula. It evaluates a single model.

## Getting started

1. `Rejurun_Trajectory_Lab_v4.html` — Offline English report with 15 figures, explanations of the results, and an interactive view of out-of-fold (OOF) trajectories and learned probabilities for each subject.
2. `Rejurun_Trajectory_Lab_v4.ipynb` — Detailed, self-contained notebook that defines variables, units, and shapes and explains the training and inference workflows. It follows Case 8 through input evidence, target encoding, TNBM likelihood, sampling, inverse decoding, and trajectory summaries. It includes executed outputs and embeds the source, data, checkpoints, and results.
3. `Rejurun_Trajectory_Lab_v4_Summary_EN.pdf` — Illustrated English report for reading and presenting.
4. `results/Insights_TH.md` — Findings, limitations, and priorities for developing the TNBM.

## Changes in v4

| Component | v4 |
|---|---|
| Predictive inputs | Age, sex, Fitzpatrick type, site, and baseline R0/R1/R6 only |
| Fixed target encoding | `ratio = y / (baseline + [0.01,0.01,1])`, with values in mm, mm, and percentage points, respectively |
| Target code | 0 represents an exact zero. Codes 1–32 represent 32 ratio bins in (0,2]. |
| Context | Hard evidence for categorical inputs and fixed numeric evidence grids for age and baseline measurements |
| Trainable parameters | Only real open-boundary MPS tensors, with 2,020 entries at bond dimension 2 |
| Loss | observed-data conditional negative log likelihood |
| Missing follow-up | Sum over all missing target codes using exact double-layer MPS contractions |
| Sampling | Sequential conditional categorical probabilities for 15 targets. Each draw is a complete trajectory. |
| Inverse | Multiply the bin midpoint by (baseline + offset), then enforce R1 <= R0. |
| Noise | The default inverse uses deterministic midpoints without random jitter. The model has no learned noise component. |

v4 removes the EVS circuit and readout, Gaussian baselines and controls, SVD and factor fitting, kernel outcome prediction, the learned scaler, and residual covariance. The earlier figures and results for those models are excluded.

**Representation change.** v4 replaces the rank-3 latent representation of 12 binary sites with 7 context sites and 15 categorical outcome sites, each with 33 states. It uses a categorical Born machine with a fixed decoder and contracts the MPS directly, without a 22-qubit circuit or enumeration of the 33^15 possible future states.

## Input / output contract

```python
from trajectory_v4 import TNBMTrajectory, table_arrays
import pandas as pd

wide = pd.read_csv('data/Rejuran_Mock_v2_Wide_78.csv')
X, Y, subject_id = table_arrays(wide)
model = TNBMTrajectory.load('results/final_TNBM.npz')
draws = model.impute(X.iloc[:2], n_draws=256, seed=123)
assert draws.shape == (2, 256, 5, 3)

# Optional refit. Only the TNBM tensors are optimized.
# model = TNBMTrajectory().fit(X, Y, subject_id)
codes, logp, trace = model.sample_codes(X.iloc[:1], 10, 123, return_trace=True)
```

The axes are record × draw × month × outcome. The months are `[1,2,3,5,8]` and the outcomes are `R0,R1,R6`. R0 and R1 are in mm. R6 is on the percentage scale, so the proportion 0.30 is stored as 30 to represent 30%. The original mock scenario allows R6 to exceed 100.

Baseline fields must be complete. Missing future values are NaN, and an observed zero maps to the exact zero atom. Inference excludes IDs, attendance, and future fields. `impute()` is a local baseline-only compatibility interface. The project provides no official SkinBench adapter.

## Recorded experiment results

The mock dataset has 26 independent synthetic subjects across 3 sites, for 78 records with 1,107 observed and 63 missing cells. The evaluation uses 3 whole-subject folds × the 3 partitions from v3 (seeds 11/29/47) and 256 draws per record. It averages sites and repeats within each subject before averaging across subjects.

| Metric | Value |
|---|---:|
| CRPS ↓ | 0.250520 |
| Energy ↓ | 0.308355 |
| Variogram ↓ | 0.057927 |
| MAE (normalized) ↓ | 0.347489 |
| Coverage90 (target 0.90) | 0.853324 |
| Width90 (normalized) | 1.325524 |
| Whole-trajectory Energy ↓ | 0.335738 |

v4 retains `crps_samples`, `training_scale`, `point_losses`, and `paired_t_details` verbatim from v3, along with the training-only evaluation normalization. The standard deviation belongs to the scorer and is used only for evaluation.

Coverage90 falls below its target. Coverage is 76.8% for periorbital and 94.8% for rejuvenation. Subgroup, correlation, and quantization diagnostics help identify where the TNBM still falls short. The pipeline changed between v3 and v4, so these results do not support a claim of improvement over v3.

The optimizer reached its 300-iteration budget in 7 of 9 outer fits and reported success in 2 of 9. The final full-data fit also reached the budget. Convergence remains unconfirmed. The run kept the original iteration budget and did not use the test results to select settings.

## Reproduce the experiment on CPU

```bash
python -m pip install -r requirements.txt
python validation_checks.py
python run_experiment.py
```

Run `python run_experiment.py --reuse-scores` to reuse the cached CV results, fit the final TNBM, and rebuild the analysis. The configuration must match the cache.

The configurable settings cover TNBM capacity and training, the fixed codec, and sampling.

```bash
python run_experiment.py --bond 2 --steps 300 --draws 256
```

`Config(positive_bins=32, ratio_upper=2, decode_mode='midpoint')` fixes the representation in advance. The optional `decode_mode='uniform'` uses fixed uniform within-bin dequantization. The main results use midpoint decoding, and the model does not learn a within-bin density.

To rebuild the HTML, notebook, and PDF after the run completes, use these commands.

```bash
python -m pip install -r requirements_report.txt
python build_artifacts.py
```

The notebook defaults to `RUN_CV=False` and loads the embedded CV results for a quick start. Set it to `True` to train and evaluate the 9 outer TNBMs again. A checkpoint is available for immediate inference in either mode. The HTML and PDF display precomputed results.

## Evidence and key files

- `results/final_TNBM.npz` stores only MPS weights, metadata, and training history. It contains no learned encoder, learned decoder, or reference donor table.
- `results/checkpoints/` contains the TNBM for each of the 9 folds so the fits can be inspected separately.
- `oof_TNBM_draws.npz` and `oof_TNBM_codes.npz` contain the joint draws and codes for each repeat.
- `oof_predictions_long.csv` records the true value (NaN when missing), median, mean, interval, and score for each record, month, and outcome.
- `fold_manifest.json` and `run_manifest.json` record the subjects in each fold, the fixed configuration, and the data hash.
- `probability_sampling_audit.csv` compares exact final-fit conditional marginals with empirical frequencies from 20,000 sampled trajectories.
- `worked_sample_trace.csv/.json`: uniform draw → conditional probability → code → ratio → native values
- `quantization_audit.csv` and `projection_audit.csv` document representation loss and the fraction of R1 values capped at R0.
- `correlations.csv`, `subgroups.csv`, and `observed_support.csv` document dependence, strata, and the number of subjects with observed data.
- `validation_checks.json`, `deliverable_QA.json`: numerical / data / deliverable checks
- `MANIFEST_SHA256.json` lists checksums for the bundle, excluding the manifest itself.

## Scope and limitations

The experiment uses synthetic mock data and classical CPU tensor contractions. It provides no clinical validation or evidence of treatment efficacy or quantum computational advantage. Additional draws leave the independent sample size fixed. Each subject’s 3 sites stay together during splitting, but the model treats their trajectories separately and does not model joint dependence across sites.

Marginalizing missing outcomes alone leaves potential bias from data missing not at random (MNAR). The bootstrap intervals and reproduced paired t-tests serve as descriptive diagnostics for repeated CV. Independent confirmatory inference would require separate evidence.

The underlying approach follows Han et al. (2018), [Unsupervised Generative Modeling Using Matrix Product States](https://arxiv.org/abs/1709.01662). This v4 implementation defines its own fixed clinical codec, input evidence, and conditional training procedure.
