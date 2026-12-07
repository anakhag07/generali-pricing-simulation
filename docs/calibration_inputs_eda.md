# Generali input roles and EDA — 2026-12-05

**Subsequent user clarification:** `Y_G_Loss` is observed loss. The uncertainty
described in the original audit below records what the files alone established
at audit time; it is not evidence that this target was replaced by predictions.
The new [previous-year-only MLP study](generali_residual_basis_study.md#previous-year-only-gpu-mlp-comparison)
uses this clarification to form observed-profit residuals. Its training,
validation and test rows all come from the previous-year file; the 2023
calibration dataset is reserved for later independent work.

The newly supplied previous-year CSV contains **2022 policy starts**, not 2023
starts. Nearly all policies end in 2023. It has no explicit prediction columns:
the filename alone does not establish that predictions were exported, or whether
`Y_G_Loss` is observed loss or a generated technical-price estimate.

## Current files and intended uses

| Actual file under `src/data/` | Rows | Policy start year | Intended use |
|---|---:|---:|---|
| `dataset-train-test.csv` | 740,667 | 2023 | Original training/test source; legacy runtime loaders retain these rows. |
| `dataset-calibration-split.csv` | 705,311 | 2023 | Calibration using only `split=held_out`, subject to existing eligibility and training-ID exclusion safeguards. |
| `dataset-heldout-prev-year.csv` | 186,153 | 2022 | Reserved for fitting phi. |

The optimization cohort is **undecided**. No phi fit, model training, policy
optimization, or calibration-band estimation was performed in this audit.
The subsequent requested previous-year 80/20 split is documented below; it
does not select an optimization cohort or train a representation.
The `train-test` filename describes the original source's role, not an embedded
split column: it has no train/test labels. The calibration file has 530,093
`train`, 5,000 `held_out`, and 170,218 unlabeled rows. Unlabeled rows are excluded
from calibration. Removing the one held-out policy ID also present in training
leaves 4,999 eligible calibration rows. Historical completed cohorts remain as recorded.

All three paths are regular files, not symlinks. File bytes, row order, columns
and values were preserved. Metadata exports `DATASET_PATH` for the legacy
training/test source, `CALIBRATION_DATASET_PATH`, and
`HELDOUT_PREV_YEAR_DATASET_PATH` for the other two roles. These constants identify
files; they do not themselves filter rows or fit phi.

## Previous-year data findings

- Shape: 186,153 rows × 28 columns, with unique policy IDs and unique
  `(id, start_date)` keys. No IDs or exact policy/start-date records overlap
  either existing 2023 file. This establishes observed file disjointness, not
  verified exclusion from every model's original training history.
- Every `start_date` is in 2022. `end_date` is in 2023 for 186,150 rows and
  2022 for 3 rows. `check_date` includes 158,863 values of `2199-12-31`;
  treat this as a sentinel-like value, not evidence of cohort year.
- There are no `pred`, `proba`, or `oof` fields, and no split labels. The first
  column is an exported unnamed index, rather than the original file's
  `dummy_id`. Its source row semantics are not otherwise established.
- `Y_G_Loss` uses decimal commas. The audit parses that column explicitly after
  semicolon-separated CSV loading, without modifying the input. All 186,153
  values parse; their mean is 143.099 and median is 123.003. Their observed-loss
  provenance was unresolved in the original audit and was subsequently confirmed
  by the user, as recorded above.
- Missing values occur in driving-license years (880), age (846), vehicle age
  (677), district (6), upcoming premium (5), and `U` (5). There are 184,582 rows
  with complete model covariates and `U`. Whitespace category values are counted
  separately from missing values; the saved preprocessing is used unchanged.
- Mean premium is 289.085 and mean logged action is 0.068258. Actions range from
  −0.815584 to 5.053781; no tails were filtered or clipped. The relation
  `U = X_upcoming_premium / X_policy_premium - 1` holds to floating-point precision.
- Observed acceptance (`1 - is_churn`) is **98.4459%**, versus **88.66%** in
  the 5,000 calibration held-out rows. This substantial cohort difference needs
  consideration when fitting phi; these files alone do not explain its cause.

## Supplied smoothing artifact

The artifact is now
`src/data/models/calibration-xgb/acceptance-smoothed-monotone-spline.pkl`.
Its metadata path is `CALIBRATION_SMOOTHED_ACCEPTANCE_PATH`; it is not registered
as a runtime model replacement. The original acceptance and financial-loss
calibration model filenames are unchanged.

The pickle contains `black_box_objective.SmoothedXGBoostWrapper`, its embedded
200-round classifier, saved preprocessing, and 200 per-policy curves. Source
classes are available in the sibling `model_processing` checkout and are hashed
in the report. The wrapper records `monotone_smoothing_spline` with a fitted
action range of `[0, 0.16]`. Curves use stored PCHIP coefficients, constant churn
below the lower bound, and clipped linear churn extrapolation above the upper bound.

Only 200 policies have stored curves: 154 calibration training rows, 2 held-out
rows and 44 unlabeled rows. None occur in the previous-year file. Policies
without a cached curve, or calls without IDs, use the embedded raw classifier.
An audit of 50 complete previous-year rows confirms exact equality between
wrapper output and its raw fallback. Smoothness therefore does not extend to
all customers. Cache selection and fitting provenance are not supplied.

**Probability-column order matters:** wrapper output is `[acceptance, churn]`;
the underlying XGBoost classifier's output is `[churn, acceptance]`.
The embedded tree dump differs from the separately supplied calibration
acceptance model. A comparison of the wrapper against that model would combine
base-model differences with smoothing effects. The audit compares smoothing
against its own embedded raw model and reports the separate raw-model comparison.

**Cached wrapper inference currently fails** in `simulation_env` with
`AttributeError: 'PchipInterpolator' object has no attribute '_asarray'`.
Loading the pickle successfully does not establish working inference. The
audit does not repair or rewrite the artifact: it independently evaluates the
saved polynomial coefficients using current SciPy `PPoly`. Across 161 fixed
action queries on `[0, 0.16]`, all 200 curves remain finite, have acceptance in
approximately `[0.577119, 0.989785]`, and have no increasing steps above `1e-10`.
This is a grid diagnostic, not a proof of global smoothness or a validated
runtime adapter. The curve PDF is explicitly labeled as coefficient evaluation.

The report's predictive metrics use the **raw embedded classifier** and the
**supplied calibration classifier**, at logged actions on complete previous-year
and eligible calibration rows. They are descriptive diagnostics against the
exported churn labels, not verified training replay or counterfactual evaluation.
The earlier [calibration audit](calibration_xgb_verification.md) also documents
unresolved OOF provenance discrepancies for the supplied calibration pair.

| Cohort (complete X and U) | Model | Mean predicted acceptance | Observed acceptance | ROC AUC | Brier |
|---|---|---:|---:|---:|---:|
| Previous year, 184,582 rows | Wrapper's raw classifier | 89.4517% | 98.4500% | 0.590917 | 0.026460 |
| Previous year, 184,582 rows | Supplied calibration classifier | 89.4310% | 98.4500% | 0.594023 | 0.026626 |
| Eligible calibration, 4,999 rows | Wrapper's raw classifier | 88.2988% | 88.6577% | 0.704906 | 0.094098 |
| Eligible calibration, 4,999 rows | Supplied calibration classifier | 88.3799% | 88.6577% | 0.672330 | 0.096397 |

Both raw models underpredict mean acceptance in the previous-year cohort by
about 9 percentage points. Different class prevalence means Brier scores should
not be compared across cohorts as if they measured the same difficulty. These
numbers do not establish that the wrapper's base model was trained independently
of calibration; its original training membership remains unverified.

## Deliverables and reproduction

The single current output folder is
[`results/calibration-inputs-eda/`](../../results/calibration-inputs-eda/).
It contains `summary.json`, cohort/date/schema/missingness tables, numeric and
categorical distributions, overlap counts, predictive metrics and predictions,
per-curve checks and coordinates, two vector PDFs, and artifact checksums.
`summary.json` records source/input SHA-256 hashes and package versions.

From the simulation checkout:

```bash
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib \
  XDG_CACHE_HOME=/tmp/generali-cache PYTHONDONTWRITEBYTECODE=1 \
  python scratch/audit_calibration_inputs.py
```

The driver refuses to overwrite nonempty output folders. Use `--output-dir` for
a verification replay and `--model-source` if the sibling source checkout was
restored elsewhere. There is no random sampling: tables use all relevant rows,
curve diagnostics use a fixed grid, and illustrative panels use the first four
covered records in source order. Generated distributions retain the full ranges.

Validation: all 37 focused loader, metadata, artifact, pruning and math-document
checks pass. A separate replay reproduced every CSV byte-for-byte and the summary
exactly after removing XGBoost warning timestamps. Both PDFs were opened, checked
for zero embedded raster images and visually inspected for clipping and overlap.
Input/source hashes and local report links were verified. `verification.json`
records these checks and checksums of the removed duplicate replay outputs.
The default `main.py` was not run because it launches a full-data GPU optimization,
which is outside this audit's scope.

## Migration and historical replay

The [relocation record](../scratch/retired_experiments/calibration_inputs_relocation_20261205.json)
contains absolute source/destination paths, byte counts and matching before/after
SHA-256 hashes for all four renamed files, plus the removed calibration symlink.
Historical reports, source snapshots and completed contracts were not rewritten.

To replay a historical contract, restore its pinned source checkout at the
recorded absolute path, copy the matching new-path input bytes to the old path
specified by the relocation record, and verify their SHA-256 hashes. If required
by that historical checkout, recreate its calibration symlink to the restored
old split filename. Restore paths within the historical replay environment;
do not replace the current regular calibration file or edit completed contracts.
The current held-out driver configuration uses the new actual filename; it is
not a replacement for the frozen configuration/source snapshot of a completed run.

## Previous-year 80/20 split for phi development

The requested split is in shared
`results/calibration-inputs-eda/previous-year-split/`:

| File | Rows | Complete existing model covariates and action | Missing at least one such value |
|---|---:|---:|---:|
| `train.csv` | 148,922 | 147,675 | 1,247 |
| `test.csv` | 37,231 | 36,907 | 324 |

All 186,153 rows are assigned once, before eligibility filtering. No records or
action tails were removed. Both exports retain every original column and string
cell, including blank fields and decimal-comma loss values, in source order.
The original CSV bytes are unchanged. `assignments.csv` maps zero-based source
row positions and policy IDs to membership. `manifest.json` records input,
reference-file, driver and output SHA-256 hashes, package versions and checks.
The script rejects missing/repeated policy IDs, cross-year policy-ID overlap,
and an existing output folder. Disjoint policy IDs do not prove independence
at a wider customer/household level or exclusion from all model training history.

Reproduction from this checkout:

```bash
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
python scratch/split_previous_year.py --split-seed 20261205
```

Use `--output-dir` for a verification replay. The dedicated
`phi_previous_year_train_test` stream uses NumPy PCG64: take the first
`ceil(0.2 * n)` positions of a permutation as test rows, then export each part
in source order. This is an unstratified random policy split, not a temporal
split. It does not reuse initialization, bootstrap or optimizer randomness.
Fit imputation/scaling/category preprocessing on representation-training rows
only; if using complete cases, filter within these fixed memberships.

Validation reproduced all three CSVs byte-for-byte in a separate temporary
directory, checked complete/disjoint membership and source/driver/output hashes,
and verified refusal of overwrites, duplicate IDs and cross-cohort overlap.
All 60 focused data/artifact/math/held-out/manuscript tests passed. A 128-row,
two-step real-data CPU smoke passed through `main.py` using the relocated source;
it is a software check, not a new scientific policy result. The split folder's
`verification.json` records the checks and archived smoke provenance.

Use inner validation or cross-validation within the 80% for network size,
regularization, training duration and feature choices. Keep the outer 20%
for final representation assessment. If it is repeatedly used to choose phi,
it becomes a validation set and a separate final test is needed. This is the
usual separation of model selection from assessment described in
[Penn State's model-selection notes](https://online.stat.psu.edu/stat508/Lesson03.html).
The random 2022 test does not measure generalization to the 2023 cohort by itself.

## Can training covariates be the optimization population?

Yes, as a declared finite portfolio of contexts for a fixed, model-based
objective. Using the `split=train` rows' covariates does not itself use the
calibration responses to train phi or refit the base predictor. The existing
training-covariate adapter excludes **all** held-out policy IDs and loads no
observed targets or OOF outcomes. Its complete eligible portfolio has 530,092
rows; the December MLP comparison used a fixed sample of 20,000 of them.
This is an available option, not a newly selected cohort for future experiments.

This does not provide independent evidence of realized policy performance:
the base predictor was trained on part of that training pool, and a policy can
exploit its errors. To assess generalization of a learned policy, keep separate
evaluation contexts. To assess actual counterfactual profit at changed prices,
model scores and logged outcomes alone are insufficient; that needs additional
identification assumptions and suitable evaluation data, or an experiment.
Current real-data results should remain explicitly model-based. Known-truth
synthetic/semi-synthetic studies can report actual coverage and regret.

The 705,311-row calibration file is an action-filtered subset of the original
740,667-row export with eight extra columns, not an independent dataset.
The prior audit established exact agreement in shared original cells and
filtering at the original action's 1st/99th percentiles (missing actions omitted).
The current identity check confirms all 705,311 `(id, start_date)` keys are in
the original export. The original export itself has no split column. Its
existing `train`/`held_out` roles must be recovered by key before considering
it for a new optimization cohort. Unlabeled rows are not an established test set.
Only `held_out` supplies calibration, with the existing feature and training-ID
exclusions: 5,000 labeled rows become 4,999 eligible rows.

## Proposed phi workflow and interpretation

1. Choose and freeze the base acceptance/loss predictors and the residual
   definition. The historical Generali target is **profit residual**:
   observed profit minus the frozen predicted profit at the logged action.
   It is not the CSV's `oof_residual`, which is a loss-model residual.
   Confirm whether previous-year `Y_G_Loss` is observed or predicted before
   calling a target constructed from it an observed profit residual. Parse its
   decimal commas explicitly. The new smoothing pickle is not a working,
   population-wide replacement for the supplied calibration XGB model.
2. Train candidate networks on the previous-year training partition with inner
   validation. A temporary scalar head learns to predict the residual; the last
   hidden vector is the learned feature map phi(context, action). This learns
   useful combinations of inputs, rather than directly ranking original features.
   Exclude outcomes, IDs, split flags, OOF fields and lookahead premium from
   context inputs; action is supplied explicitly and varies at query time.
3. Freeze each candidate's preprocessing and hidden layers before using
   calibration outcomes. Discard the temporary head and fit the separate linear
   residual head on the 4,999 eligible 2023 calibration rows. Compare matched
   OLS/full-design leverage WLS with paired bootstrap multipliers. The existing
   Generali method is coefficient-ellipsoid wild calibration, with asymmetric
   transfer, not exact action-supremum calibration.
4. Evaluate each frozen phi at candidate prices for the same optimization
   contexts. Optimize the transferred lower objective with the repository
   optimizer, keeping the base model, cohort, policy class, bounds, acceptance
   floor, budgets and perturbation draws matched. Phi is queried at every action;
   it is not a single fixed feature vector computed only at the logged price.
5. Compare held-out residual errors, band widths at identical contexts/actions,
   leverage, retained information, numerical rank/conditioning, feasibility,
   solver optimality and policy shifts. Also compare each policy at its own
   actions. A low residual RMSE need not imply narrow bands or better decisions.

The 2022/2023 acceptance difference (98.45% versus 88.66% for raw held-out rows)
is a reason to check transfer: fitting the final head on 2023 data can adapt
coefficients, but cannot repair every missing feature in a frozen phi.
Bootstrap variation conditional on phi does not automatically cover its
approximation bias; bias is a recognized difficulty for confidence bands
([Hall and Horowitz, 2013](https://arxiv.org/abs/1309.4864)).
Likewise, the fraction of noisy realized residuals inside a mean-function band
is not the band's true mean-function coverage. Comparing predetermined phi
variants is useful, but choosing a winner using calibration outcomes/widths
requires fresh inference data or selection-aware analysis before attaching
the original nominal coverage claim to the selected model.

## What already exists, and what remains

| Stage | Existing evidence | Remaining for the new study |
|---|---|---|
| Representation training | The October study compared affine, full quadratic/cubic and two-layer tanh MLP maps on an older customer-disjoint 40/40/20 split. The trimmed MLP used 12 inputs, two 16-unit layers and 17 final features including intercept. | Train candidates on the new 2022 split, with internal model selection and a fixed residual target. No previous-year network has been trained. |
| Frozen feature replay | The November 2 diagnostics use the trimmed spline/XGB `band.npz`, including its historical GLM input transform and saved normalizations. | Add new artifacts/configuration support: the current manuscript adapter deliberately checks the old feature-map hash. Merely changing its path will not support new phi variants. |
| Calibration | December 2 refit OLS and full-design WLS (kappa 1.5) heads for that one old phi on 4,999 held-out rows, with 1,999 paired bootstrap draws. | Repeat for each frozen candidate. The previous study explicitly waived the old representation/calibration overlap audit; it is not evidence of independent representation learning for the new cohort. |
| Optimization | Both December policies were optimized on the same 20,000 training covariates with shared held-out IDs excluded. | Select the new cohort and run matched multi-phi comparisons through the same repository optimizer. |
| Evaluation | Saved residual validation, band/policy figures and model-based profit comparisons exist. The old spline/XGB MLP's retained holdout RMSE is 95.0067 and R2 is 0.016912. | Independent 2023 residual evaluation and true counterfactual performance remain unavailable from these artifacts; real-data simultaneous coverage is unknown. |

The older neural fits reached their 1,000-step cap; they were not demonstrated
training optima. Both December policy solves were feasible but terminated on
`xtol` (204 OLS / 197 WLS iterations), without satisfying gradient tolerance.
These limitations should carry into comparisons against the historical baseline.
The older trimmed study also used a post-selection ten-record exclusion, so its
reported holdout performance is a sensitivity analysis, not a fresh untouched test.

Source entry points and saved evidence:

- [Original residual-basis study](generali_residual_basis_study.md) and
  [`_Basis`/training adapter](../scratch/generali_residual_basis_study.py).
- [Current manuscript adapter](../scratch/generali_manuscript_mlp.py) and
  [configuration](../scratch/generali_manuscript_mlp.json).
- Shared `results/glm-spline-profit-dispersion/residual-basis-study-trimmed/`
  and `results/manuscript-generali-results/wild-bootstrap-mlp/` contain the
  frozen artifacts, contracts, metrics and verification records.
- MATH sections 7.20 and 7.24a specify the existing frozen-feature calibration.
  The separate synthetic SiLU implementation in `mlp_head.py` keeps its training
  head fixed and must not be mistaken for the Generali head-refitting workflow.
