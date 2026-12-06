# Generali residual-basis comparison

## Previous-year-only GPU MLP comparison

The new revision `previous-year-mlp` is separate from the historical experiments
below. Its only data source is `dataset-heldout-prev-year.csv`. The user explicitly
confirmed `Y_G_Loss` is observed loss. The fixed supplied calibration-XGB model
pair constructs predicted profit at logged actions; no 2023 dataset or old
learned representation is loaded. The target is observed profit minus that
prediction, consistent with MATH section 7.20a. The supplied smoothing wrapper
is not used.

Keep the existing 148,922/37,231 outer train/test assignment (seed 20261205).
Apply complete-case eligibility inside those memberships, giving 147,675 training
and 36,907 test rows. Do not trim action tails. Ten percent of eligible training
rows form an internal validation pool; all numerical preprocessing and category
dictionaries are fitted on the remaining neural-fit pool. The nine categorical
fields include district, as in the supplied XGB schema; the other ten covariates
are numeric, with action supplied explicitly. Preserve whitespace category codes
and encode unseen categories with a separate indicator. No outcomes/IDs/lookahead
premium are inputs to phi.

Compare tanh stacks 16→16, 64→64→16, 128→128→16 and 256→256→128→16, each at
three initializations. All have sixteen learned features plus an intercept.
Train standardized-residual MSE with weight-only L2 penalty 1e-4 using JAX float64
GPU gradients through the repository L-BFGS-B solver. The common cap is 1,500
iterations, gtol 1e-6 and ftol 1e-10. Check validation MSE every 25 accepted
iterations; stop after eight checks without at least 1e-5 improvement in scaled
MSE. Save the best validation iterate and report the actual solver status.
A cap, early stopping, or xtol/ftol termination does not establish a neural optimum.

The named `previous-year-mlp:internal-validation` seed is shared across candidates.
Each architecture/replicate has its own named initialization stream under root
20261205. There is no minibatch, dropout or bootstrap randomness in this round.
Initialization seeds affect network training only, never the data partition.

After freezing phi, fit matched OLS and full-design leverage WLS (kappa 1.5)
readouts on the entire eligible outer training pool. Also score the original
neural head. These are training-only predictive readouts, not calibration bands;
reusing training responses here is explicit. All error comparisons use the same
outer test rows. Report RMSE, MAE, bias and R2, train/test differences, each seed,
feature conditioning/leverage and solver outcomes. Rank architectures by mean
test OLS RMSE across seeds. This is the requested descriptive test selection;
the winner does not have a fresh post-selection test score. Calibration and
downstream optimization are deferred and their outcomes cannot be inferred here.

### Completed comparison

All twelve L40S fits completed under numerical commit
`761f39d8784785e92c6e6e5e14d186c2a3bc0731`, Slurm array `31841803`.
The table uses a training-only OLS readout on each frozen phi. Errors are in
profit units; the spread is initialization standard deviation across three runs,
not a confidence interval or variation across data splits.

| Hidden layers | Parameters | Test RMSE, mean ± SD | Test MAE | Test R2 |
|---|---:|---:|---:|---:|
| 16→16 | 27,953 | 60.857 ± 0.072 | 33.043 | 0.1882 |
| 64→64→16 | 115,873 | 60.638 ± 0.242 | 32.854 | 0.1941 |
| 128→128→16 | 239,905 | 60.574 ± 0.003 | 32.902 | 0.1958 |
| 256→256→128→16 | 543,393 | 60.679 ± 0.024 | 32.946 | 0.1930 |

The 128→128→16 representation has the lowest mean test RMSE and the smallest
initialization spread. Its RMSE improvement is modest: 0.283 (0.47%) relative
to 16→16, and 0.064 (0.10%) relative to 64→64→16. The 64→64→16 model has the
lowest mean MAE. Increasing capacity to the largest network does not improve
the aggregate metrics. These comparisons use one fixed split and three seeds;
they do not establish a statistically distinct population winner.

The zero-correction baseline has test RMSE 68.956, and predicting the previous-year
training mean gives 67.546. Thus the best representation reduces RMSE by about
10.3% relative to the training-mean baseline. Its train/test OLS RMSE is
58.376/60.574. The matched WLS readout gives test RMSE 60.571, essentially the
same predictive performance in this comparison. The neural head gives 60.610.

All twelve fits ended by the specified validation patience rule, selecting
iteration 75 or 100 and stopping at 275 or 300. The saved `success=false`
records validation early stopping rather than numerical convergence. Histories
show validation error rising after its minimum while training loss continues
to fall. No run hit the 1,500-step or wall-time cap.

All maps have finite, full-rank 17-column downstream designs. Full-design WLS
passes its leverage bound, but the worst-direction information-retention
diagnostic for the winning architecture ranges from 0.031 to 0.095. This is
not a fraction of retained rows. Predictive RMSE alone therefore does not
establish good calibration-band geometry or optimization performance. Retain
all twelve maps for those independent comparisons; do not infer counterfactual
accuracy from logged-action test performance.

### Reproduction and artifacts

The existing diagnostic entry point now supports
`--previous-year-mlp scratch/generali_previous_year_mlp.json` with stages
`prepare|pilot|train|report`. Implementation is the companion
`scratch/generali_previous_year_mlp.py`; no historical configuration changes.
Results belong in shared `results/glm-spline-profit-dispersion/previous-year-mlp/`.
Prepare and train on compute nodes for consistent source-path provenance.

```bash
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
python scratch/plot_generali_profit_residuals.py \
  --previous-year-mlp scratch/generali_previous_year_mlp.json \
  --previous-year-mlp-stage prepare --launch slurm \
  --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/previous-year-mlp
```

After preparation finishes, run `pilot` for 25 iterations of the largest network.
Then use `train --array --array-max-parallel 3`, which submits one architecture/
replicate per L40S GPU job and a dependent collector. `report --launch local`
only replays saved arrays and requires a fresh report destination. Completed
outputs are immutable; interruptions retain checkpoints and need an explicitly
recorded restart. A GPU job allocation is checked before fitting. Source/input
hashes, preprocessing, split positions, scalar heads, full network parameters,
test predictions and exact solver metadata are retained for downstream reuse.

For deployment, use the shared `preprocessing.json` and a task's
`representation.npz` together. `transform(raw_frame, preprocessing)` applies
the saved raw-covariate/action transform; `frozen_features(theta, X, widths)`
returns the intercept and sixteen tanh features. The OLS/WLS representation is
`(features - feature_mean) / feature_scale`; multiply by `beta_ols` or `beta_wls`
only when replaying the previous-year predictive readout. The temporary neural
head uses the unnormalized features and `beta_network`. Later independent
calibration must fit its own coefficients on the frozen representation.
The saved map is a learned representation, not a ranking of original covariate
importance. All predictive checks here are at logged actions; performance under
optimized actions needs the separate downstream experiment.

The current report lives in the result folder's `report/`: `RESULTS.txt`,
`metrics_by_architecture.csv`, `metrics_per_seed.csv`,
`paired_test_mse_differences.csv`, `baseline_metrics.csv`, `summary.json`, and
the vector PDFs `test_residual_errors_by_architecture.pdf` and
`internal_validation_learning_curves.pdf`. `tasks/<architecture-and-seed>/`
holds every representation, prediction array and solver history. Preparation
was job `31839953`, the timing pilot `31841141`, and the dependent collector
`31841823`. `execution.json` records the package versions, scheduler settings
and final accounting. The pilot and CPU demo are preserved under shared
`scratch-results/previous-year-mlp-validation/`, with hashes/restoration paths
in `scratch/retired_experiments/previous_year_mlp_validation_20261205.json`.

The additional `training_loss_curves.pdf` at the result root plots the saved
penalized training objective for all twelve runs, including iterations after
the validation-selected checkpoint. It uses standardized targets and the L2
weight penalty, so its vertical scale is neither MAE nor profit-unit MSE.
Reproduce with `python scratch/plot_previous_year_mlp_training_loss.py <result-folder>`
after archiving any existing copy. `training_loss_curves_provenance.json` records
the source, input and PDF hashes; the original report artifacts remain intact.

After activating `simulation_env`, independently audit the saved run with:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scratch/verify_previous_year_mlp.py \
  /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/previous-year-mlp
```

This checks all input/source/artifact hashes, disjoint split membership, selected
validation checkpoints, 512-row saved-map replay for every run, every reported
test metric, the WLS leverage bound and vector-PDF integrity, without training
or optimizing. The original 26 focused tests and CPU demo passed before the
numerical source freeze. Preserve that source checkout and snapshot for replay;
later documentation and verification additions do not change the numerical run.

## Saved feature maps used by the November 2 diagnostics

The exact learned spline/XGBoost residual map is in shared
`results/glm-spline-profit-dispersion/residual-basis-study-trimmed/mlp/spline_xgb/band.npz`.
Its SHA-256 is `07ab7c21b511f377f7bc839d309df2b852b19a3652763414a47b01a79900bae7`,
matching `mlp-action-diagnostics/provenance.json`. This is the trimmed study
used by the November 2 figures, rather than the earlier untrimmed MLP.

The map has 17 outputs: an intercept and 16 frozen features from two 16-unit
tanh layers. The artifact contains `w1`, `b1`, `w2`, `b2`, `input_mean`,
`input_scale`, `feature_mean`, and `feature_scale`, as well as the fitted beta
and band state. The separate `network.npz` retains the training checkpoint,
including the temporary head; use `band.npz` to restore the actual frozen map.
`_Basis.restore(state).evaluate(inputs)` in `scratch/generali_residual_basis_study.py`
restores the feature map without fitting. Inputs have 12 columns: the 11
**already transformed** numeric coordinates from the historical GLM acceptance
preprocessor, followed by action. Their order is saved in
`wild-linear-20261026/fit_state.npz` (`feature_names[1:-1]`, then action);
`X` and `actions` there retain the original coordinates. For new rows, preserve
the upstream artifact transform in `scratch/generali_residual_wild.py::_inputs`
before applying the saved input and output normalization. Raw CSV columns are
not interchangeable with those transformed coordinates.

The sigmoid policy uses a separate context-only map: intercept plus 19
standardized/whitened artifact features. Its `theta` and `preprocessor_*` arrays
are in the same directory's `policy.npz`; preprocessing metadata is in
`wild-policy/provenance.json`, under `references.spline_xgb.policy_preprocessor`.
The MLP map also depends on action and is not this sigmoid-policy feature map.

The old source worktree was archived during December 1 cleanup. Its exact source
is in `scratch-results/worktree-cleanup-20261201/sources/feature-generali-residual-bases-trimmed.tar.gz`;
the cleanup index records restoration paths. The archived source hash matches
the original contract. The current MLP evaluator was checked against that
archived class on 100 saved contexts, at logged prices and four fixed prices,
with exact feature and action-derivative equality. These are historical maps
learned on the earlier cohort, not representations fitted for the current
calibration-only manuscript experiments.

## Action-power continuation (2026-10-28)

The user requested the nested maps `(1,z,a)`, `(1,z,a,a^2)` and
`(1,z,a,a^2,a^4)`, with the eleven context inputs kept linear (13/14/15
coefficients). The fourth-power map omits cubic and interaction terms.
Powers use the original action before column normalization. This differs from
the earlier full quadratic/cubic expansion; see MATH section 7.21.

The approved plan now includes policy optimization after each fit. It retains
the ten-record sensitivity cohort, 286,015/286,001/142,997 split, frozen response
models, 1,999 paired Rademacher draws, delta=.05, original 20k policy rows,
trust-constr solver, softmax-linear policy, [-.1,.2] bounds, .08 initialization,
acceptance floor and original budgets. There is no new seed stream. Mean-function
coverage, model approximation bias and global optimality remain unknown.
The source inherited from the previous worktree is checksummed in the pinned
original worktree's `scratch/generali_action_powers_inheritance.json`; its
original files and run contracts are preserved. Feature work lives in
`feature/generali-action-powers`.

Implementation checklist:

- [x] Extend `_Basis` with only the selected action columns and exact derivatives.
- [x] Extend the existing polynomial cache to represent these raw-action spaces.
- [x] Reuse QR/bootstrap, signed transfer and the repository optimizer unchanged.
- [x] Add a replay-only reporting companion; no new driver or public API.
- [x] Check direct/cache widths, derivatives, nested geometry, feature scaling
  invariance, original powers and paired policy-centering metrics.
- [x] Run all six fits and policy solves, collect full-context width curves,
  validate saved states, inspect PDFs and archive superseded checkpoints.

Use the same entry point and family:

```bash
conda activate simulation_env
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 \
python scratch/plot_generali_profit_residuals.py \
  --fit-wild-bases scratch/generali_residual_wild_action_powers.json \
  --replay /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/residuals-20261026 \
  --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/action-power-basis-study \
  --launch slurm --array --array-max-parallel 2
```

The collector verifies saved source/artifact hashes and computes exact
polynomial queries over every retained context, then averages. The main action
interval is [-.1,.2]; the separate wider diagnostic is [-1,2]. Queries are
continuous polynomial formulas; grids only display them. No optimum is selected
by reporting. Per-task `width_by_action.csv` and `width_report.json` cache exact
reported curves for replay without refitting, optimization or new multipliers.

`width_by_action.csv` records residual half-width, twice that value (residual
full width), transferred profit-envelope full width, geometric factor, critical
value, width ratio to affine and signed slope per percentage-point action
change. These widths are distinct: transfer endpoints before averaging.
`policy_action_comparison.csv` reports paired movements relative to the new
affine policy across all 715,013 retained customers, distances to the beta
calibration actions' mean/median, quantiles and fraction outside their central
90% interval. `policy_metrics.csv` retains profit, acceptance and widths at each
own policy and at identical nominal/historical actions. Empirical calibration
action histograms are normalized by all beta rows, including rows outside the
displayed policy range; they are not silently conditioned on that range.
These are marginal descriptive support measures, not conditional coverage.

All six solves converged and satisfied the acceptance floor on both the 20k
optimization sample and full retained cohort. The affine coefficients, bootstrap
statistics and personalized policies reproduce the previous exclusion revision;
maximum action differences are exactly zero. Task times were 19.1–84.9 seconds.
The inherited six-hour/64GB scheduler reservation was reduced, while jobs were
pending, to 45 minutes/16GB with eight CPUs; solver limits were unchanged.
`execution.json` records this adjustment and the exact reproduction command.

The beta calibration actions have mean 0.08497676 and median 0.08780336.
The following distances are equal-row means over all 715,013 policy actions.
Distance changes are percentage points of action relative to the affine policy;
negative means closer to the calibration mean.

| Predictor | Basis | Mean action (%) | Mean residual half-width at own policy | Change in mean distance (pp) | Customers closer (%) |
|---|---|---:|---:|---:|---:|
| GLM | affine | 10.22088 | 8.75842 | 0 | reference |
| GLM | + a² | 10.22444 | 8.94714 | +0.13946 | 15.089 |
| GLM | + a² + a⁴ | 10.20072 | 9.24662 | -0.07356 | 75.214 |
| spline/XGBoost | affine | 11.02256 | 6.85119 | 0 | reference |
| spline/XGBoost | + a² | 11.02481 | 6.93337 | +0.17708 | 32.799 |
| spline/XGBoost | + a² + a⁴ | 11.02348 | 7.09575 | +0.16117 | 33.071 |

Thus only the GLM fourth-power policy moves closer on average, and the movement
is small. At the identical nominal-policy actions, fourth-power mean half-widths
increase by 5.78% for GLM and 3.40% for spline. At the common action a=.1,
the geometric factor changes only from approximately .005822 to .005838;
most of the local width increase comes from the critical value. On the wider
diagnostic at a=2, fourth-power/affine width ratios are 3.317 and 3.247.
This is stronger extrapolation growth, but does not produce a general shift of
the optimized policies toward the center. Residual corrections also change.
Maximum calibration leverage increases from .1413 to .3559 and .9676; in
particular the fourth-power calibration remains a high-leverage approximation,
not an established real-data coverage certificate.

The completed run's source worktree `feature-generali-action-powers` is pinned
at commit `df19ad5` to preserve all absolute source/hash contracts. The report
source remains at `worktrees/feature-generali-action-powers-replay`, detached at
`56b40f4` after PR #194 merged. Its retired branch and exact source are indexed in
[`worktrees_20261102.json`](../scratch/retired_experiments/worktrees_20261102.json).
Current development uses the canonical checkout. A reporting-only fix uses
round-trip CSV parsing so distinct nearby action-grid coordinates stay distinct.
It reuses the original checked numerical width caches, records the current
reporting source separately, and never refits or reoptimizes. From the retained
report-source worktree, append `--launch local --collect` in place of the Slurm flags above
to regenerate reports. The archived first report and completed bootstrap
checkpoints are indexed in
`scratch/retired_experiments/generali_action_power_outputs_20261028.json`;
the current result folder retains a copy as `artifact_relocations.json`.

The four vector PDFs are `average_band_half_width_by_action.pdf`,
`band_width_growth_by_action.pdf`, `band_geometry_by_action.pdf` and
`optimized_policy_action_distributions.pdf`. `validation.json` records pairing,
affine reproduction, query checks, constraints and solver outcomes, with output
hashes. Failed or limited optimizer status is retained. The reporting companion
does not change coefficients or select actions.

This extends `glm-spline-profit-dispersion`; the original affine/full-data run
remains an historical reference. The user approved varying only the residual
approximation, retaining the saved 20,000 policy rows, a customer-disjoint
40/40/20 split, and common coefficient-ellipsoid wild calibration.

## Implementation and execution plan

- Extend the existing `scratch/plot_generali_profit_residuals.py` entry point;
  use a JSON study configuration and a study-specific companion adapter.
- Put reusable frozen-design coefficient-ellipsoid mathematics in
  `experiments.envelopes.feature_wild`. Reuse repository solvers, responses,
  policy preprocessing, signed transfer, launch and provenance helpers.
- Preserve the saved 20% residual-validation customer IDs. Split the existing
  80% by customer ID into representation-learning and coefficient-fitting halves.
  New named split and MLP-initialization streams are independent of the saved
  wild-multiplier stream. No randomized mini-batching is needed.
- Compare nested total-degree 1/2/3 polynomials in the 11 saved numeric contexts
  and action (13/91/455 terms), and a tanh MLP with two 16-unit hidden layers.
  Train the MLP with a temporary linear regression head on the first 40%, freeze
  its hidden layers, discard that head and refit an intercept plus 16 output
  features on the second 40%. Train one representation per frozen predictor.
- Fit all four beta models on exactly the same second 40%; evaluate residual
  error on the original 20% without refitting on validation responses. Existing
  predictors and historical preprocessing remain frozen; their original training
  membership is unknown, so this is conditional residual validation only.
- Use the same 1,999 saved draw seeds/Rademacher signs, restricted to beta rows,
  for every basis and predictor. Keep nominal delta=.05. All variants, including
  the new affine control, use the common calibration below.
- Optimize personalized lower endpoints on the unchanged saved 20k rows using
  the repository first-order trust-constr solver, existing 19 policy inputs,
  softmax-linear policy, [-.1,.2] action bounds, .08 initialization and recorded
  acceptance floor. Replay the saved nominal-policy endpoints. No grid selects
  an action. Report local solver status; global optimality is not certified.
- Evaluate personalized actions on all 715,023 rows and report f-hat, corrected
  profit, half-width, both transfer penalties/endpoints, acceptance and action
  changes. Score both each variant's own policy and the same nominal policy to
  separate band changes from policy adaptation. Also report holdout residual
  RMSE/MAE/R2, leverage, conditioning and parameter counts.
- Benchmark fit, bootstrap batch, and policy iterations independently. Save
  accepted optimizer iterates and completed bootstrap batches atomically.
  Resume with explicit solver restart metadata; never call an interrupted or
  iteration-limited solution converged. Stop before scheduler walltime and keep
  checkpoints. Fail visibly on rank deficiency/nonfinite values; no implicit
  ridge, dropped terms, altered calibration or reduced final bootstrap count.
- Validate independent least-squares bootstrap parity, coefficient-ball bounds,
  feature/action derivatives, polynomial-cache parity, customer disjointness,
  exact full-row coverage, checkpoints and source/input hashes. Run focused
  tests and the repository demo; regenerate pdoc for the public addition.

## Mathematical and representation contract

Condition on each frozen feature map. With beta-training matrix P=QR,
beta=R^{-1}Q' r and residual e=r-P beta, use bootstrap errors
d_b=R^{-1}Q'(e*xi_b). Calibrate T_b=||R d_b|| and its ceil(.95 B)-th order
statistic c. At a query, g=phi' beta and w=c ||R^{-T}phi||. MATH section 7.20
derives the frozen-feature coefficient ellipsoid, its signed residual transfer,
and exact action derivatives. Cauchy-Schwarz gives a simultaneous bound over every feature
vector conditional on the coefficient-ball event. It is not the original
affine action-supremum calibration and can be more conservative.

The mathematical query domain is the saved customer contexts crossed with all
real actions; actual policy decisions stay in [-.1,.2]. Polynomial and frozen
tanh evaluations are exact off-grid formulas. Shared bootstrap beta errors
couple all queries; conditional covariance is phi(z)' V P' diag(e^2) P V phi(z'),
V=(P'P)^{-1}. Plotted action samples are visualization only. There is no known
conditional-mean truth or empirical coverage estimate. The coefficient-ball
implication does not establish bootstrap validity or remove approximation bias;
inference is conditional on the learned representation. Existing high-leverage,
raw-residual and within-customer dependence limitations remain explicit.

Transfer before averaging: lower=f-hat-max(w-g,0),
upper=f-hat+max(w+g,0). The corrected prediction f-hat+g is reported separately.
No numerical global-reference optimization or certification is introduced.

## Runtime contingencies

The prior 20k solves took about 1 second (GLM) and 35 seconds (spline); spline
exhausted 1,000 iterations. These are historical measurements, not runtime
promises. At the new beta sample size the cubic design alone is about 0.97 GiB,
before QR and workspace. Batch full-population queries and bootstrap signs;
cache exact polynomial action coefficients for repeated policy evaluations.
MLP training occurs once per predictor, not once per bootstrap draw. A bounded
initial solve and recorded continuation budgets distinguish slow convergence
from completion. Slurm tasks must preserve useful diagnostics on interruption.

Execution uses the same experiment family and one current
`residual-basis-study` deliverables folder; named basis variants are scientific
comparisons, not redundant attempts.

```bash
conda activate simulation_env
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 \
python scratch/plot_generali_profit_residuals.py \
  --fit-wild-bases scratch/generali_residual_wild_basis_study.json \
  --replay /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/residuals-20261026 \
  --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/residual-basis-study \
  --launch slurm --array --array-max-parallel 2
```

Use `--launch local --task-index 0` for one task, or `--launch local --collect`
to collect existing summaries. Task order is basis-major and then GLM/spline.
Repeat an interrupted task with exactly the same config and sources to resume.
An accepted-iterate restart resets the solver's internal memory and is recorded.
Wall-time stops save the solver checkpoint and `*.interrupted.json` diagnostics,
then stop the task before producing a completed fit, policy, or task summary.
Rerunning the same task resumes from that checkpoint for both MLP learning and
policy optimization. A legacy solver JSON with `status: wall_time_limit` is
reclassified as interruption diagnostics before resuming; completed historical
study artifacts and their original source contracts are not rewritten.
The repository callback recorder reevaluates the accepted point before step
logging, so first-order checkpoint theta agrees with the callback even after a
rejected trial evaluation. A regression test covers both supported solvers.
Completed bounded solves, including unconverged ones, are replayed; additional
budgets require an explicit revision, not overwriting their original outcomes.

## Completed 2026-10-27 run

All eight tasks completed under the stated configuration. The realized row
counts are 286,021 representation / 286,001 beta / 143,001 validation. Each
task retains 1,999 paired multiplier draws and all 715,023 evaluation rows.
All policy solves met their convergence criterion. Both neural representation
fits reached the 1,000-iteration cap; they are budget-limited representations,
not claimed fully converged neural fits. End-to-end task times ranged from
19.5 to 214.8 seconds, excluding queue time.

Current results are in `glm-spline-profit-dispersion/residual-basis-study/`
under the shared results root: `policy_metrics.csv` separates personalized
full-row and optimization-cohort scores, `residual_fit_metrics.csv` reports
the three residual splits, and `solver_and_geometry.csv` records convergence,
conditioning and leverage. `validation.json` records the source/output hashes,
split/draw/action checks and resolved new seed streams. Sixty-five focused
checks and the small repository demo passed; API documentation was regenerated.

The affine controls have the highest full-population lower-endpoint means in
this run. Quadratic/cubic extrapolation is unstable on extreme held-out
customers. The frozen MLP improves holdout RMSE (GLM 113.15 to 105.64;
spline 95.76 to 95.20), but its wider bands reduce the optimized mean lower
scores. Do not interpret residual-corrected extrapolations as observed profits.

Completed intermediate bootstrap checkpoints were archived, without changing
their bytes or the completed band/policy/network artifacts. Their relocation
index is `scratch/retired_experiments/generali_residual_basis_checkpoints_20261027.json`;
the results folder contains a copy as `checkpoint_relocations.json`.

## Follow-up audit: why the wider bases behave differently

Replay of the saved cubic policies identifies source rows 356127, 276076 and
521036 as the three largest absolute GLM residual corrections. Each has
`X_vehicle_age = -7975` in the unchanged source dataset: an implausible age,
not simply a typical high-risk customer. None belongs to the beta-fitting or
20k policy cohort. Their cubic GLM corrections are approximately 1.324 billion
each and their half-widths approximately 3.76 billion. The median full-cohort
correction is only 1.1393. The ten largest absolute corrections contribute
99.957% of the signed correction sum and 99.136% of the half-width sum.
Thus the huge averages are dominated by polynomial extrapolation on anomalous
inputs. This audit does not change the data, actions, or completed results.
Resolve the age encoding before interpreting this as an inherent disadvantage
of polynomial features; removing anomalous rows post hoc is not the same study.

The MLP result is a separate issue. At the identical nominal policy actions,
GLM's mean half-width increases from 8.9353 (affine) to 15.8690 (MLP): the
bootstrap critical value rises from 1435.69 to 2163.90, while mean query
geometry increases from 0.00622370 to 0.00733350. Its beta-training mean squared
residual decreases from 11842.49 to 10077.18, but the expected squared bootstrap
coefficient-ball statistic, sum_i leverage_i * residual_i^2, rises from
812859.39 to 1830682.58. Bootstrap empirical means agree (818935.77 and
1843514.66). Ordinary prediction error and joint coefficient uncertainty are
different quantities. The learned features change which errors influence each
coefficient, and the conservative joint calibration propagates this uncertainty
to all query directions.

The reported validation RMSE is error against noisy observed residuals at logged
actions, not error against a known true beta or conditional-mean function. It
does not measure uniform accuracy at candidate policy actions. These bands do
not automatically include residual-model approximation bias, so a narrower
affine band and a higher affine lower score do not establish higher true profit.


## Ten-record exclusion sensitivity analysis (2026-10-27)

The user requested removal of all ten records flagged by the original cubic
GLM audit, then refitting and reoptimizing the richer residual bases. The new
`residual-basis-study-trimmed` revision includes a matched affine control.
Its configuration is `scratch/generali_residual_wild_basis_study_trimmed.json`,
through the same `--fit-wild-bases` entry point. Results use the same family at
`glm-spline-profit-dispersion/residual-basis-study-trimmed/`.

`scratch/generali_residual_basis_flagged_rows.json` fixes the ten source row
IDs, their original positions, split memberships, saved corrections, and the
SHA-256 records for the original cubic GLM band and repository-optimized policy.
The selection is the ten largest absolute fitted corrections at that saved
policy's personalized actions; the same ten exclusions apply to both response
models and every residual basis. This is a post-selection sensitivity analysis,
not an independently validated outlier rule or untouched holdout evaluation.
Only three of these rows have the established invalid vehicle age -7975;
we do not assume the other seven are erroneous observations.

Remove these rows from every residual-learning, validation and scoring stage,
without changing the raw dataset or frozen GLM/spline predictors. Six rows are
in the representation pool and four in validation. None is in the beta pool
or original policy optimization cohort: retained counts are 286,015 / 286,001 /
142,997, with 715,013 full evaluation rows and exactly 20,000 policy rows.
Replay original split memberships before filtering; never reshuffle the shorter
cohort. Generate each multiplier on the original 715,023 coordinates and then
select the retained beta coordinates. This preserves the original draw hashes.
Initialization, budgets, solvers, acceptance constraint, action domain, exact
query rules and coefficient-ellipsoid calibration remain as specified above.
No new stochastic process or seed stream is introduced.

Refit all residual models and bootstrap calibrations and rerun each policy
through the repository solver. Retrain both MLP representations on their
retained first pools, then freeze them for beta fitting and all bootstrap draws.
The architecture is 12 standardized inputs (11 numeric customer covariates
plus action), 16 tanh units, 16 tanh units, then a temporary linear scalar head:
497 trainable parameters. Discard that temporary head; the final linear beta
fit uses the 16 frozen last-layer outputs plus an intercept (17 coefficients).
Each predictor gets its own network trained on that predictor's profit residuals.

The original worktree and completed artifacts are preserved because historical
contracts include absolute source paths and hashes. The filtering extension
lives in `worktrees/feature-generali-residual-bases-trimmed`. Run the command above
with the `_trimmed.json` configuration and `residual-basis-study-trimmed` output.


### Completed exclusion revision

All eight refits and policy solves completed. The Slurm controller temporarily
failed status requests, but the remaining outputs and the 8/8 collector arrived;
subsequent queue inspection found neither study job live. Array 27050829 and
collector 27050830 used the configuration above. Task compute times were
21.2–174.4 seconds, excluding queue delays. All policy solves reported success;
both neural representation fits stopped at their 1,000-iteration limit.

Every profit and band mean below is an equal-row average at that basis's own
saved repository-optimized policy actions over all 715,013 retained rows.
Validation RMSE uses the 142,997 retained original holdout rows at logged actions.

| Predictor | Basis | Validation RMSE | Mean residual correction | Mean half-width | Mean fhat profit | Mean lower profit |
|---|---|---:|---:|---:|---:|---:|
| glm | affine | 112.5265 | 1.5685 | 8.7584 | 145.4384 | 135.8551 |
| glm | quadratic | 103.6264 | 5.7735 | 57.8281 | 142.7920 | 90.0637 |
| glm | cubic | 104.3756 | 2.3715 | 144.3668 | 141.3915 | -0.6114 |
| glm | mlp | 102.7253 | 2.6253 | 14.3646 | 142.0005 | 123.3720 |
| spline_xgb | affine | 95.7368 | -9.0831 | 6.8512 | 159.3163 | 143.3821 |
| spline_xgb | quadratic | 95.7713 | -8.8464 | 48.8410 | 157.6013 | 99.9140 |
| spline_xgb | cubic | 100.1591 | -8.9979 | 132.3326 | 152.9314 | 11.6008 |
| spline_xgb | mlp | 95.0067 | -9.5772 | 14.6946 | 154.7039 | 130.4316 |

The original cubic mean corrections fall from 5542.66 to 2.37 (GLM) and 248.18
to -9.00 (spline). The corresponding lower means improve from -11019.03 to -0.61
and from -14894.89 to 11.60. Polynomial bootstrap critical values are unchanged
to relative numerical tolerance 1.2e-13: exclusions do not touch beta fitting,
and full total-degree polynomial spaces are invariant to the changed input
centering/scaling. Replaying original policies on the retained cohort agrees
with their refitted results to reporting precision. The large mean changes
therefore primarily remove extreme evaluation queries rather than change the
polynomial fitted functions. No additional observations were trimmed.

The refitted MLP has the lowest retained holdout RMSE for each predictor, while
its wider bands still yield lower bound scores than affine. Relative to each
original MLP policy evaluated on exactly the retained cohort, refitting changes
the lower mean from 124.37 to 123.37 (GLM) and 133.95 to 130.43 (spline).
Predictive RMSE and joint coefficient uncertainty are distinct; this result does
not establish realized profit rankings or eliminate approximation bias.
The ten-record rule was selected from the original cubic outputs and remains
an explicitly labeled sensitivity analysis, not a new independent holdout study.

The results directory contains `before_after_policy_metrics.csv` (original full
cohort, original policies on retained rows, and refitted policies on retained
rows), the directly evaluated excluded-row scores and replay provenance,
`residual_fit_metrics.csv`, `solver_and_geometry.csv`, and `validation.json`.
Forty-six focused tests and a small repository demo passed. The artifact audit
verified all source/output hashes, retained customer-disjoint splits, identical
20k policy rows and beta rows, original draw seeds and full-coordinate multiplier
hashes, signed envelope accounting and policy constraints.

To repeat the saved-artifact checks from this worktree without fitting:

```bash
conda activate simulation_env
PYTHONPATH=src:. python /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/residual-basis-study-trimmed/validate_saved_results.py
```

Completed intermediate bootstrap checkpoints were moved unchanged to
`scratch-results/glm-spline-profit-dispersion/residual-basis-study-trimmed-checkpoints/`.
Their checksum/relocation index is
`scratch/retired_experiments/generali_residual_basis_trimmed_checkpoints_20261027.json`,
with a copy in the result directory. All final fit, network and policy artifacts
remain current, and the original untrimmed study and source worktree are intact.

## Held-out MLP residual scatter

Replay the latest trimmed spline/XGBoost residual MLP into a single vector PDF:

```bash
conda activate simulation_env
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scratch/plot_generali_profit_residuals.py \
  --slide-report scratch/generali_slideshow.json --mlp-heldout-residuals \
  --output-dir ../results/glm-spline-profit-dispersion/mlp-heldout-residuals \
  --launch local
```

The x-coordinate is the saved scalar prediction $\widehat\beta^\top\phi(x,a)$
from MATH §7.20, including the intercept and saved feature normalization.
The 16-dimensional learned representation itself cannot be a scalar axis.
The y-coordinate is observed realized profit minus the frozen spline/XGBoost
profit prediction at the same logged action. The identity line is a reference,
not a regression fitted to the test observations.

All 142,997 retained original holdout rows are displayed, with no additional
trimming or subsampling. The report verifies their original row mapping and
customer disjointness from both representation learning and beta fitting,
checks original input/source hashes, replays the preserved feature evaluator,
and reproduces the saved holdout RMSE, MAE, bias and R². It saves exact row IDs,
features, coefficients and coordinates in `heldout_coordinates.npz`, metrics
in `summary.json`, and input/source/output hashes in `provenance.json`.
The source remains the existing `scratch/generali_slide_report.py` adapter;
this view does not fit, resample, or optimize. A nonempty output directory is
rejected so completed evidence cannot be overwritten.

This is a descriptive check of the saved conditional-mean prediction, not a
certificate that residuals are linear in the full feature vector. Even apparent
calibration in a scalar projection cannot rule out remaining feature dependence.
The ten-record exclusion remains a post-selection sensitivity analysis, and the
base predictor's training membership is unknown. The test rows were unused
by the residual MLP and beta fitting; they are not a new untouched test sample.
The saved MLP reached its 1,000-iteration cap. Its full retained holdout R² is
0.016912 and RMSE is 95.0067, compared with raw-residual RMSE 96.1707.

Validation: the saved-data replay and all 30 focused residual/feature tests
passed. A two-iteration, 128-record NumPy demo also passed using temporary
in-memory overrides and outputs under /tmp. The one-page PDF was opened and
visually inspected, with no embedded raster images or clipped labels. The
report folder includes validation.json and hashes for the completed artifacts.

## Customer–action interaction comparison

`scratch/generali_residual_wild_basis_interactions.json` is a band-only revision
of this family. It uses the frozen spline acceptance plus XGBoost loss predictor,
the same ten exclusions, original customer-disjoint 40/40/20 split, original
1,999 paired full-length Rademacher draws (seed root 20261026), and delta 0.05
coefficient ellipsoid. There is no new random process or policy optimization.
The signed residual target remains observed profit minus frozen prediction.

The bases are `[1,x,a,xa]` (24 columns), `[1,x,a,xa,a²]` (25), and
`[1,x,a,xa,a²,a⁴]` (26). Here x contains all 11 saved GLM-whitened customer
coordinates, and xa includes all 11 products. Representation-pool input
normalization and beta-pool column scaling preserve these function spaces.
The action powers are formed from raw a, not centered action. The new terms
allow customer-dependent slopes; the quadratic/quartic coefficients remain
shared. The exact formulas and derivatives are in MATH section 7.20.

`fit_only: true` stops each task after fitting and calibration. `comparison_cache`
and `comparison_mlp_fit` configure collection of the three specified interaction
bases against the existing MLP, with checksums and row/split/multiplier equality
checked before comparison. No MLP evaluation or training is needed: its mean
and three norm curves are copied from the saved CSVs, and the frozen prediction
is reused at the identical coordinates. Exact polynomial evaluation produces
the new curves on those grids; display grids never select optima. Transfer
precedes averaging over all 715,013 retained contexts. Cached batch evaluation
is checked against direct feature evaluation. Holdout residual RMSE is replayed.

```bash
conda activate simulation_env
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scratch/plot_generali_profit_residuals.py \
  --fit-wild-bases scratch/generali_residual_wild_basis_interactions.json \
  --replay /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/residuals-20261026 \
  --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/action-interaction-basis-study \
  --launch local
```

Use the same command with `--collect` for figure replay (no fitting). The three
PDFs show mean lower bands and their components, overlaid customer lower bands
and components, and full customer profit bands. CSV coordinates and
`comparison_provenance.json` make the MLP reuse and source inputs traceable.
The band is conditional on each feature representation and does not include
approximation bias; a wider band is not evidence of better true coverage.

The interaction revision completed 3/3 band fits. At a=0.2, mean lower profit
is 139.482 (xa), 139.199 (+a²), and 138.494 (+a²+a⁴), compared with 122.907 for
the cached MLP. The new powers make modest changes; the MLP has both a more
negative residual correction and larger mean width at this action. The
customer-norm PDFs show that the ordering can differ by customer. See the
revision's `README.md`, `comparison_summary.json`, and `validation.json` for
numbers and limitations. All 31 focused tests passed; the unrelated JAX demo
could not initialize CUDA/threads in this environment. Completed redundant
bootstrap checkpoints are archived with exact-array checks and checksums in
`scratch/retired_experiments/generali_interaction_basis_checkpoints_20261102.json`;
full band states, contracts and paired bootstrap errors remain current.
