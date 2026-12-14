# Generali Pricing Simulation

Pricing simulation and black-box optimization demo with pluggable objectives,
policies, and gradient estimators. More detailed docs can be viewed [here](https://anakhag07.github.io/generali-pricing-simulation/index.html).

The current synthetic round uses the [quartic target-supremum protocol](docs/synthetic_target_supremum.md):
5,000 calibration rows, 1,000 independent fixed optimization covariates, all
35 total-degree-three features, and 200 paired repetitions. Its configuration
is `manifests/synthetic-manuscript-target-supremum.json`; the existing manifest
runner handles execution and saved-array collection. The earlier contextual
synthetic results and their frozen contracts are retained.

## Quickstart

```bash
# Conda
conda create -n simulation_env python=3.11
conda activate simulation_env
pip install -e .
python main.py
```

Runtime dependencies live in `requirements.txt` and mirror `pyproject.toml`
(including CPU JAX). Install `.[jax-cuda12]` only when you need CUDA-specific
JAX wheels.

On ORCD, launch-aware entry points can run locally or submit themselves to
Slurm. `python main.py` defaults to `--launch auto`, submitting when outside a
Slurm allocation and running directly inside one. Use `--launch local` (or the
legacy alias `--no-sbatch`) to run in the current process, and `--launch slurm`
to force submission when outside an allocation. Runs with
`compute_backend="jax"` use `mit_normal_gpu` with one L40S GPU by default;
NumPy-only runs use the CPU `mit_normal` profile. Slurm logs are written under
`results/slurm/%x-%j.out`.

Sweep entry points that opt into the shared launcher can split task-level work
across Slurm arrays:

```bash
python main.py --launch slurm --array
python scripts/run_experiment_manifest.py path/to/manifest.json
python scripts/run_sweep.py fixed_regression_base --launch slurm
python scripts/run_sweep.py real_data_glm_base --requires-jax --launch slurm
python scripts/run_noisy_glm_theta_variance_sweep.py --launch slurm --array --array-max-parallel 6
```

Array tasks write task records under
`results/<project>/sweeps/<sweep-id>/tasks/`; sweep collectors run after the
array and rebuild aggregate CSVs/plots from completed task summaries.

Run artifacts land in a shared external results root at
`~/projects/generali-pricing/results` by default, independent of the active
checkout or worktree. Override this with `GENERALI_RESULTS_ROOT=/path/to/results`.
Normal run directories use readable flat names like `<slug>__<timestamp>`.

To run tests:

```bash
pip install -e ".[dev]"
pytest -q
```

The dev extra includes `Markdown` for the math-document tests; it is not a runtime dependency.
On this workspace, activate the existing `simulation_env` for Python agent tasks
as well as tests and demos. Install missing reusable development/PDF tools there
instead of creating temporary package directories; see `AGENTS.md`.

### Residual-heteroskedastic studies

The current main-text Generali comparison extends direct customer prices to all
twelve frozen previous-year maps, using the matched spline cache, OLS/WLS, and
first-order/Stein estimators. See [the protocol](docs/all_phi_direct_actions.md)
and `scratch/generali_all_phi_direct_actions.json`.

The previous-year MLP downstream comparison reuses the manuscript MLP entry point
to compare twelve frozen maps with OLS/WLS and the two supplied acceptance artifacts
on the same 20,000 covariates. It includes two naive baselines, a GPU parity/timing
gate, and saved-policy cross-evaluation. See the
[protocol and launch stages](docs/previous_year_mlp_optimization.md).

The first December 2 synthetic manuscript round runs the correctly specified
three-context total-degree model with matched OLS/full-design WLS, variance-matched
noise, independent fixed evaluation contexts, continuous polynomial coverage,
and repository first-order optimization. Use
`python scripts/run_experiment_manifest.py manifests/synthetic-manuscript-weighting.json`;
see [the fixed first-round protocol](docs/synthetic_manuscript.md). It extends
the existing polynomial study and preserves previous experiments.
The 200-repetition weighting round is complete in the shared
`results/synthetic-manuscript-weighting/` folder, with `RESULTS.txt`, paired
intervals, eight vector figures and an independent saved-output audit.
Numerical reproduction uses pinned commit `b189dd7` and the recorded compute-node
source paths; see the protocol's execution notes before replaying.

For the fixed synthetic quartic residual versus additive action degrees 1–6,
use `manifests/synthetic-polynomial-residual-degree4.json` through
`scripts/run_experiment_manifest.py`. It uses asymmetric coefficient-ellipsoid
bands, an exact squared-exponential GP noise restriction, whole-line coverage,
and personalized repository Stein policies. The new shared result folder is
`synthetic-polynomial-residual-degree4/`, with four comparison PDFs, a supplementary
truth/surrogate/observation view, and a six-row summary. See
[the experiment contract](docs/synthetic_polynomial_residual.md).
The full polynomial continuation uses matching degree-1, degree-2 and degree-6
manifests and result folders, with the same paired inputs and all six feature
bases. The completed degree-4 run remains the retained comparison.
The interaction and nonlinear manifests extend the same pipeline. The nonlinear
MLP trains on 150 rows, freezes its complete prediction, and uses the other 150
only to bootstrap head perturbations; its coverage is labelled as a finite-grid
approximation. See [the extension contract](docs/synthetic_residual_extensions.md).
Numerical band-query failures are recorded as unavailable outcomes, with fitted
state preserved and coverage denominators reported explicitly. An unavailable
headline policy produces `report-unavailable.json`; see the
[availability contract](docs/synthetic_polynomial_residual.md#numerical-availability-and-replay-validation).
The [MLP capacity comparison](docs/synthetic_mlp_capacity.md) keeps this split
and compares smaller networks with longer training, reporting observed-pair
train/calibration scores separately from full-Gaussian true-residual scores.
The [metric comparison plots](docs/synthetic_polynomial_residual.md#metric-comparison-plots)
show aligned R², mean-radius, regret and coverage bars for the quartic,
interaction and nonlinear studies, using the best held-out MLP.
The [dataset-zero envelope view](docs/synthetic_polynomial_residual.md#dataset-zero-context-averaged-envelopes)
shows the context-averaged truth, surrogate, corrected predictor and transferred
envelope for each saved residual model. Width-plot legends contain model names only.

Merged synthetic source worktrees were archived starting on 2026-11-15; their
removal and merged-branch cleanup completed on 2026-11-18. Before replaying
historical results, restore the original source checkout using the commands and
checksums in the [cleanup recovery index](scratch/retired_experiments/worktrees_20261115.json).

For joint increases in sample size and bootstrap count, use
`manifests/uncertainty-envelopes-residual-paired-nb.json`. It reports only the
paired conditions, with coverage and envelope slices at shared contexts; see
[the paired-sweep guide](docs/wild_bootstrap_envelopes.md#increasing-n-and-b-together).
To replay context-averaged residual bands beside transferred envelopes, see
[the averaging command](docs/wild_bootstrap_envelopes.md#context-averaged-bands).
The [finite-sample replay](docs/wild_bootstrap_envelopes.md#finite-sample-coverage-reference)
compares the saved wild-bootstrap coverage with the thesis's explicit lower bound.
For centered-exponential noise and standardized-t3 design variants of that
baseline, see [the distribution sweeps](docs/wild_bootstrap_envelopes.md#distribution-perturbations).
The same guide includes [saved-input and paired width diagnostics](docs/wild_bootstrap_envelopes.md#input-distributions-and-paired-mean-width-changes).

For the retained residual-leverage sweep with the moved observation's noise
scale held fixed, use
`manifests/residual-leverage-fixed-noise-outlier-*.json`; see
[the fixed-scale study](docs/residual_leverage_fixed_noise.md).

To compare OLS with design-weighted residual fits on those exact saved inputs,
run `manifests/residual-design-weighted.json` through the same launcher. The
[design-weighted study](docs/design_weighted_leverage.md) preserves the 299 trusted
rows, downweights only the moved observation, and reports coverage, central
widths, and width at a repository-optimized quadratic companion reference.
The companion preserves the original linear residual and observation noise.

The [outside-noise and Generali continuation](docs/design_weighted_noise_and_generali.md)
adds a paired outside-noise multiplier sweep and compares affine OLS/WLS bands
on the saved Generali cohort, preserving its calibration and transfer rules.

### Current data-location illustrations

For the standalone quadratic wild-bootstrap data-location illustration, run
`python scratch/run_wild_data_location.py`. It compares normal logging means
0.5 and 10 with variance 0.45, saves query-only Stein optimization traces under
the sibling `results/wild-data-location-20261021-mean10/`, and writes three vector PDFs
to the sibling thesis's `figures/10-21-update-mean10/`. The earlier mean-2.5 run
remains in the corresponding directories without `-mean10`. Both destinations can be
overridden with `--output-dir` and `--figure-dir`; see MATH.md §7.17 and the
saved summaries for the full setup.

The paired steepness/sample-size extension uses the same driver:
`python scratch/run_wild_data_location.py --sweep-config scratch/wild_data_location_sweeps.json --launch slurm --array --array-max-parallel 8`.
It keeps the peak and noise fixed, pairs observations across settings, and reports
optimizer displacement, band-only displacement, full width and distance from the
logging center over 20 repetitions. Results and eight vector PDFs live in
`results/wild-data-location-20261021-mean10/steepness-sample-size-20261027/`.
Use `--launch local --collect` with the same config to regenerate reports from
checksummed saved fits and endpoints, without fitting or optimization; see
MATH.md §7.17 for the width interval, seed pairing and numerical certificates.
Report-only replay retains the original runtime contract, verifies its source
snapshot and band evaluator, and saves separate reporting-source provenance.
Optional `plot-overrides.json` in the saved result folder maps an illustration's
PDF filename to `{"action_window": [lower, upper]}` for both rows of that figure.
These display settings leave the original experiment configuration unchanged.

The flat contextual follow-up is `python scratch/run_contextual_wild_data_location.py`
(MATH.md §7.18). It adds three standard-normal covariates, uses action term
`0.5a - 0.5a²`, calibrates a joint wild coefficient ellipsoid, and returns one
repository Stein action per observed context. Outputs are in the sibling
`results/wild-contextual-flat-20261021/`; the three vector PDFs are in the thesis's
`figures/10-21-update-contextual-flat/`. Objective and action density share the
horizontal axis with separate vertical scales. The current thesis note is
`chapters/10-21-update.tex`. Both output destinations accept the same CLI overrides.

### Generali residual diagnostics

The manuscript naive-policy revision uses the two supplied `calibration-xgb`
models and the byte-preserved `dataset-calibration-split.csv` file. It selects
only labeled held-out rows. From this checkout, use the existing diagnostic
entry point with `--naive-optimization scratch/generali_naive_optimization.json`,
`--naive-stage prepare|optimize|report`, and
`--output-dir ../../results/manuscript-generali-results/naive-optimization`.
The optimize stage supports `--launch slurm`; report replays saved arrays without
model evaluation or optimization. The seven PDF figures include context means,
optimized/historical action distributions, sensitivity groups and representative
customers, and a logged-policy sanity check. See MATH section 6 and the sibling
thesis's `appendices/experimental-details.tex` for definitions. The confirmed
configuration excludes the policy ID shared with training, retaining 4,999
contexts, and preserves the exact historical-model acceptance floor.


The supplied held-out OLS revision uses only 4,999 held-out rows, continuous
bounded-action wild calibration and paired constrained Stein policies. See
[the execution and replay guide](docs/generali_heldout_ols.md) for the explicit
prepare, pilot, optimize and report stages on the existing diagnostic entry point.

The residual-basis study compares affine, quadratic, cubic and frozen learned
MLP features with a shared 40/40/20 split and unchanged 20k policy optimization.
The separate [previous-year GPU MLP revision](docs/generali_residual_basis_study.md#previous-year-only-gpu-mlp-comparison)
uses only the saved previous-year 80/20 partition and compares four larger tanh
architectures at fixed feature dimension, with three seeds and matched training-only
OLS/WLS heads. Use `--previous-year-mlp scratch/generali_previous_year_mlp.json`
and `--previous-year-mlp-stage prepare|pilot|train|report` through the same entry
point. It does not use the 2023 calibration dataset or run policy optimization.
All twelve GPU fits completed; 128→128→16 has the lowest mean test OLS RMSE
(60.574 ± 0.003 across initialization seeds). All maps and comparison PDFs are
in shared `results/glm-spline-profit-dispersion/previous-year-mlp/`.
That folder's `training_loss_curves.pdf` shows all twelve saved training histories;
`scratch/plot_previous_year_mlp_training_loss.py` generates it without refitting.
Use `scratch/verify_previous_year_mlp.py <result-folder>` to audit saved outputs
without training. The study guide explains the small capacity gains and the
separate downstream calibration/optimization work.
See [the study protocol](docs/generali_residual_basis_study.md) for execution and
checkpointing through the existing diagnostic entry point. The historical `_trimmed.json`
configuration repeats the study after the ten-record exclusion sensitivity
analysis while preserving original split and multiplier coordinates.
The `_interactions.json` configuration fits only `[1,x,a,xa]`, then adds
`a²` and `a⁴`, and compares against cached MLP mean/customer-norm curves.
Its separate `action-interaction-basis-study` results contain vector PDFs;
collection does not retrain the MLP or optimize a policy. See the study protocol
for the exact command and feature definitions.
Wall-time interruptions retain checkpoints and stop the task; repeat the same
command to resume MLP training or policy optimization from its saved iterate.

The action-power continuation uses
`scratch/generali_residual_wild_action_powers.json` through the same entry point.
It compares affine, added `a^2`, and added `a^2,a^4` with linear context terms,
then fits each band and optimizes its policy. Its `action-power-basis-study/`
revision includes average-width curves, width growth and paired policy shifts
toward the historical action distribution. See the same study protocol.

For the current Generali residual exploration, run
`python scratch/plot_generali_profit_residuals.py --output-dir <fresh-directory>`.
It compares observed historical profit with GLM and spline/XGBoost predictions
on all common eligible rows, saving vector PDFs and replayable residual arrays.
Add `--explore --replay <saved-report>` for representative-customer prediction
curves, residual Q-Q plots and action-bin diagnostics.
Use `--split-churn --replay <saved-report>` for renewed/churned residual histograms.
The same driver accepts `--fit-wild-linear scratch/generali_residual_wild_linear.json`
with `--replay <saved-report>` for affine residual-fit validation and paired wild bands.
Use `--optimize-wild scratch/generali_wild_policy.json` to replay that fit into
context-averaged plots and personalized lower-band policy optimization.
Use `--explore-wild scratch/generali_wild_slices.json` for saved-band norm slices,
historical-action cohorts and empirical feature-support diagnostics without refitting.
Add `--wild-action-bounds -1 2` to extend all those band plots. Current figures
live in `glm-spline-profit-dispersion/wild-band-exploration/` under the
shared results root; superseded renders and retries are archived.
Add `--wild-elasticity` instead for low/medium/high elasticity customers under
both frozen predictors. This uses the existing GLM acceptance-derivative ranking
at the median logged action, selecting the median row in each tertile. Override
the reference with `--wild-elasticity-reference U`. Current profit and residual
PDFs, rankings and replay provenance are in
`glm-spline-profit-dispersion/wild-band-elasticity/` under the shared results root.
Its profit figure now displays [-0.1, 0.2]; the per-figure setting and exact
saved-coordinate replay are retained in `plot-overrides.json` and
`profit_plot_replay.json` alongside the PDF.
See [the diagnostic setup](docs/experiment_workflow.md#generali-residual-diagnostics).

For the saved-run spline/XGBoost slideshow, use the same driver with
`--slide-report scratch/generali_slideshow.json --output-dir <fresh-directory>`.
The recipe's `basis_policy_fill` selects the lightly shaded policy distributions;
`policy_fill_alpha` sets their opacity. The saved CSV supports figure-only replay
through `scratch.generali_slide_report._render_basis_policy_actions`.
The current report is in `glm-spline-profit-dispersion/slideshow-spline-xgboost/`:
`figures/` contains eleven numbered vector PDFs, `data/` contains RMSE,
observed-outcome capture, policy scores and query coordinates, and
`slide_frames.tex` supplies itemized Beamer frames. This mode evaluates saved
bands and replays repository solver endpoints; it never fits or optimizes.

To compare the saved spline/XGBoost MLP-band policy with historical actions,
add `--mlp-actions` to `--slide-report scratch/generali_slideshow.json` on the same
diagnostic entry point. The two PDFs and exact fixed-action diagnostics live in
the shared `glm-spline-profit-dispersion/mlp-action-diagnostics/` folder; see
[replay and interpretation](docs/experiment_workflow.md#mlp-action-distribution-replay).
Use `--mlp-lower-bands` instead to compare the matched affine, affine + a²,
affine + a² + a⁴ and MLP mean lower-profit curves, saved action distributions,
and each band's score at the same personalized MLP actions.
Use `--mlp-norm-bands` for the four profit bands at retained smallest-, median-,
and largest-norm customers, plus separate residual/width/penalty curves and
logged-action holdout diagnostics. The norm uses the saved GLM-whitened numeric
coordinates and excludes action; it is distinct from learned-feature leverage.

For one held-out residual scatter, add `--mlp-heldout-residuals` to the same
`--slide-report` command and use a fresh output directory. It compares all
retained test residuals with the saved scalar MLP prediction, without fitting;
see [the replay details](docs/generali_residual_basis_study.md#held-out-mlp-residual-scatter).

### Retired experiments

Concluded zeroth-order proof, policy/GP LCB, OLS/pairs-bootstrap, support-kernel,
and noise/bias studies are indexed in
[`scratch/retired_experiments/`](scratch/retired_experiments/README.md). Their
results are preserved under the shared `scratch-results/` root. The archive
includes both relocation maps and recovery constraints. Completed Generali
optimization/analysis results are now archived too; Generali source, datasets,
trained models, caches, presets, and seven manifests remain available. The active
catalog contains 16 manifests: seven Generali and nine retained residual studies.

Requested changes normally belong to the same experiment family: extend its
configuration and retain identifiable run revisions instead of creating another
project for each adjustment. The [experiment workflow guide](docs/experiment_workflow.md)
describes optimization-only, band-only, and band-based optimization through the
existing manifest runner, including saved-state replay and explicit Generali settings.
Natural-language experiment requests should use these existing manifests and
presets; clarify unresolved scientific choices before launching. The detailed
agent workflow is in [AGENTS.md](AGENTS.md#natural-language-experiment-requests).

## What This Does

Most objectives optimize a parameterized policy over state vectors:

$$
x \sim \mathcal{N}(0, I),\quad \theta \in \mathbb{R}^p,\quad u = \pi_\theta(x)
$$

The optimizer solves the theta-space objective:

$$
\min_{\theta} J(\theta),\qquad
J(\theta) = \mathbb{E}_x\big[f(\pi_\theta(x); x)\big]
$$

Direct theta-space objectives may instead define $$J(\theta)$$ without a policy.
`StronglyConvexQuadratic.isotropic(d)` provides the strongly convex benchmark
$$J(\theta)=\frac12\|\theta\|_2^2$$ with unique minimizer $$\theta^*=0$$, and
`StronglyConvexQuadratic.from_seed(...)` generalizes it to a seeded rotated
spectrum with a configurable condition number. `NoisyObjective` can apply
reproducible homoskedastic Gaussian noise keyed by the exact parameter vector to
these policy-free objectives.

Objectives are split by provenance under `src/objective/objectives/`:
`generali/` needs the real dataset and trained artifacts, `synthetic/` is
self-contained with analytically known optima. Both are re-exported, so
`from objective import X` works regardless of which side a class lives on.

Pluggable components:
- **Objectives**: synthetic — the ladder (`StronglyConvexQuadratic`, `SmoothedNonconvex`), `FixedRegressionObjective`, `PlantedLogisticObjective`; generali — `ModelBasedObjective`, `PreparedGLMObjective`, `JaxPreparedGLMObjective`; plus `NoisyObjective` and `BiasedObjective` wrappers
- **Policies**: `ConstantPolicy`, `LinearPolicy`, `SoftmaxPolicy`, `MLPPolicy` (2-layer, default hidden=16)
- **Gradient estimators**: `constant`, `first_order`, `finite_difference`, `gauss_stein`, `stein_difference`, `spsa`

The default bounded policy is `SoftmaxPolicy`, which maps
`u = action_low + (action_high - action_low) * sigma(theta^T phi(x))`.
The default action range is `(-0.5, 0.5)`; pass custom bounds such as
`SoftmaxPolicy(action_low=-0.1, action_high=0.2)` or the real-data override
`softmax_action_bounds=(-0.1, 0.2)` to restrict proposed actions.
`LinearPolicy` and `SoftmaxPolicy` support configurable state feature maps
`varphi(x)`. The policy prepends the intercept internally, so
`phi(x) = [1, varphi(x)]` and custom feature maps should not include the
leading `1`. The default `IdentityFeatureMap` gives the previous behavior
`phi(x) = [1, x]`; `QuadraticFeatureMap` expands the state with linear,
square, and pairwise interaction terms. `CubicFeatureMap` and
`QuarticFeatureMap` follow the same pattern with linear terms plus exact
degree monomials. `AdditiveChebyshevFeatureMap` provides a nested,
interaction-free capacity ladder: each added degree contributes one bounded
Chebyshev term per state feature after configurable clipping/scaling.

Policy replay separates input preprocessing from policy feature mapping:

- **Policy input preprocessing** maps raw source rows to numeric policy inputs
  `z`. For real-data objectives this may include artifact preprocessing plus
  optional policy-side standardization, whitening/sphering, and PCA.
- **Policy feature mapping** maps `z` to `varphi(z)` and, for linear/softmax
  heads, the policy internally builds `phi(z) = [1, varphi(z)]`. PCA and
  whitening are not `phi`; they are upstream preprocessing.

For the real-data model-based objective, this `u` remains centered and the
revenue term uses premium multiplier `u + 1`.

`finite_difference` is a deterministic coordinate-wise central-difference baseline
that uses `2 * dim(theta)` objective evaluations per gradient call.

Core API convention:
- `sample_states(rng, n, dim)` produces state batches with shape `(n, dim)`.
- `Policy.value/grad` and `Objective.value/grad` operate on 2D `x_batch` arrays.
- `Policy.weighted_grad(theta, x_batch, weights)` is the preferred VJP-style
  path for chain-rule gradients because it avoids materializing full
  `(n_samples, theta_dim)` policy Jacobians.

Policy-free runs report theta/objective diagnostics normally and leave action
metrics such as `final_u` and `mean_u` null.

The synthetic ladder provides the policy-free benchmarks: seeded functions whose
global minimizers are known exactly by construction, so true-gap metrics need no
reference run (see MATH.md 3.7). `synthetic_quadratic_base` is a rotated
ill-conditioned quadratic and `synthetic_smoothed_nonconvex_base` a quadratic with
compactly supported traps, with piecewise convex/nonconvex rungs stubbed for later.
`dimension` and rung parameters are factory and sweep axes:

```python
config = get_config(
    "synthetic_quadratic_base",
    overrides={"dimension": 50, "function_params": {"condition_number": 1000.0}},
)
```

Ladder presets default to `l-bfgs-b` with estimators `first_order`,
`finite_difference`, `spsa`, and `stein_difference` (theta-space two-sided
mode); there is no action space, so `perturbation_space="u"` is rejected.

Ladder runs record their construction in `summary.json` as
`{rung, spec, w_star, fingerprint}`, so a saved run can be replayed with
`SyntheticFunction.from_dict(...)`. The fingerprint makes a changed `from_seed`
construction fail loudly rather than silently rebuild a different function.

For `synthetic_smoothed_nonconvex_base`, `function_params={"depth_fraction": ...}`
controls whether the traps are genuine local minima. The default `0.9` traps every
basin; lowering it toward `0.1` makes descent roll straight through, leaving the
rung unimodal despite still being the nonconvex rung.

`NoisyObjective` wraps an existing objective with additive deterministic
action-level noise $$\hat{M}(x,u)=M(x,u)+\delta(x,u)$$. The
`HomoskedasticGaussianNoise` adapter (constant std) is keyed by exact
`(x, u, seed)`, so the same row/action pair has the same noise on every call.
`HeteroskedasticGaussianNoise` scales the same keyed unit-normal field by
$$\sigma_0 + \gamma\,|u - u_c|$$, so noise grows with action distance from
`u_center` (typically the planted optimum) and vanishes near the global
minimum when $$\sigma_0 = 0$$. It exposes noisy value
oracles for zeroth-order optimization and intentionally has no analytical
gradient; use `base_objective.grad(...)` when inspecting the true non-noisy
objective gradient. Summaries and policy evaluations use the wrapped clean
objective when it exposes `base_value(...)` / `base_value_at_u(...)`, while
optimizer traces still record the noisy oracle values. For trace diagnostics on noisy objectives,
`CorrectnessSpec(gradient_source="denoised_exact")` uses the exact gradient of
the wrapped clean objective, while `gradient_source="exact"` still refers to the
optimizer-facing noisy objective.

`BiasedObjective` wraps an existing objective with deterministic action bias
$$\hat{M}(x,u)=M(x,u)+b(x,u)$$. `LinearActionBias` uses
$$b(u)=-\lambda_{bias}u$$, so positive `lambda_bias` makes larger actions look
artificially better for minimization. `UpperSupportHingeBias` uses
$$b(u)=-\lambda_{bias}(u-h)_+$$ with `h = support_center + support_radius`, so
the surrogate is exact inside support and optimistic only above support. The
wrapper exposes the biased surrogate to the optimizer while `base_value(...)` /
`base_value_at_u(...)` preserve true-objective reporting.

Policy-free objectives can instead use `ThetaBiasModification`. The built-in
one-dimensional fields are `LinearThetaBias` ($$\alpha x$$),
`ArctanThetaBias` ($$\alpha\arctan x$$), and
`ArctanRemainderThetaBias` ($$\alpha(x-\arctan x)$$).

## Documentation

Full API documentation, objective formulas, and configuration reference are
available in `docs/` (generated via pdoc). `MATH.md` provides a central
reference for all mathematical formulas implemented in `src/`, organized by
module layer.

## Data Sources

Available base presets include:

| Preset | State source | Objective |
|---|---|---|
| `synthetic_quadratic_base` | Fixed dummy batch (ignored) | `StronglyConvexQuadratic` (seeded rotation, configurable condition number) |
| `synthetic_smoothed_nonconvex_base` | Fixed dummy batch (ignored) | `SmoothedNonconvex` (known global minimum, local-minima traps) |
| `zeroth_order_proof_base` | Fixed dummy batch (ignored) | One-dimensional strongly convex sine-perturbed quadratic with known minimum |
| `fixed_regression_base` | Synthetic N(0, I) | `FixedRegressionObjective` |
| `real_data_linear_base` | All complete eligible raw acceptance CSV rows by default; seeded `n_samples` draw when set | `ModelBasedObjective` (linear bundle, analytical grad when supported) |
| `real_data_xgb_base` | All complete eligible raw acceptance CSV rows by default; seeded `n_samples` draw when set | `ModelBasedObjective` (XGBoost bundle, FD acceptance gradient) |
| `real_data_monotone_spline_xgb_base` | All complete rows; 200 deterministic profiles have cached curves | `ModelBasedObjective` (monotone-spline wrapper over the canonical XGB acceptance and loss models) |

Real-data overrides can select policy, feature order, preprocessing, loss source,
constraint mode, and runtime knobs without adding a new preset module. Example:

```python
config = get_config(
    "real_data_linear_base",
    overrides={
        "policy_kind": "softmax",
        "softmax_action_bounds": (-0.1, 0.2),
        "initial_u": 0.0,
        "feature_order": "quartic",
        "policy_preprocessing": "no_pca",
        "loss_source": "observed",
        "constraint_mode": "trust_constr",
        "enabled_estimators": ("first_order", "constant"),
    },
)
```

Supported policy axes are `policy_kind in {"constant", "linear", "softmax",
"mlp"}`, `feature_order in {"linear", "quadratic", "cubic", "quartic"}`,
`policy_preprocessing in {"artifact", "no_pca"}`, and `constraint_mode in
{"none", "trust_constr", "penalty", "lagrangian"}`. `compute_backend` defaults
to `"numpy"`; GLM `trust_constr` fixed-full-batch runs may use `"jax"`.
Softmax real-data runs also accept `softmax_action_bounds=(low, high)`. `loss_source` defaults to
`"predicted"`; setting `loss_source="observed"` keeps model-predicted acceptance
but uses row-aligned historical `Y_G_Loss` as the loss term. GLM real-data runs
also accept a `u_coef` override for counterfactual acceptance sensitivity sweeps;
it changes only the logistic acceptance coefficient on generated policy `u`, not
the loss term.

The objective for real-data configs is $$f(u; x) = a(x,u)(L(x) - (u + 1) \cdot p(x))$$
where $$a$$ is acceptance probability, $$L$$ is either expected financial loss
$$\hat{Y}$$ or observed `Y_G_Loss`, and $$p$$ is policy premium.

Dataset roles and paths are tracked in `src/data/dataset_metadata.py`:

| File under `src/data/` | Role |
|---|---|
| `dataset-train-test.csv` | Original 052726 export, 740,667 rows starting in 2023; retained by legacy GLM/XGB loaders. |
| `dataset-calibration-split.csv` | Calibration source, 705,311 rows starting in 2023; only `split=held_out` is eligible, with existing feature and training-ID exclusion safeguards. |
| `dataset-heldout-prev-year.csv` | 186,153 rows starting in 2022, reserved for fitting phi; no explicit prediction columns. |

These are actual, byte-preserved files, not aliases. The future optimization
cohort remains undecided. Training and unlabeled rows in the calibration file
are not calibration observations. See the [input EDA and migration guide](docs/calibration_inputs_eda.md)
for date semantics, parsing, cohort differences, hashes and historical replay.
The previous-year [80/20 phi-development split and workflow audit](docs/calibration_inputs_eda.md#previous-year-8020-split-for-phi-development)
are available via `python scratch/split_previous_year.py`: 148,922 training and
37,231 test rows, seed 20261205, with original cells and source bytes preserved.
Exports and membership/hash records live in shared
`results/calibration-inputs-eda/previous-year-split/`. Use inner validation within
the training partition for phi selection; reserve test rows for final assessment.
Runtime model artifacts live under `src/data/models/linear/`,
`src/data/models/xgb/`, and `src/data/models/monotone-spline-xgb/`. See the
[model artifact hierarchy](docs/model_artifact_hierarchy.md) for lineage and
fold selection and wrapper composition. Rebuild the hierarchy with
`python scripts/prepare_runtime_model_artifacts.py ... --fold 0 --prune`.
Runtime artifact names are date-free; each pickle records its source CV filename,
SHA-256, and selected fold as metadata.
The separately supplied calibration-split XGBoost models live in
`src/data/models/calibration-xgb/`. The two original models keep their filenames;
the new wrapper is `acceptance-smoothed-monotone-spline.pkl`. It stores only 200
policy curves, uses a different embedded XGBoost model, and currently fails on
cached-curve inference in `simulation_env`; it is not a runtime replacement. They and
`src/data/dataset-calibration-split.csv` are analysis inputs,
separate from the runtime model registry. See the
[calibration audit](docs/calibration_xgb_verification.md) for dataset differences,
split checks, inference limitations, and the reproducible analysis command.
The objective keeps raw CSV X rows at the optimization boundary and reuses each
artifact's saved `FeatureProcessor` internally. The 052726 classifiers expose
class-1 probability as direct `p_accept(x, u)`, not churn probability.
The `monotone_spline_xgb` acceptance model composes the canonical XGB model with
200 cached policy-specific PCHIP curves over `U in [0, 0.16]`. Cached curves
enforce non-decreasing churn and `[0, 1]` probability bounds. Other complete
policies follow the original wrapper contract and fall back to raw XGB, so the
cache size is not a limit on inference. Logit-spline and shifted-sigmoid runtime
families have been removed.

The GLM/XGBoost policy-capacity experiment uses those same 200 covered
customers, twenty deterministic 100/100 splits, and a shared train-standardized
19-feature policy encoder. It sweeps additive Chebyshev degrees
`[0, 1, 2, 3, 4, 5, 6, 8, 10]`, corresponding to
`[1, 20, 39, 58, 77, 96, 115, 153, 191]` policy parameters. Policies are bounded
to `u in (-0.1, 0.2)`; the fixed acceptance floor remains an optimization
penalty and is not swept. Run the CPU split-seed array with:

```bash
python scripts/run_experiment_manifest.py \
  manifests/policy_capacity_glm_xgb.json
```

The launcher expands 360 small array tasks: one task per split seed, training
model, and degree. Each task requests 2 CPUs, 16 GB, and two hours, performs one
fit, and cross-evaluates the learned policy under both model evaluators without
retraining. The sweep-level collector writes `capacity_per_split.csv`,
`capacity_summary.csv`, and canonical PDFs under
`results/policy-capacity-glm-xgb/sweeps/<sweep-id>/`. The primary
`objective_vs_policy_capacity_glm.pdf` and
`objective_vs_policy_capacity_xgb.pdf` plots show train/test expected profit per
customer against parameter count separately for each policy family; all other
capacity diagnostics use the same `_glm.pdf`/`_xgb.pdf` split. Plotting emits
PDFs only, and acceptance remains in the CSV diagnostics. The
experiment creates a locked, sweep-local XGBoost curve cache over 31 raw action
knots from `-0.10` to `0.20` and never overwrites the canonical `[0, 0.16]`
runtime artifact. The widened manifest explicitly acknowledges that aggregate
training-range coverage does not guarantee conditional support for each customer;
results outside `[0, 0.16]` are tail-sensitivity analysis, not validated empirical
or causal extrapolation. Manifests cannot widen the XGBoost grid without this
acknowledgement.

The restricted-range replication uses the same cohort, split seeds, degree
ladder, and acceptance floor while constraining the policy to the canonical
`u in [0, 0.16]` range. Its finite softmax initialization is the midpoint
`u=0.08`:

```bash
python scripts/run_experiment_manifest.py \
  manifests/policy_capacity_glm_xgb_u_0_0p16.json
```

The XGBoost-only overparameterized extension retains the complete low-degree
curve and continues through degree 32 (609 parameters) using the same 20
deterministic 100/100 splits:

```bash
python scripts/run_experiment_manifest.py \
  manifests/policy_capacity_xgb_u_0_0p16_degree_32.json
```

The full-polynomial interaction experiment instead sweeps nested total degrees
0 through 3 over the same 19 train-standardized inputs. It includes every
monomial interaction through the requested degree, giving
`[1, 20, 210, 1540]` policy parameters. Unlike the additive Chebyshev ladder,
these monomials are not clipped or rescaled after standardization:

```bash
python scripts/run_experiment_manifest.py \
  manifests/policy_capacity_xgb_u_0_0p16_full_polynomial_degree_3.json
```

The launcher expands 80 independent condition tasks—one for each split and
degree—and retains the same fixed acceptance penalty and `u in [0, 0.16]`
bounded sigmoid head.

A separate versioned analysis cache can materialize the same canonical curve
for every complete eligible source row without changing the 200-profile runtime
artifact or anything under `src/data/models/`:

```bash
# Build 10,000-row shards in a CPU array (72 tasks for 715,023 rows).
python scripts/build_full_monotone_spline_cache.py \
  --launch slurm \
  --array \
  --array-max-parallel 8 \
  --sweep-id full-715023-v1

# Resume: rerun the identical command and completed, checksummed shards are skipped.
python scripts/build_full_monotone_spline_cache.py \
  --launch slurm --array --array-max-parallel 8 --sweep-id full-715023-v1

# Collect and validate an existing run without submitting a duplicate array.
python scripts/build_full_monotone_spline_cache.py \
  --launch local --array --collect --sweep-id full-715023-v1
```

The output is staged under
`results/cache/monotone-spline-xgb-full-v1/sweeps/full-715023-v1/`. Its
`manifest.json` records source hashes, exact row coverage/order, customer IDs,
the all-customer historical-`U` weights, recipe/configuration, per-shard
checksums, timing, dtype assessment, failure rows, validation error, and disk
size. Collection rejects missing, duplicate, overlapping, reordered, or
out-of-range rows and rechecks every shard checksum. It then compares a seeded
sample to fresh calls of `fit_monotone_churn_curve`, including derivatives and
both tails.

The shard format stores the canonical 500 PCHIP knot values and analytical knot
derivatives as float32 cubic-Hermite data. This is half the curve payload of
float64 and avoids reconstructing derivatives from quantized values; the
manifest records measured tight parity errors. The loader memory-maps only the
shards needed for selected source rows:

```python
from data.full_monotone_spline_cache import load_full_monotone_spline_cache

cache = load_full_monotone_spline_cache(
    "results/cache/monotone-spline-xgb-full-v1/sweeps/full-715023-v1",
    verify_checksums=True,
)
row_indices = [10, 25, 100]
u_grid = [0.0, 0.04, 0.08, 0.12, 0.16]
acceptance = cache.acceptance(row_indices, u_grid)  # shape (3, 5)
d_acceptance_du = cache.derivative(row_indices, u_grid)
pairwise = cache.acceptance(row_indices, [0.02, 0.08, 0.14], pairwise=True)
customer_ids = cache.customer_ids(row_indices)
```

Only the model artifact X covariates are numerical objective/policy inputs.
Historical `U`, `Y_G_Loss`, `is_churn`, IDs/dates, and the lookahead
`X_upcoming_premium` column remain excluded from those inputs; the spline preset
carries `id` only as a curve lookup key. Observed `U`/churn are retained for
diagnostics and acceptance-floor summaries.
For GLM/linear artifacts, extractable first-fold coefficients are used for
array-native acceptance and loss predictions, avoiding repeated sklearn
prediction calls in value-query gradient estimators. XGBoost and unsupported
artifacts fall back to their bundled estimator prediction methods.
`PreparedGLMObjective` can further move the GLM hot path onto a compact numeric
batch with columns `[base_logit, loss, premium, policy_features...]`. Use
`prepare_glm_objective(model_based_objective, x_frame)` to materialize the
numeric objective/batch pair after raw pandas/artifact preprocessing has run once.
For GLM `trust-constr` parity experiments, `compute_backend="jax"` keeps SciPy's
constrained optimizer but evaluates the prepared GLM objective, gradients,
zeroth-order value queries, mean acceptance, and constraint Jacobian through
JIT-compiled JAX callbacks. The same prepared JAX objective also runs under the
`optax-adam` / `optax-sgd` step rules, replacing the SciPy driver with an optax
update loop (acceptance floors via the penalty/Lagrangian paths).
The JAX backend requires `batch_size=None` and
supports fixed full-batch GLM runs for `first_order`, `finite_difference`,
`gauss_stein`, `spsa`, and `stein_difference` with constant policies plus
linear or softmax policies over finite materializable feature maps, including
the built-in linear, quadratic, cubic, and quartic maps and `CallableFeatureMap`.
`MLPPolicy` is also supported: theta is unpacked into layer weights inside a
jitted forward pass and value/grad/mean_acceptance flow through autodiff, so MLP
GLM runs work with every estimator except the action-space `stein_difference`
(whose policy Jacobian is not materialized for MLP).
The expanded policy design matrix is materialized once before transfer to JAX,
so high-order or callable maps increase fixed-batch device memory use. When
launched through `main.py`, JAX configs are submitted to ORCD GPU Slurm and fail
fast if JAX reports only a CPU backend, preventing silent CPU fallback.
`NoisyObjective(ModelBasedObjective(...))` is also supported on this fixed-batch
JAX path for zeroth-order trust-constr sweeps: the clean GLM base is prepared on
device first and then re-wrapped with the deterministic noise field.
For policy-feature experiments, `ModelBasedObjective` can instead take a
separate fitted policy-side preprocessor. In that mode the policy sees the
configured policy features, while the sealed acceptance and loss model paths
still receive raw `x` and apply their saved artifact preprocessing internally.
Real-data configs use all complete eligible acceptance CSV rows when `n_samples`
is omitted or set to `None`. Setting an integer `n_samples` samples that many
complete eligible rows with the experiment seed. The selected row indices are
stored so observed-`U` diagnostics use the same source rows.
Set `train_fraction` and `test_fraction` to split the selected rows for a run;
they must sum to `1.0`, with `train_fraction > 0`. Optimizers fit only on the
training rows, while final policies are evaluated on both train and test rows in
`summary.json` and the policy diagnostic folders.
Normal runs also write reloadable trained-policy artifacts under
`policies/<estimator>/policy.json` with sidecar arrays in `arrays.npz`. These
artifacts save theta, source CSV row bindings, model/objective metadata, and the
full fitted policy-side preprocessing state so validation can be rerun without
retraining the optimizer:

```python
from experiments.policy_artifacts import load_policy_artifact

artifact = load_policy_artifact("results/.../policies/first_order/policy.json")
u_train = artifact.predict_u(split="train")
train_metrics = artifact.evaluate(split="train")
```
The policy-artifact CLI can evaluate either the trained model objective or an
observed historical diagnostic on saved run rows:

```bash
python scripts/evaluate_historical_policy_objective.py \
  --policy-artifact results/.../policies/first_order/policy.json \
  --objective model \
  --split train

python scripts/evaluate_historical_policy_objective.py \
  --policy-artifact results/.../policies/first_order/policy.json \
  --objective historical \
  --split all

python scripts/evaluate_historical_policy_objective.py \
  --u-source historical \
  --model-type glm \
  --acceptance-source model \
  --technical-price-source historical
```

`--objective model` replays
`p_accept_model(x,u) * (loss_hat_model(x) - revenue)`, matching training
metrics for the same split. `--objective historical` uses observed outcomes
`(1 - is_churn) * (Y_G_Loss - revenue)` with the learned policy `u`, so it is
an observed-outcome diagnostic and need not match the training objective.
`--u-source historical` does not use the optimized policy action; it evaluates
historical CSV `U` with independently selected `--acceptance-source` and
`--technical-price-source` values, each one of `historical` or `model`.
Supported splits are `train`, `test`, and `all`, where `all` means all selected
rows from the run before train/test splitting.
To inspect client-level counterfactual acceptance curves for a saved policy,
sample clients from low/medium/high mean-sensitivity and predicted-loss tertiles:

```bash
python scripts/plot_policy_acceptance_grid.py \
  --policy-artifact results/.../policies/first_order/policy.json \
  --split all \
  --u-min 0 \
  --u-max 0.15 \
  --u-count 61 \
  --n-clients 10
```

This writes separate three-panel acceptance-curve plots by sensitivity and by
predicted loss under `results/policy-acceptance-grid/`, with each sampled
client's artifact policy action overlaid on its predicted acceptance curve.
When plotting is enabled, real-data runs write optimization plots under
`plots/optimization/` and final customer-level policy diagnostics under
`plots/policy_train/` and `plots/policy_test/`. Policy diagnostics include final
metric bars with 25-75% customer ranges, observed-vs-policy `u` and acceptance
histograms, `delta_u_histogram.png` showing `Δu = optimized customer u - historical u`,
`delta_u_by_sensitivity.png` showing the same `Δu` against absolute acceptance
sensitivity at `u=0.08`, `objective_contribution_summary.png` showing
customer-level expected profit spread and expected profit vs predicted
acceptance, and one
`u_acceptance/<estimator>.png` file per estimator showing the final action
histogram, customer acceptance-vs-`u` scatter, and raw objective contribution
histogram.
Plot generation writes per-plot wall-clock diagnostics to `plots/plot_timings.json`.
For model-based objectives, theta contour plots are evaluated on a deterministic
subsample of at most 200 rows so large real-data experiments do not spend most
of their time rendering diagnostics; their contour grid is also capped at 20x20
instead of the default 60x60 used for cheaper synthetic objectives.

`ExperimentConfig` supports two acceptance-floor paths for objectives exposing
`mean_acceptance(theta, x_batch)`:

- `step_rule="trust-constr"` enforces `mean_acceptance >= acceptance_floor`
  directly inside SciPy as a nonlinear constraint. This is the constrained GLM
  path used by the softmax and linear trust-region presets.
- penalty-based step rules such as `l-bfgs-b` use
  `acceptance_penalty_weight` and `acceptance_penalty_temperature`, which add a
  differentiable penalty to `ModelBasedObjective`. This remains the XGBoost
  floor path.
- lagrangian scalarization uses `lagrangian_lambda` together with
  `acceptance_floor`, optimizing
  `J(theta) + lagrangian_lambda * (acceptance_floor - mean_acceptance(theta))`.
  This path is available on unconstrained step rules and keeps experiment
  summaries on the raw objective `J(theta)` so lambda sweeps can be compared on
  the same frontier.

`scripts/run_sweep.py` is a generic seed-aware preset sweep launcher around
`experiments.sweep_utils.run_sweep(...)`. Pass a base preset plus JSON overrides,
override lists, or override grids; use `--requires-jax` when a sweep should submit
to the GPU Slurm profile.

`scripts/run_experiment_manifest.py` is the preferred reusable entry point for
new sweeps. The JSON manifest must explicitly specify the objective preset,
objective modifications, optimizer, seed policy, truth source, launch mode, and
array structure. Reruns verify the saved contract and skip completed variants.
For generic `optimize`, `band`, and `optimize_with_band` tasks, `--force` now
rejects completed runs; choose a fresh `--runs-root` within the same experiment
family for a new revision. Any Python source edit (including documentation in
source), changed input or numerical package version invalidates resume. An optional `reporting` array
attaches named, completion-aware post-run recipes to this same manifest format.
Example:

```json
{
  "name": "quadratic-noise-grid",
  "objective": {"preset": "synthetic_quadratic_base", "overrides": {"dimension": 10}},
  "objective_modifications": [],
  "optimizer": {
    "step_rule": "l-bfgs-b",
    "compute_backend": "numpy",
    "t_steps": 100,
    "step_size": 0.01,
    "n_grad_samples": 64,
    "enabled_estimators": ["first_order", "finite_difference"],
    "plot": true
  },
  "seeds": {"run_seeds": [7, 8, 9], "anchor_seed": 7, "vary": ["theta"]},
  "truth": {"source": "clean_base_objective"},
  "launch": {"mode": "slurm", "array": "variant", "array_max_parallel": 6},
  "matrix": {"dimension": [10, 25, 50]}
}
```

The monotone-spline family uses the standard experiment runner through the
`real_data_monotone_spline_xgb_base` preset.
Outputs land under `results/real-data-monotone-model-hierarchy-199/`.

`scripts/run_noisy_glm_theta_variance_sweep.py` runs the all-data trust-constrained
GLM noisy-objective sweeps on GPU/JAX. By default it uses the saved no-noise
first-order run at
`/home/anakhag/projects/generali-pricing/results/real_data_glm_base__20260706_124627/summary.json`
as truth, centers heteroskedastic noise at that run's final mean `u`, sweeps
theta starts along the real initialization-to-truth line by L2 distance, and
sweeps homoskedastic/heteroskedastic noise variance for zeroth-order estimators.
Outputs land under `results/noisy-glm-*-sweep/` with final CSVs and theta-distance
diagnostic plots.

`scripts/run_glm_softmax_alpha_sweep.py` runs the trust-constrained softmax /
no-PCA / linear-feature GLM setup over symmetric action bounds
`[-alpha, alpha]` for `alpha in {0.5, 0.4, 0.3, 0.2, 0.15, 0.125, 0.1, 0.075}`.
It writes normal per-alpha runs and policy artifacts under
`results/glm-softmax-alpha-sweep/alpha_<value>__<timestamp>/`, then writes aggregate outputs
under `results/glm-softmax-alpha-sweep/alpha_sweep_<timestamp>/`: final
objective/profit CSVs and plots, acceptance-threshold profit summaries, and one
expected-profit-by-`u`-bin diagram per alpha. It accepts the shared launch flags;
`--launch slurm --array` runs one alpha value per array task.

`scripts/run_glm_u_coef_sweep.py` runs the softmax/no-PCA/trust-constr GLM setup
over `200000` sampled rows and direct acceptance coefficients
`u_coef in {-4, -5, -8, -10, -20}` with per-run policy distribution plots
enabled. It writes per-run outputs under `results/glm-u-coef-sweep/<u_coef-run>__<timestamp>/`
plus aggregate `glm_u_coef_sweep.csv` and frontier plots under
`results/glm-u-coef-sweep/u_coef_frontier_<timestamp>/`. It accepts the shared
launch flags; `--launch slurm --array` runs one `u_coef` value per Slurm array
task and submits a collector to write the same aggregate outputs.

`scripts/run_glm_sensitivity_bucket_experiment.py` buckets all complete GLM rows
into low/medium/high local price-sensitivity tertiles using
`|d p_accept(x, u_ref) / du|` at the median observed historical `U`, then runs
the same softmax/no-PCA/trust-constr GLM setup on all rows in each bucket. It
writes per-bucket policy distribution plots under `results/glm-sensitivity-buckets/`
and an aggregate `glm_sensitivity_bucket_experiment.csv` plus comparison plots
under `sensitivity_bucket_summary_<timestamp>/`. It accepts the shared launch
flags; `--launch slurm --array` runs one sensitivity bucket per array task.

`scripts/run_glm_reference_elasticity_bucket_experiment.py` repeats the bucketed
GLM experiment for reference actions `u_ref in {-0.1, 0.1, 0.2, 0.3}`, ranking
customers into low/medium/high buckets by elasticity magnitude at each reference
action. It runs only `first_order`, annotates summary charts with average bucket
elasticity magnitude, and writes per-reference summaries under
`results/glm-reference-elasticity-buckets/`. It accepts the shared launch flags;
`--launch slurm --array` runs one `(u_ref, bucket)` pair per array task.

`scripts/plot_glm_sensitivity_distribution.py` computes GLM customer
elasticities `d p_accept / du` across a default `u in [-0.3, 0.3]` grid. It
writes a mean/quantile elasticity-by-`u` curve, selected-`u` customer elasticity
histograms with default `0.5-99.5%` x-axis clipping marked on the chart, and CSV
summaries under `results/glm-sensitivity-distribution/`.

If you already have saved acceptance-floor sweep outputs and only want the
Pareto frontier for one estimator without rerunning optimization, use
`scripts/plot_saved_acceptance_floor_frontier.py`:

```bash
python scripts/plot_saved_acceptance_floor_frontier.py \
  results/glm-softmax-acceptance-floor-sweep
```

The script accepts either a direct `acceptance_floor_sweep.csv` path, a single
`acceptance_floor_frontier_<timestamp>/` directory, or the parent project output
directory. It defaults to `--estimator first_order` and writes
`pareto_objective_acceptance_first_order.png` plus
`pareto_u_acceptance_first_order.png` alongside the resolved CSV unless
`--output-dir` is provided.

To run the policy PCA-dimensionality grid over policy classes and policy-side
PCA dimensions, use:

```bash
python scripts/run_policy_pca_grid.py --n-samples 5000
```

This keeps the GLM black-box preprocessing sealed, fits configurable policy-side
preprocessors on the 19 acceptance-state columns, and writes aggregate finals,
traces, summary markdown, headline PCA/richness-gap plots, and final `u` /
acceptance-spread plots under `results/policy-pca-grid/`. The grid includes
linear-feature policies, matching softmax-wrapped feature policies, constant,
and MLP policies. The script prints per-condition progress by default; pass
`--quiet` to suppress progress output. Add `--constrained` to use `trust-constr`
with the observed GLM acceptance floor and a default 500-step cap. It accepts the
shared launch flags; `--launch slurm --array` runs one `(pca_dim, policy_class,
seed)` condition per array task.

To audit the supplied calibration-split CSV and XGBoost artifacts against the
canonical dataset, use:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scratch/verify_calibration_xgb.py
```

The deterministic audit checks every retained original value, split membership,
ID overlap, missingness, saved out-of-fold metrics, and model prediction replay.
Tables, input/source hashes, and `summary.json` live in the shared
`results/calibration-xgb-verification/` folder; the driver refuses to overwrite
completed outputs. See the [audit findings](docs/calibration_xgb_verification.md)
for the filtered dataset and unresolved OOF/export discrepancy. This is analysis
tooling and does not fit models or change the runtime model registry.

To query the existing acceptance model at fixed constant actions without
running optimization, use:

```bash
python scripts/query_acceptance_at_u.py \
  --model-type glm \
  --u-count 101 \
  --n-rows 500
```

The script loads the preset objective and state batch, then reports mean
acceptance for each sampled `u` value. It writes acceptance curves and a
historical-`U` histogram with sampled constant-`u` rug marks under
`results/acceptance_queries/<model_type>/` by default. Use `--output-subdir`
to choose a subdirectory under `results/acceptance_queries/`, or pass explicit
values with `--u -0.3 0.0 0.2` instead of `--u-count`.

### Manifest-driven real-data reports

Reusable real-data analyses belong in the optional `reporting` array of the
existing experiment manifest format. Reports run during collection, are
completion-aware through `provenance.json`, and write under
`results/<manifest-name>/reports/<report-name>/`. No separate real-data
manifest kind is required.

For example, add this block to a normal manifest:

```json
"reporting": [
  {
    "name": "profit-dispersion",
    "recipe": "real_data_profit_dispersion",
    "options": {
      "models": ["glm", "exact_spline_xgb"],
      "cohort": {"sample_size": 20000, "seed": 20260831},
      "action_grid": {"min": -0.1, "max": 0.2, "count": 301},
      "n_jobs": 1
    }
  }
]
```

The `models` line is the model-selection seam. Choose any subset of `glm`,
`xgb`, `monotone_spline_xgb`, and `exact_spline_xgb` without copying analysis
code. The shared implementation resolves artifacts, eligible rows, model
frames, profit conventions, spline construction, statistics, PDF output, and
input/output hashes. Cohort indices and action-grid values are recorded so a
report can be replayed exactly.

New reusable feature analyses should follow the same pattern: add a validated
recipe under `src/experiments/reporting/`, put model/data calculations under
`src/reporting/` or `src/data/`, and keep the manifest as the source of run
parameters. Drivers for concluded analyses are retained only for provenance in
`scratch/retired_real_data_analysis/`; they are not supported entry points.


To inspect optimizer price outputs and their local stability on the exact 200
customers stored in model_processing's monotone smoothing wrapper, run:

```bash
python scripts/run_policy_cliff_perturbation_diagnostic.py
```

This runs exactly two arms, raw XGBoost and stored monotone-spline acceptance,
under SciPy `trust-constr` with the hard inequality
`mean_predicted_acceptance >= acceptance_floor`. Both use the XGBoost model
embedded in the wrapper and share model_processing's XGBoost loss artifact. The
bounded sigmoid policy defaults to `u in [-0.1, 0.2]`, and both models start from
the feasible constant policy `u=-0.05`. Raw-tree action derivatives use central
one-dimensional `u` perturbations (default `0.001`); stored splines use their
analytical piecewise-polynomial derivatives. A default 161-point local replay
over `delta_u in [-0.01, 0.01]` writes aggregate curves, adjacent-grid
customer-jump statistics in `cliff_step_summary.csv`, and a dense cliff plot.
Outputs live under
`results/policy-cliff-trust-constr-diagnostic/<timestamp>/`. The acceptance
floor applies to the cohort mean and defaults to historical observed acceptance.
External artifact/dataset hashes and deterministic mean imputations are recorded
in `provenance.json`.


To benchmark GLM analytical acceptance speed, Stein-difference call counts,
objective-cache behavior, and contour-subsampling speed on the bundled real-data
objective, use:

```bash
python scripts/benchmark_experiment_speed.py --n-rows 1000 --grid-size 10
```

To evaluate a saved final policy under actual historical acceptance and observed
loss, use:

```bash
python scripts/evaluate_historical_policy_objective.py \
  --summary-json results/<slug>__<timestamp>/summary.json \
  --estimator first_order
```

The script reconstructs the saved real-data row sample from the run seed and
`n_samples`, computes final policy prices from the saved theta, and evaluates
`(1 - is_churn) * (Y_G_Loss - (u_policy + 1) * X_policy_premium)`. It prints the
theta used for manual verification and writes aggregate `summary.json` plus
row-level `per_row.csv` under `historical_policy_objective/<estimator>/` beside
the input summary by default.

For script-only checks that use historical CSV actions instead of optimized
policy actions, choose historical or model sources for acceptance and technical
price (`technical_price` is the loss term in the objective):

```bash
python scripts/evaluate_historical_policy_objective.py \
  --u-source historical \
  --model-type glm \
  --acceptance-source model \
  --technical-price-source historical

python scripts/evaluate_historical_policy_objective.py \
  --u-source historical \
  --model-type glm \
  --acceptance-source historical \
  --technical-price-source model

python scripts/evaluate_historical_policy_objective.py \
  --u-source historical \
  --model-type glm \
  --acceptance-source model \
  --technical-price-source model
```

All three evaluate
`acceptance_source(x,U_historical) * (technical_price_source(x) - (U_historical + 1) * X_policy_premium)`.
Use `--summary-json results/.../summary.json --split train|test|all` to reuse a
saved run's row sample; otherwise the script uses deterministic complete
eligible rows for `--model-type`. Outputs are written under
`historical_u_objective/<acceptance_...__technical_price_...>/`.

## Creating Config Presets

Prefer adding real-data variants through `get_config(..., overrides={...})`
rather than creating one-off preset files. Use
`src/experiments/configs/config_template.py` only for genuinely new synthetic or
non-real-data experiment families.

## Results

Each run writes artifacts under the shared external results root
(`~/projects/generali-pricing/results` by default):

- `results/<slug>__<timestamp>/` -- normal run directory
- `results/<project>/<variant>/seeds/seed-<seed>/` -- seed-sweep heavy artifacts
- `results/slurm/%x-%j.out` -- Slurm logs

Override the root with `GENERALI_RESULTS_ROOT`. Existing gitignored in-repo
`outputs/` directories are not migrated automatically.

Run artifacts include:

- `summary.json` -- full result payload
  including final trust-constr diagnostics such as `constraint_penalty`
  and any configured constant-`u` baseline evaluations; estimator results
  include both the mean objective `final_value` and summed objective
  `final_objective_sum`, plus `train` and optional `test` metric blocks;
  when a preset call site is known, `preset` records the preset name, variant,
  run seed, and serialized overrides
- `plots/optimization/steps.csv` -- per-step metrics for every estimator
- `plots/optimization/` -- loss curves, gradient norms, step sizes, and theta contour plots
- `plots/policy_train/` -- real-data final policy diagnostics on optimization rows
- `plots/policy_test/` -- real-data final policy diagnostics on held-out rows when configured

Weights & Biases integration is available for experiment tracking. See the
docstrings in `src/experiments/config.py` for W&B configuration fields.

## Adding a New Zeroth-Order Method

To add a new value-query estimator and run it through experiments:

1. Add a `GradientMethod` class in `src/optimization/gradients/methods.py`
   (follow `FiniteDifferenceGradient` / `GaussSteinGradient` /
   `SteinDifferenceGradient` / `SPSAGradient`).
2. Re-export it in `src/optimization/gradients/__init__.py`.
3. Add a solver wrapper in `src/optimization/solvers.py` that instantiates
   `Optimization(..., <YourGradientMethod>(), ...)`.
4. Register the estimator in `_ESTIMATOR_ORDER` and `_ESTIMATOR_SPECS` in
   `src/experiments/run.py`.
5. Register the estimator key in `src/experiments/config.py`
   (`allowed_estimators` in `ExperimentConfig.__post_init__`).
6. Add plot metadata in `src/reporting/visualization.py`
   (`ESTIMATOR_STYLES` and `_TRACE_ORDER`) so it renders in plots.

Finally, include your estimator key in `enabled_estimators=(...)` in a preset
under `src/experiments/configs/`.

## Reproducibility

The demo uses a fixed RNG seed (default 7, configurable per
`ExperimentConfig.seed`). For new runs, `ExperimentConfig.seed_setup` can split
that into explicit seed streams:

- `data_seed`: synthetic state sampling or real-data row subsampling.
- `split_seed`: train/test split permutation.
- `theta_seed`: random policy initialization when `theta0=None` or MLP theta is initialized.
- `noise_seed`: deterministic objective-noise surfaces such as `NoisyObjective`.
- `optimizer_seed`: mini-batches and stochastic gradient-estimator perturbations.

If `seed_setup` is omitted, all streams use the legacy `seed`. If a
`SeedSetup(run_seed=...)` is provided, any omitted stream is derived
deterministically from `run_seed`, while explicit stream seeds remain fixed
(seed logic lives in the `experiments.seeds` package). Per-estimator optimizer
RNG streams are independent of `enabled_estimators` ordering.

For seed-replicated sweeps with error bars, use the canonical
`experiments.sweep_utils.run_sweep(base_preset=..., run_seeds=(...), ...)`. It
replicates every variant across `run_seeds`; by default `vary=("theta",)` keeps
data, split, and noise identical across replicates and only reinitializes policy
`theta`. Each variant collects all its seeds under one folder
(`summary-seed-<seed>.json` plus aggregate error-bar plots and
`seed_grid_summary.csv`). A plain seed sweep is just the no-axis case. Note that
the stochastic estimators draw perturbations from `optimizer_seed`, so add
`"optimizer"` to `vary` to put error bars on their estimator noise, not just
initialization. The older `experiments.seed_repeats.run_seed_repeats(...)`
remains for its CSV-only output.

## Contributing

See `AGENTS.md` for development workflow, code organization, and testing
guidelines.

The wild-bootstrap envelope runner now fits the residual `Y - fhat` and reports
separate lower/upper radii. Quadratic baseline and moved-point manifests are
`manifests/uncertainty-envelopes-quadratic-residual*.json`; see
[the envelope guide](docs/wild_bootstrap_envelopes.md).
