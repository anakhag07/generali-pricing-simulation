# Held-out ordinary OLS bands and constrained Stein policies

This is the supplied-data revision of `glm-spline-profit-dispersion`, configured
by `scratch/generali_heldout_ols.json` and invoked through the existing
`scratch/plot_generali_profit_residuals.py` entry point. Current deliverables are
at `/home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/heldout-ols-stein-20261129/`.
The isolated source worktree is `worktrees/feature-heldout-ols-stein`.

Only the 4,999 eligible `held_out` rows enter fitting, preprocessing, bootstrap,
optimization and reporting. Exclude the single held-out ID also appearing in
`train`; missing split labels are never interpreted as held out. Row keys are
`(id,start_date)` and candidate CSV positions are retained. Keep all 115 logged
actions outside the policy interval in the observed OLS design. No trimming,
new train/test split, CSV OOF predictions, or model refitting is performed.

The frozen acceptance and loss artifacts are explicitly selected under
`src/data/models/calibration-xgb/`. Saved preprocessors define their features.
The residual basis is intercept, ten processed numerical acceptance context
features, and action. Fit `Y-fhat` by QR ordinary OLS with `weighting="none"`:
no weights, tau, ridge or leverage correction. The bootstrap uses 1,999
independent rowwise Rademacher draws with raw fitted residuals and fixed design.
`WildLinearDesign.statistics(..., action_bounds=(-.1,.2))` evaluates the exact
continuous affine statistic at endpoints and admissible stationary points.
The 95% critical value is the 1,900th smallest statistic, with no interpolation.
Save Q, R, coefficients, residuals, leverage, signs, errors, statistics and RNG.
See MATH §7.9a for the formula and degeneracies. Grid curves are visualization
only, and neither coefficient norms nor whole-line statistics calibrate this run.

Use `r_lower=[q*s-gtilde]+` and `r_upper=[q*s+gtilde]+`; average the separately
transferred endpoints over all contexts. This asymmetric transfer follows the
pessimistic-optimization chapter. The confidence-band chapter currently states
the symmetric alternative; this implementation does not edit the thesis.

Both objectives share the existing softmax-linear policy: all nineteen saved
artifact-processed state features, standardization and sphering fitted on the
4,999 rows, no PCA truncation, an internal intercept, and bounds [-.1,.2]. This
matches the existing `no_pca` policy construction. The policy's preprocessing
is independent of the twelve-dimensional residual basis and is shared exactly
between the two optimizations. Tree inference caches transformed features and
action-independent loss but evaluates the actual frozen trees at every action.
The affine bands are evaluated analytically at every query, without interpolation.

The initial policy emits .08. Its acceptance is 0.8808195087451366, below the
fixed floor 0.8837987691265365 (88.37987691265365%). That floor is the float64
mean supplied-model acceptance at the same rows' logged actions. Preserve the
infeasible start; `trust-constr` is allowed to seek feasibility. Both Jacobians
use the repository two-sided Gaussian Stein estimator in parameter space with
sigma=.05 and 50 directions. Minimize negative mean nominal or asymmetric lower
profit, with 1,000 iterations, gtol=1e-6 and initial constraint penalty 1.
All perturbed policies remain bounded. The repository trace's usual diagnostic
RNG advances are retained and its full states saved.

`derive_seed(20261129, "heldout-ols:<name>")` owns three independent streams:
`bootstrap`, `objective_gradient`, and `constraint_gradient`. Nominal/lower runs
start from the same corresponding gradient states. Initialization is constant,
and full-batch contexts and preprocessing are deterministic. Five-iteration
pilots reset the same streams; production restarts at the original .08 policy,
not at pilot endpoints. Record pilot costs before sizing production resources.

From the isolated checkout, activate `simulation_env` and limit CPU threads:

```bash
conda activate simulation_env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scratch/plot_generali_profit_residuals.py --heldout-ols scratch/generali_heldout_ols.json --heldout-stage prepare --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/heldout-ols-stein-20261129
python scratch/plot_generali_profit_residuals.py --heldout-ols scratch/generali_heldout_ols.json --heldout-stage pilot --launch local --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/heldout-ols-stein-20261129
python scratch/plot_generali_profit_residuals.py --heldout-ols scratch/generali_heldout_ols.json --heldout-stage optimize --launch slurm --array --array-max-parallel 2 --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/heldout-ols-stein-20261129
python scratch/plot_generali_profit_residuals.py --heldout-ols scratch/generali_heldout_ols.json --heldout-stage report --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/heldout-ols-stein-20261129
```

Preparation refuses nonempty destinations. Numerical tasks require unchanged
saved source hashes and inputs, and skip already completed matching artifacts.
Every callback appends theta, objective, acceptance, constraint violation,
gradient norm and both RNG states. Interrupted or live runs cannot be silently
resumed; retain their trace, archive it with a relocation record, and explicitly
record any solver restart before a fresh run. Completed failures and iteration
limits remain valid recorded outcomes, never replacement policies. Independent
raw-frame inference checks final acceptance separately from solver success;
strict feasibility uses the actual floor without relaxation or tolerance.

The report stage verifies saved artifacts and only renders stored curves and
policy metrics/actions to CSV and vector PDF. It does not load models, fit or
optimize. Contract source snapshots retain numerical provenance; reporting source
provenance is separate. Archive pilot and interrupted artifacts with checksums
under shared `scratch-results/` before handoff and retain one current directory.

This is conditional analysis of the supplied frozen models. Their unresolved
OOF/export discrepancy remains documented in `docs/calibration_xgb_verification.md`.
There is no separate validation cohort, verified counterfactual truth, empirical
coverage result, or global-optimality certificate. Nominal 95% interpretation
depends on the thesis's residual-model and noise assumptions. A constrained
shared-policy extension does not inherit its individual-action pointwise regret
statement unchanged.

## Implementation validation and pilot provenance

The 95 distinct focused and math-document tests passed, including actual
constrained-solver deterministic replay, independent polynomial-root statistics,
OLS/bootstrap refits, transfer signs, cohort exclusion, bounded queries and
constraint-gradient stream routing. The small synthetic `main.py --launch local`
smoke passed. The math-rendering check used the existing Markdown development
dependency from a temporary test-only directory; production dependencies were
unchanged. API pages were regenerated for the updated affine statistic.

The actual dataset's QR reconstruction maximum error was 1.33e-14; independent
bootstrap refits agreed within 1.04e-13. Maximum leverage was 0.0822335 and the
critical value was 327.29634809381054. Exactly 1,899 statistics lie below it.
The five-iteration nominal/lower pilots took 17.69/16.21 seconds. Production's
first five iterations reproduced both pilot parameter traces and RNG states
exactly. Pilot extrapolation selected one CPU, 2 GB and three hours per task.

Completed pilots and their launcher records were moved unchanged to
`/home/anakhag/projects/generali-pricing/scratch-results/heldout-ols-stein-20261129/`.
The [relocation index](../scratch/retired_experiments/heldout_ols_stein_20261129.json)
records every old/new path and checksum and the retained synthetic demo. Resolve
historical pilot references through this index; completed provenance is unchanged.

## Completed paired run

Production array 31029839 and collector 31029840 completed without interruptions
or solver restarts. Numerical sources are pinned to commit `9ad0884`, with exact
snapshots in the deliverables' `sources/` directory. Later commits add validation
and documentation only; numerical source hashes still resolve unchanged.

| Optimized objective | Nominal mean profit | Lower mean profit | Mean acceptance | Mean action | Iterations | Runtime |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 116.280398 | 94.686849 | 89.449837% | 0.079242 | 218 | 634.44 s |
| Asymmetric lower | 117.350867 | 95.226995 | 88.676641% | 0.084369 | 148 | 405.61 s |

Both independent acceptance checks pass the exact 88.3798769% floor with zero
violation. Both solvers returned success on `xtol`, rather than achieving the
gradient tolerance: final optimality measures are 2.78957 and 0.93562, with
objective-gradient norms 11.10568 and 1.34872. Preserve this distinction.
The lower-objective run also achieves higher nominal profit than the nominal
run; these locally obtained endpoints do not establish ordering of the true
optimized objectives or demonstrate that the nominal objective was solved well.

The four report CSVs are byte-identical under guarded replay with fitting,
model evaluation and optimization disabled. All three PDFs open, contain no
raster images, and render identically to the archived initial collector report.
They were visually inspected for readable, complete labels. Rendering checks
used memory only and saved no raster previews. The collector's original report
and its checksums are retained in the same relocation index under
`scratch-results/heldout-ols-stein-20261129/collector-report/`.

Current deliverables include `paired_policy_metrics.csv`, `policy_actions.csv`,
`policy_action_histograms.csv`, `context_averaged_envelopes.csv`, the three
corresponding vector PDFs, `calibration.npz`, per-policy NPZ/JSON/JSONL traces,
`contract.json`, `validation.json`, and the retained approved plan. All 4,999
contexts enter every reported metric and curve. The exact input CSV and model
files remain in the canonical checkout, verified by the contract's hashes.
