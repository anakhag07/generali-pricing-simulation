# Agent Instructions

## Current synthetic target-supremum round (2026-12-07)

The user approved 200 repetitions, coverage over the 1,000 independent fixed
optimization covariates and every real action, and the compact Generali figure
style. The full 35-dimensional total-degree-three feature map represents the
quartic pair's cubic residual exactly. Use
`manifests/synthetic-manuscript-target-supremum.json` and
`docs/synthetic_target_supremum.md`; the protocol extends the existing
polynomial-residual manifest family. Numerical sources are frozen at `65c2c69`.
Pilot job 32127601 supplies repetition 0: 132.1 seconds numerical work,
175 seconds Slurm elapsed, 600636 KiB peak memory. All 15,000 saved actions
have gap bounds at most 1e-6, with no unresolved checks; an independent audit
matches 6,000 exhaustive bootstrap fibers. Keep this repetition in the run.
Reporters and audits may change independently of frozen numerical sources.
Results are shared `results/synthetic-manuscript-target-supremum/`.
The older five Generali branches were merged through PRs #204--#208 into
simulation main `fd341ef`. Their local branches/worktrees were removed at the
user's request; exact source archives, symlinks, checksums, retained refs and
restoration commands are indexed in shared
`scratch-results/worktree-cleanup-20261207/index.json`. Restore original source
paths for historical replay; preserve this active synthetic worktree.
## Completed semisynthetic experiment (2026-12-08)

Array 32178926 and collector 32178983 completed: 200 repetitions, 3,000 feasible
calibrated allocations, no missing repetitions, integrity failures or unresolved
coverage. All 502 numerical gap-target misses are retained under the explicit
user-approved policy; maximum bound is 8.822531e-5 euros per customer. Solver
termination is distinct: 2,290 gtol, 678 xtol, 32 budget stops. The current shared
report/ contains three visually checked PDFs and full CSV/audit outputs.
See launch/completion-verification.json and launch/production-slurm-accounting.json.
Production plus collection took 5h39m48s from first worker start. Preserve all
three source contracts (aa38f40, fb2591e, 4411e34) and completed artifacts.

## Semisynthetic full-size pilot (2026-12-07)

The user explicitly approved proceeding with the unchanged frozen protocol
while reporting all finite gap-target misses. All five initial repetitions
passed independent replay and all 75 allocations are feasible; eight exceed
the 1e-6 target, with maximum bound 3.18e-6. Keep the target and every flag
visible, but do not block execution merely on those finite accuracy flags.
Missing work, failed checksums/replay, infeasibility and unresolved coverage
still fail. The separate scratch/semisynthetic_accuracy_policy.py companion
implements this authorized execution policy; its source hashes and the user's
approval are recorded in launch/accuracy-reporting-policy.json. It preserves
both original frozen source sets and the strict audit. The original blocked
chain is historical; current replacement job IDs are in launch/execution.json.
Execution permissions are already resolved; do not request approval again for
the accepted finite-gap reporting policy.

The user approved the explicit fitted functions, completed the full-size timing
pilot, and subsequently authorized overnight production once necessary
permissions were addressed. Validation array 32171195 completed repetitions 1-4.
The approved gate is released; production array 32178926 runs repetitions 5-199
at concurrency 16, followed by collector 32178983. The additional accuracy-policy
companion is frozen at 4411e34 and all 25 focused tests plus the CPU demo pass.
See launch/execution.json under the shared result root
for all job IDs and dependencies. See docs/semisynthetic_target_supremum.md and
manifests/semisynthetic-manuscript-target-supremum.json. Keep numerical sources
frozen after prepare. Use the repository optimizer for every reported allocation;
the invertible acceptance-coordinate parameterization preserves the direct-price
feasible set. Report feasibility, gradient termination, and independently bounded
global gaps separately. Preserve all existing studies and frozen inputs.
The numerical sources remain aa38f40. New operational/audit/report companions
have their own source-hash contract and may not be changed while jobs use them.
Keep the original 200 repetitions, 999 draws, five methods, three noises, and
1e-11 gradient / 1e-6 objective-gap targets. Label all new outputs and jobs as
the semisynthetic experiment. No additional permission is anticipated for the
submitted dependency chain; numerical failures must remain visible.

## All-phi main-text comparison (2026-12-06)

The user authorized all twelve frozen previous-year phi maps on the SAME 20,000
optimization customers and matched spline cache, plus 4,999 calibration rows.
Use `scratch/generali_all_phi_direct_actions.json` through the existing manuscript
entry point. Compare base naive and OLS/WLS lower endpoints using first-order
references and value-only action-space Stein differences. Main-text figures use
Stein; select the main phi by previous-year OLS predictive RMSE, independently of
pricing outcomes. Keep the 88% floor, [-10%,+20%] bounds, exact seed pairing,
and no phi-corrected naive arm. No phi or curve retraining. See
`docs/all_phi_direct_actions.md`. Local numerical commits are authorized.
Preserve previous frozen worktrees and output contracts. The thesis real-data
section and experiment appendix are authorized targets; keep existing colors
and use compact horizontal Matplotlib figures. The sweep is complete: 49 full
archives plus one independently recovered selected allocation. The current
report has six main and five appendix vector PDFs. Per the latest user
instruction, first-order comparisons remain private numerical references in
result files and are excluded from the real-data draft and appendix.

## Direct-action comparison (2026-12-06)

The latest user request replaces the proposed shared-policy run with one price
variable per customer while retaining the 88% portfolio acceptance constraint.
Use the existing manuscript entry point's `phi128-matched-spline` revision,
one frozen 128-128-16 seed-2 map, and the new matched spline cache. Run only
base naive and OLS/WLS lower-bound objectives; the user explicitly excluded
phi-corrected naive. No representation training or spline fitting. See
`docs/phi128_direct_actions.md`. This supersedes the older as-is artifact and
shared-policy instructions for this new comparison only; retain their outputs.

## Previous-year MLP downstream optimization (2026-12-06)

The user authorized the two supplied acceptance artifacts as-is, including the
wrapper's different embedded trees and original sparse cache/fallback behavior.
Use the existing `--manuscript-mlp` entry point with revision
`previous-year-mlp-acceptance`. The new study uses all 12 frozen previous-year
maps, fresh OLS/full-design WLS heads on 4,999 held-out calibration rows, and the
exact earlier 20,000 optimization covariates. Do not retrain phi or rebuild
smoothing curves. Only a study-local in-memory SciPy coefficient compatibility
repair is authorized; keep the wrapper out of the runtime registry.
The 48 calibrated solves plus two naive baselines use identical numerical floor,
bounds, optimizer settings and paired random streams. GPU evaluation of arbitrary
MLP depths must account for U at encoded column 10, before categorical one-hot
columns. Source snapshots freeze after prepare; preserve this checkout while
jobs are queued or running. See `docs/previous_year_mlp_optimization.md`,
MATH §7.24c and the shared `previous-year-mlp-acceptance` deliverables directory.

## Previous-year MLP representation study

The user explicitly confirmed `Y_G_Loss` is observed loss. The new
`previous-year-mlp` revision trains and assesses phi exclusively on the 2022
previous-year data, preserving its existing 80/20 memberships. Do not load either
2023 dataset or reuse an old phi for this study. The fixed supplied calibration-XGB
model files only construct the base profit prediction at logged actions.
The four tanh stacks are 16→16, 64→64→16, 128→128→16 and 256→256→128→16,
each at three seeds. Fit GPU JAX losses through the repository L-BFGS-B optimizer;
all feature maps have sixteen learned columns plus intercept. Internal validation
is carved from training only. Matched OLS/full-design WLS readouts also use only
previous-year training responses; no confidence bands are inferred from these
non-independent readouts. The user requested ranking by observed test error:
label this descriptive model selection, not a fresh test assessment of its winner.
Use the existing residual entry point's `--previous-year-mlp`/stage interface and
`scratch/generali_previous_year_mlp.json`; see MATH 7.20a and the residual-basis
study guide. Results are shared `results/glm-spline-profit-dispersion/previous-year-mlp/`.
Historical completed contracts and the separate calibration/optimization work
remain unchanged. New numerical sources must stay frozen after preparation.

The twelve GPU fits completed under numerical commit `761f39d` and Slurm array
`31841803`. Best mean test OLS RMSE is 60.574 ± 0.003 (initialization SD) for
128→128→16; 64→64→16 has slightly lower MAE. Capacity gains are modest.
All runs use validation early stopping, not certified neural convergence.
The eligible split is 147,675 train / 36,907 test, with 132,907 neural-fit and
14,768 internal-validation rows. All twelve maps remain available for downstream
comparisons; no calibration or optimized-action performance has been measured.
`scratch/verify_previous_year_mlp.py` audits saved hashes, splits, checkpoints,
prediction replay, metrics, leverage and vector PDFs without fitting. The report
and `verification.json`/`execution.json` are in the result folder. Pilot/demo
archives are indexed by `scratch/retired_experiments/previous_year_mlp_validation_20261205.json`.
The additional training-loss PDF and its provenance JSON live at the result root.
`scratch/plot_previous_year_mlp_training_loss.py` replays the twelve histories;
the frozen numerical sources and original report stay unchanged.

## Dataset roles and input audit (2026-12-05)

This section supersedes older dataset-path and alias descriptions below.
The physical input files are `src/data/dataset-train-test.csv` (original 2023
training/test export), `src/data/dataset-calibration-split.csv` (calibration:
`split=held_out` only, with existing feature and training-ID exclusion safeguards),
and `src/data/dataset-heldout-prev-year.csv` (2022 policy starts, reserved for fitting
phi). The optimization cohort remains undecided. Legacy runtime loaders retain
the original population under its new filename. The calibration path is now a
regular file, not a symlink. Input bytes and completed contracts are unchanged;
`scratch/retired_experiments/calibration_inputs_relocation_20261205.json` records
old/new paths and SHA-256 hashes. Restore recorded paths and pinned sources for
historical replay instead of rewriting historical contracts.

The supplied wrapper is `models/calibration-xgb/acceptance-smoothed-monotone-spline.pkl`
under `src/data/`. It contains a different embedded XGBoost model from the supplied
calibration acceptance pickle and caches only 200 policy curves (2 calibration
held-out, none previous-year). Its probability columns are acceptance then churn;
raw XGB classifiers return churn then acceptance. Cached inference currently fails
on serialized SciPy interpolator compatibility; independent saved-coefficient
analysis is diagnostic, not verified wrapper inference. Keep it out of the runtime
registry. The previous-year `Y_G_Loss` uses decimal commas; the user subsequently
confirmed it is observed loss (see the new study above). The reproducible driver is
`scratch/audit_calibration_inputs.py`; the single deliverables folder is shared
`results/calibration-inputs-eda/`. See `docs/calibration_inputs_eda.md`.

The requested previous-year 80/20 split is in that folder's `previous-year-split/`:
148,922 train / 37,231 test rows, before eligibility filtering. Reproduce with
`scratch/split_previous_year.py --split-seed 20261205`; the dedicated
`phi_previous_year_train_test` PCG64 stream owns only this membership. Original
cells and input bytes are preserved; assignments and hashes are saved. Use inner
validation within train to select phi; reserve test for final assessment.
The original input audit trained no phi or policy; the subsequent phi study is
documented above. The optimization cohort remains unresolved. The current manuscript adapter still pins
the old MLP hash; the workflow/missing-work audit is in the input EDA guide.

The December 2 synthetic counterpart is `manifests/synthetic-manuscript-weighting.json`,
using the existing wild-envelope/polynomial manifest family with
`protocol: thesis_contextual`. `contextual_polynomial.py` owns affine-equivalent
total-degree features, actual continuous function-coverage checks and unrestricted
repository first-order endpoints; `contextual_study.py` owns immutable inputs,
paired repetitions and launch; `contextual_reporting.py` only replays saved data.
Keep calibration and evaluation contexts independent and fixed. Do not use the
coefficient-containment event as measured coverage. The numerical reference uses
quadratic tail bounds and polynomial sign checks; algebraic candidates may only
initialize additional repository solves, never become reported actions directly.
First-round scope is degree 3, n=1000, c=0, 5% tails, 200 contexts/repetitions,
B=999 and all requested kappa/noise comparisons. See MATH §7.24b and
`docs/synthetic_manuscript.md`; later sweeps and semi-synthetic work are deferred.
Only the 12-01 experiment chapter and experiment appendix are authorized thesis
targets for this round. Preserve the original Generali outputs and source checkout.

The weighting round completed all 200 repetitions under numerical commit
`b189dd7`; shared deliverables are `results/synthetic-manuscript-weighting/`.
`scratch/submit_synthetic_manuscript.sh` delegates to the normal manifest runner;
prepare and run on compute nodes consistently because `/home` versus
`/orcd/home/002` aliases are part of immutable source identity. The failed
login-node preparation produced no repetitions and is indexed in
`scratch/retired_experiments/synthetic_manuscript_preparation_20261202.json`.
`scratch/verify_synthetic_manuscript.py` audits saved hashes, coverage witnesses,
global gaps, quadrature and vector PDFs without fitting or selecting actions.
Display-only revisions are indexed in `synthetic_manuscript_display_20261202.json`.
`synthetic_manuscript_validation_20261202.json` inventories retained smoke,
demo, preparation and display diagnostics with their checksums.
Later MATH spelling fixes are documentation changes: restore the pinned numerical
sources for numerical replay rather than rewriting the completed contract.
The result folder retains `RESULTS.txt`, `verification.json`, `execution.json`,
Slurm accounting and thesis-figure hashes. Reporting replay uses saved arrays.

## Shared agent environment

Use `simulation_env` for all Python agent work, including tests, demos, analysis,
plotting, PDF inspection and documentation tools. Activate it in every new shell
with `source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh`
followed by `conda activate simulation_env`. Check installed packages first and
install missing reusable tools into this environment with `python -m pip install`;
do not use per-task `/tmp` package directories or silently fall back to base.
The user authorizes routine required-tool installation in this environment;
request only platform-required sandbox escalation, not repeated user permission.
Agent/development tools are separate from application runtime dependencies.

New manuscript Generali experiments use the supplied `calibration-xgb` pair
and `src/data/dataset-calibration-split.csv`, an unchanged-byte alias of
`df_raw_single_year_with_predictions_tp_split.csv`. The original revision selects
only `split=held_out`; its completed cohorts remain unchanged. The user's later
training-covariate experiment is an explicit exception described below. Preserve historical
datasets, model registries, and completed contracts. The manuscript result root
is shared `results/manuscript-generali-results/`; naive policy figures live in
`naive-optimization/`. The existing residual entry point now accepts
`--naive-optimization scratch/generali_naive_optimization.json --naive-stage
prepare|optimize|report`. Its companion adapter uses repository action-space
Stein difference, exact supplied-tree queries, and a bounded sigmoid policy.
The report only replays saved arrays. Elasticity labels mean finite-scale
acceptance sensitivity; ordinary derivatives of trees cannot rank customers.
Historical action tails remain in all metrics and histogram denominators.
The user confirmed the 4,999-context strict training-ID exclusion and exact
historical-model acceptance floor. The initial policy is the inherited 8% rule;
objective and constraint use independently seeded action-space Stein gradients,
sigma .05, m=50, and a 1,000-iteration trust-constr budget.
Experimental details belong in the sibling thesis's
`appendices/experimental-details.tex`. Keep that appendix synchronized with the
resolved experiment contract and actual solver status.
The completed naive run uses numerical commit `51461b5` and Slurm job 31242169.
Its 256-iteration endpoint is independently feasible (acceptance .8841017909
against .8837987691), with nominal profit 117.3507473 versus historical-model
116.3741748. Termination was xtol, optimality .33793: do not claim gradient
convergence or a global optimum. Later source changes only fix MATH rendering
syntax, report marker layering, and insertion of exact saved price-query points
into representative display curves; the saved numerical source snapshot remains
immutable. Preparation/marker archives are indexed by
`scratch/retired_experiments/manuscript_naive_*_20261201.json`.
For manuscript presentation, follow the original conference slideshow:
historical prices gray (`#737373`), optimized prices maroon (`#86002d`),
filled histograms and rectangular landscape figures. This is the user-confirmed
reference, not the later diagnostic deck's blue/green policy palette.
The context-average figures place profit and action distribution side by side.
Style replays must retain the original cohort, histogram denominators, policy,
numerical contracts and source snapshots; archive prior report artifacts first.
The smaller-sigma pilot uses `scratch/generali_naive_optimization_pilot.json`
with the same entry point and `--naive-stage prepare-pilot|pilot|report-pilot`.
Its results live under `naive-optimization/stein-perturbation-pilot/`.
It references the exact baseline prepared arrays and model records, uses sigma
.01/.005/.001, m=50 and 300 iterations, with unchanged seeds and acceptance floor.
An observation-only minimizer wrapper records trust-constr callback diagnostics
without extra model/gradient calls or changes to the repository solver.
The inherited xtol and barrier_tol are 1e-8; gtol remains 1e-6.
Report trust-region contraction separately from gradient convergence; baseline
radius history was not recorded. Never rewrite the original numerical contract.
The completed pilot (source b622eac; Slurm array 31249738) retained feasible
endpoints at all three scales. Sigma .01/.001 reached 300 iterations, with
profits 119.032245/119.001337 and optimalities .41845/.31344. Sigma .005
terminated on xtol at 277 iterations, profit 119.146206, acceptance .883811895,
radius 2.84e-9, optimality .15517. None met gtol; preserve these as pilot
comparisons without replacing the baseline or claiming gradient convergence.
Pilot trace readers must use Python JSON parsing: saved RNG states include
128-bit integers rejected by pandas' JSON reader. The failed collector log is
indexed in `scratch/retired_experiments/manuscript_stein_pilot_collector_20261201.json`;
the corrected report replays completed artifacts without rerunning optimization.
The pilot manifest also supports `--naive-stage policy-distributions`, replaying
the baseline and all pilot actions into `stein-perturbation-pilot/policy-distributions/`.
Both PDFs share one-percentage-point bins and axes; historical overlays retain
all logged tails in their denominator. CSVs distinguish marginal histogram/Wasserstein
comparisons from paired customer-price changes. This stage never optimizes.
`--naive-stage elasticity-distributions` reuses the same reporter with the exact
saved low/medium/high sensitivity groups (1,667/1,666/1,666 contexts), held fixed
across all perturbation scales. Outputs live in the pilot's `elasticity-distributions/`
folder: two landscape PDFs with groups as rows and scales as columns, plus group
statistics and histogram coordinates. No derivatives, models or policies are refitted.

The user explicitly authorized training-distribution covariates for a separate
optimization study, reserving calibration rows for later band calibration.
Use `scratch/generali_naive_training_covariates.json` with the existing naive
entry point and prepare/optimize/report stages. Results live in
`naive-optimization/training-covariates/`. Select 530,092 labeled train rows,
excluding the one training record sharing a held-out policy ID. Read no outcome
or OOF columns; only training covariates and logged training prices enter the
analysis. Held-out IDs are read solely for separation. Supplied models stay
fixed; whitening and the historical predicted-acceptance floor use this training
cohort. Both sigmas .05/.005 use m=50, 300 steps, and the original named seeds.
The action-interval cache evaluates every original tree split interval exactly,
casts query actions to the same float32 representation, and retains unclipped
Gaussian probes. It changes evaluation cost, not the model or repository optimizer.
Validate native/cache equality, including split boundaries and Stein trajectories.
Do not interpret cohort changes as a controlled sample-size-only experiment.
This study explicitly selects `mit_preemptable` with a 30-minute preparation
reservation. Its unstarted normal-queue submission was cancelled and archived
in `scratch/retired_experiments/manuscript_training_preparation_queue_20261202.json`.
Never overwrite a preempted numerical attempt; preserve and archive its diagnostics
before restarting with fresh copies of the original seed streams.
Legacy calibration-XGB pickles cannot use sklearn `set_params` in the current
environment because newer constructor attributes are absent. Set native booster
`nthread` and the wrapper's `n_jobs` directly; 1,000-row predictions were exactly
unchanged. The preparation failure occurred before data loading and is archived
in `scratch/retired_experiments/manuscript_training_preparation_threads_20261202.json`.
`scratch/verify_generali_training_results.py RESULTS` checks the completed study's
hashes, cohort separation, means, histogram coordinates and vector PDFs. Its
cross-cohort CSV replays earlier saved held-out policies; it never evaluates a
new policy on reserved calibration covariates.
After Slurm preempted sigma=.05 at iteration 216, the user requested only the
sigma=.005 report, then explicitly stopped its optimizer at saved iteration 283.
`scratch/plot_generali_training_single.py RESULTS`
replays that saved repository iterate into `sigma-0.005/summary/`, with seven
vector PDFs and coordinate/metric tables. `--after-job JOBID` schedules this
report through the shared Slurm helper. The immutable numerical adapter and
contracts are unchanged. Collectors 31277258 and 31271517 were cancelled.
`scratch/replay_generali_stopped_policy.py VARIANT` reconstructs only the last
saved theta into `stopped-policy/`, checks full-cohort native/cache equality,
and records user-stopped status without restarting optimization. Raw .005
diagnostics are archived with exact checksums in
`scratch/retired_experiments/manuscript_training_sigma005_user_stop_20261202.json`.
Incomplete .05 diagnostics and exact
relocation hashes are indexed in
`scratch/retired_experiments/manuscript_training_sigma005_only_20261202.json`.
Use the single-policy reporter's validation for this scoped report; the earlier
two-policy verifier intentionally requires two completed runs.
`scratch/plot_generali_naive_chapter.py VARIANT THESIS` replays the saved
held-out sigma=.01 policy into three chapter figures: combined mean-profit and
pricing distributions, representative acceptance/profit curves, and elasticity
group distributions. Outputs and provenance live in the variant's
`chapter-figures/`; exact PDF copies live in the thesis's
`figures/12-01-generali-experiments/`. No fitting or model queries occur. Label
this 4,999-row illustration separately from the planned 20,000 training-covariate
OLS/WLS comparison. The user selected the saved November 2 MLP for that later
comparison and narrowed WLS to kappa=1.5, requesting reuse without additional
representation-separation checks; do not claim those checks were performed.
Wide presentation exports were replaced by figures sized for thesis readability;
the numerical tables are byte-identical. The original exports and thesis copies
are indexed in `scratch/retired_experiments/manuscript_naive_chapter_readability_20261202.json`.

The 2026-12-01 integration stack starts with calibration/held-out support,
then weighted-bootstrap support, then interaction bases. New thesis experiments
must use full-design leverage and asymmetric transfer; the historical
trusted-subset weighting studies do not implement that specification. Prepare
a separate method-alignment change before rerunning experiments, retaining
historical contracts. The canonical checkout stays on `main` while these PRs
are reviewed. The local Design-Bench branch/worktree was removed at the user's
request; remote PR #162 remains open. Its recovery and source checksums are in
`scratch/retired_experiments/design_bench_local_20261201.json`, superseding older
instructions to retain that checkout.

The supplied held-out OLS/Stein revision is `scratch/generali_heldout_ols.json`,
using the existing residual entry point's `--heldout-ols` and explicit stage.
Its companion `scratch/generali_heldout_ols.py` retains only the 4,999 eligible
held-out rows, including 115 outside-bound logged actions. It uses supplied
models, ordinary QR OLS, bounded `WildLinearDesign.statistics(action_bounds=...)`,
asymmetric transfer and repository parameter-space Stein for both objective and
constraint Jacobians. The .08 start is infeasible; never relax the exact floor.
Numerical source snapshots and hashes are immutable after preparation. Reports
only replay stored arrays. Failed/limited solver outcomes remain reported;
interruptions require explicit archival/restart provenance. See
`docs/generali_heldout_ols.md` and MATH §7.9a. Existing defaults are unchanged.
The completed production run uses numerical commit `9ad0884` and shared
`results/glm-spline-profit-dispersion/heldout-ols-stein-20261129/`. Both endpoints
are independently feasible but terminated on xtol with large optimality measures;
the lower run even exceeds the nominal run's nominal profit. Do not describe
these as global optima or gradient-converged solutions. All 95 focused/math tests,
the synthetic demo, exact pilot-prefix replay and guarded report replay passed.
Pilot/collector-report archives are indexed by
`scratch/retired_experiments/heldout_ols_stein_20261129.json`.

The 2026-11-28 calibration-split CSV/model audit is reproduced by
`python scratch/verify_calibration_xgb.py`, with one deliverables folder at shared
`results/calibration-xgb-verification/`. See `docs/calibration_xgb_verification.md`.
The supplied pickles retain their original filenames and bytes under
`src/data/models/calibration-xgb/`; their relocation hashes are in
`scratch/retired_experiments/calibration_xgb_relocation_20261128.json`.
`dataset_metadata.py` records these analysis paths separately from the three
runtime model families. Runtime artifact `--prune` must preserve this folder.
The candidate CSV is a filtered subset, not a drop-in canonical replacement;
its unlabeled rows must not be interpreted as held out. Preserve the canonical
CSV and existing model registry. The audit checks policy/start-date keys because
policy IDs recur and one ID spans train/held-out. Inspect the recorded OOF replay
discrepancy before treating repository inference as verified training replay.

The user-requested merged-worktree cleanup started on 2026-11-15 and completed on
2026-11-18 is recorded in `scratch/retired_experiments/worktrees_20261115.json`.
The index records removal of eight worktrees and eight merged local branches,
plus the archive checks and retained-source verification. Its recovery instructions
supersede the retain-worktree notes below for the eight listed synthetic/review
checkouts. Their exact tracked sources and file checksums are archived under
shared `scratch-results/worktree-cleanup-20261115/`; their commits remain reachable
from main and archive refs. Before historical replay, restore the original
absolute source path and recorded data symlinks using the index. Do not substitute
current main sources or rewrite completed contracts. Five historical Generali
source worktrees, the unmerged Design-Bench worktree, and all result artifacts
remain in place. The unmerged `feature/generali-interaction-bands` and
`chore/cleanup-merged-worktrees-20261102` branches are also retained; this cleanup
is recorded on `chore/cleanup-merged-worktrees-20261115`. The design-weighted continuation uses `manifests/residual-design-weighted-outside-noise.json`
and `scratch/generali_residual_wild_design_weighted.json` through the existing
wild manifest and Generali basis entry points. See
`docs/design_weighted_noise_and_generali.md` and MATH 7.25. Only the moved row's
synthetic noise SD changes; the residual mean remains linear. Generali keeps
its saved affine basis, coefficient ellipsoid and asymmetric transfer, using
a representation-only median/IQR central-support rule. `WildFeatureDesign`
now accepts fixed positive weights; unit weights preserve the saved fit.
The real-data continuation evaluates saved repository policy actions without
new optimization. Do not mix its transferred widths with the symmetric
synthetic envelopes. Preserve prior sources via the completed study's snapshot
and commit `28c921d`; never rewrite historical source contracts.
The follow-up numerical implementation is pinned at `0e93150`, and both studies
completed. Its report-only synthetic axis-label fix is indexed in
`scratch/retired_experiments/design_weighted_noise_report_layout_20261119.json`;
the separate validation archive index is
`scratch/retired_experiments/design_weighted_noise_validation_20261119.json`.
Runtime source snapshots preserve the original reporting file for exact
collector replay; current plotting helpers can replay saved summary/CSV data.
The existing Generali entry point's `--render-weighted-outside SUMMARY_JSON`
adds `outside_logged_envelope_endpoints.pdf`, CSV and separate replay provenance
to the chosen report folder. It verifies saved fits and reproduces outside
logged mean widths before averaging separately transferred endpoints. These
intervals summarize outside rows relative to their predictors; they are not
individual-customer bands or confidence intervals for a population mean. The
trusted-region mask stays fixed across tau values. No fitting or optimization
occurs and completed numerical contracts remain unchanged.

PR #195 is merged;
new implementation work starts from main.

PR #195 review fixes were developed in `worktrees/pr-synthetic-residual-review`
on `feature/synthetic-envelope-dataset0`. The original dataset-zero source at
`worktrees/feature-synthetic-envelope-dataset0` is archived at `ff1947e`;
restore its exact files and path for saved report provenance. Polynomial bands reject
empty context matrices. Interaction indices accept NumPy integer scalars and
normalize them to Python integers, while rejecting booleans and floating indices.
Numerical band-query failures preserve fitted/bootstrap arrays and prediction
diagnostics but store null coverage events with `unavailable_numerical_evaluation`.
They do not count as coverage failures or successes. Headline query failures
produce a policy JSON with `status: unavailable` and its input-array provenance;
other models/repetitions continue. Collectors return `report-unavailable.json`
instead of a complete comparison if any headline policy is unavailable or a
report query fails. Never manufacture fallback policies, clamp invalid norms,
or rewrite historical completed contracts to use this revision.
Review items 1, 4 and 7 are covered by regression tests. The focused validation
has 202 passing tests (201 in the broader run, plus the repaired math-rendering
check); the synthetic `main.py --launch local` smoke also passed. Generated API
docs were refreshed. Completed experiment outputs and pinned sources are unchanged.

Dataset-zero envelope reports are replayed by
`scratch/replay_synthetic_dataset0_envelopes.py <project> ...`, using
`polynomial_reporting.write_context_envelope_report` with each contract's
original numerical imports. Active rendering is in
`feature-synthetic-envelope-dataset0`; preserve the prior source worktrees.
Each project retains `envelope_width_dataset_0.pdf`, CSV, NPZ and JSON alongside
its existing reports. The plotted tilde-f is the corrected predictor f-hat+g-hat;
the band averages the separately transferred endpoints at every fixed action.
Use all 300 saved contexts for polynomial/interaction studies and the original
150 calibration contexts for nonlinear studies. No refitting, integration or
optimization occurs. Width curves match the existing saved coordinates; their
legends now contain model names only. Historical width PDFs and summaries are
archived with checksums under shared `scratch-results/synthetic-envelope-dataset0-20261105/`,
indexed by `scratch/retired_experiments/synthetic_envelope_dataset0_20261105.json`.
Historical reports referencing an old summary hash resolve through this index;
their source contracts are not rewritten. See the polynomial guide for replay.

Saved metric comparisons for quartic, interaction and nonlinear residuals live
in shared `synthetic-polynomial-residual-degree4/metric-comparison/`. The existing
`polynomial_reporting.write_metric_comparison` reads verified summaries and
repository policy artifacts without fitting, integration or optimization.
Each PDF has four aligned horizontal R2/radius/regret/coverage panels, with the
same model rows, exact value labels and desired-direction arrows. Coverage is a
separate percentage axis over 100 repetitions, labelled finite-grid for nonlinear;
the other three metrics use the fixed first noise realization.
The original scatter PDFs/source/provenance are archived via
`scratch/retired_experiments/synthetic_residual_metric_scatter_20261103.json`.
The superseded three-panel bars are archived via
`scratch/retired_experiments/synthetic_residual_three_metric_bars_20261103.json`.
Mean radius is half
the transferred asymmetric full width, not the auxiliary half-width. Keep all
R2/radius/regret on headline repetition 0. Nonlinear selects only width 2 (the best
mean held-out noisy R2 over 100 repetitions) beside both polynomial controls;
the displayed R2 remains noiseless/full-Gaussian. Its 150 contexts differ from
the other studies' 300. Replay from saved request.json; source snapshots,
coordinate CSV and hashes are in the report folder. See the polynomial guide.
Active reporting code is in `feature-synthetic-residual-tradeoffs`; earlier
source worktrees and completed summaries remain unchanged.

Preserve `feature-synthetic-mlp-capacity` as the numerical source for its
completed capacity comparison (runtime commit 1d65f7f). Active follow-up code
continues in `feature-synthetic-mlp-capacity-replay`. A console-only correction
prints unavailable coverage events safely; the original runner saved complete
repetition artifacts before its logging error, so cached task replay completes
without refitting. Historical contracts and saved source snapshots stay intact.
The capacity study completed all 100 repetitions. Width-32/10000 has nine
unavailable bands (coverage 88/91 available); smaller widths 2/4/8/16 cover
0/0/0/4 of 100. Noisy held-out mean R2 for widths 2/4/8/16 is
0.237/-0.085/-1.475/-1.882, versus -1.636/-1.906 for width-32 at 1000/10000.
Keep headline full-Gaussian R2 distinct from these means. All 600 heads and
100 long-run trajectory prefixes were verified. Six vector PDFs/eight pages,
141 tests and the synthetic demo passed. One width-8 policy start was abnormal;
90/150 selected actions come from converged starts, flagged on the regret PDF.
Its status-only rendering preserves all other PDFs and numeric results, with
separate reporting source provenance. See the capacity guide and the final
`scratch/retired_experiments/synthetic_mlp_capacity_validation_20261103.json` index.

The nonlinear MLP capacity continuation lives in the dedicated worktree
`feature-synthetic-mlp-capacity`; preserve the original extensions worktree.
Use `manifests/synthetic-polynomial-residual-nonlinear-capacity.json` with
the original nonlinear result folder as `--runs-root`, producing its named
`capacity-comparison/` child. Widths 2/4/8/16/32 use 10000 steps; retain the
width-32 1000-step control and both polynomial controls. Never choose an
iterate or fit the original head on calibration responses. All configurations
are reported; calibration rows are reused for comparison, not a fresh test set.
`structured_residual.observed_pair_metrics` defines separate noisy/noiseless
training/calibration R2/RMSE. The existing unprefixed R2 remains full-Gaussian.
`structured_reporting` paginates recovery above three models and adds the
optional fitting diagnostics PDF/CSV. `mlp_head` records final solver gradients
and objective decrease. See MATH 7.23 and `docs/synthetic_mlp_capacity.md`.

Interaction/nonlinear synthetic continuations remain in `polynomial_residual`
mode, using the `models` list and `fit_protocol` in the matching manifests.
`polynomial.py` now supports action-power interactions while preserving additive
defaults. `mlp_head.py` owns two-layer SiLU fitting and frozen-head calibration;
`structured_residual.py` owns explicit bumps, split/query restoration and finite
grids; `structured_reporting.py` replays five PDFs. See MATH 7.23 and
`docs/synthetic_residual_extensions.md` for the complete implementation contract.
Nonlinear models train on rows 0:150, calibrate on 150:300, and evaluate the
calibration contexts. Never fit a replacement head on the original calibration
responses. The MLP hidden layers AND training head remain fixed; only bootstrap
head copies change. This protocol is empirically assessed, not asserted to be
the same-sample OLS confidence theorem. Input scaling uses training rows only.
Whole-line interaction coverage checks exact polynomial fibers; nonlinear
coverage is explicitly a 401-point grid with a 1601-point refinement. Keep
nonlinear policy global gaps unknown; use repository solvers for all endpoints.
Preserve previous polynomial worktrees and results. The extensions use a new
dedicated worktree `feature-synthetic-residual-extensions`.
Both extensions completed 100/100 repetitions with B=1999. Interaction coverage
for q=0/1/2 is 0/50/100; nonlinear coverage for q=0/q=2/MLP is 2/98/98 on both
the 401- and 1601-point grids. Every MLP training fit reached the 1000-step cap;
the headline MLP R2 is -6.643 and mean full width is 10.539. Preserve these
diagnostics rather than presenting high coverage as accurate residual learning.
All 18 policy starts converged. Interaction global-gap certificates pass for
297/267/272 of 300 selected actions; nonlinear global gaps remain unknown.
The 136 distinct focused/neighboring tests, synthetic main.py demo, paired draws,
unchanged original heads, ten vector PDFs and prior-artifact checks all passed.
Runtime sources are pinned to e3db738; reports retain their own source snapshots.
Pilot/demo provenance is indexed by
`scratch/retired_experiments/synthetic_residual_extensions_validation_20261103.json`;
the inherited-output index is `scratch/synthetic_residual_extensions_inheritance.json`.

The full synthetic polynomial comparison adds degree-1, degree-2 and degree-6
manifests beside the original degree-4 manifest. Run them through the same
polynomial-residual launcher with all six phi degrees and the unchanged paired
design, noise, multiplier and optimizer seeds. Each has its own shared
`synthetic-polynomial-residual-degree{d}` result folder with five PDFs.
Preserve the original quartic worktree at 615c053 and its completed outputs;
the continuation lives in `feature-synthetic-polynomial-sweep`.
The inheritance index is `scratch/synthetic_polynomial_sweep_inheritance.json`.
All-real coverage is necessarily zero for k<d; k>=d is representable but still
subject to sampling/bootstrap error. See MATH 7.22 and the study guide.
The continuation completed 300/300 tasks, with all 54 starts converged and all
5,400 selected actions globally certified at gap tolerance 1e-4. Coverage is
zero below the residual degree and 97–100/100 when represented. Numerical
contracts are pinned at d82744e; observations/multipliers exactly match g4 in
every repetition. All 15 new PDFs retain the established design and the
single-panel figure 05. Preparation-only contracts are archived through
`scratch/retired_experiments/synthetic_polynomial_sweep_preflight_20261103.json`.

The synthetic quartic residual comparison uses the existing wild-envelope
manifest kind with `study_mode: polynomial_residual`, configured by
`manifests/synthetic-polynomial-residual-degree4.json`. Its reusable mathematics,
orchestration, and reporting are `envelopes/polynomial.py`,
`polynomial_study.py`, and `polynomial_reporting.py`. Keep the residual fixed
while varying phi degree 1–6, use asymmetric radii, and keep all-real coverage
distinct from finite display windows. The GP is the exact finite restriction
of the specified squared-exponential kernel, not the historical Fourier profile.
All policy endpoints come from the repository optimizer. See MATH section 7.22
and `docs/synthetic_polynomial_residual.md`. Complete contracts are immutable;
collector replay verifies saved input/source hashes and never refits/optimizes.
The initial quartic study completed 100/100 repetitions. Production uses the
repository L-BFGS-B step rule with Stein smoothing 0.001; all 18 starts converged
and all 1,800 selected actions passed global-gap certificates at 1e-4. Numerical
sources are pinned to f5b7781 and copied into the result folder; later MATH
formatting is documentation-only. Pilot/demo archives are indexed by the two
`scratch/retired_experiments/synthetic_polynomial_*_20261103.json` records.
Regret is now evaluated directly as the mean true objective at the saved truth
reference minus its value at the selected policy; the CSV saves both J values.
`polynomial_reporting.update_regret_report` replays only that PDF/table, retaining
the other three figures and all fitted/optimizer artifacts. Its initial report
is indexed by `synthetic_polynomial_regret_report_20261103.json` in the same archive directory.
`polynomial_reporting.write_observation_report` adds the requested fifth PDF,
aligning original observations to the mean context using the true additive
context terms and coloring points by their saved noise SD. The requested
single-panel view retains only truth, surrogate and observations. Preserve the
original sigma(x_i,a_i); do not resample/interpolate the GP at the mean context.
Its sidecar records the Gaussian-weighted phi_1 MSE split inside/outside the
three-SD display window. The original four plots and numerical state stay
unchanged; the full collector includes all five PDFs.

The action-power continuation uses `scratch/generali_residual_wild_action_powers.json`
through the same `--fit-wild-bases` entry point. It keeps contexts additive and
uses original-action powers `[1,2]` and `[1,2,4]`; do not center action before
forming its fourth power or silently add cubic/context interactions. Its six
fits/policies use the trimmed study's exact rows, paired draws and solver setup.
Results are in shared `glm-spline-profit-dispersion/action-power-basis-study/`.
`scratch/generali_action_power_reporting.py` replays saved bands and repository
policies into full-context widths and paired policy-centering diagnostics.
Keep mean residual half-width distinct from transferred envelope full width,
and compare policy distances on the same rows to calibration mean and median.
Reporting never fits or optimizes. Preserve source/hash contracts and retain
the inherited-source index in the pinned original worktree's
`scratch/generali_action_powers_inheritance.json`.
See MATH section 7.21 for action powers and section 7.20 for the underlying
frozen-feature ellipsoid, plus the existing study documentation.
All six tasks completed and converged. Preserve the original source worktree
`feature-generali-action-powers` pinned at df19ad5 and the report-source checkout
`feature-generali-action-powers-replay` detached at 56b40f4. Both remain at their
original paths after PR #194 merged; current development uses the canonical
checkout. Report replay must read width CSVs with
round-trip floating precision, since merged action grids contain distinct nearby
coordinates. Numerical cache provenance stays attached to the original verified
query source; the active rendering source is recorded separately. The first
report and completed bootstrap checkpoints are archived via
`scratch/retired_experiments/generali_action_power_outputs_20261028.json`.

The interaction comparison uses the existing `--fit-wild-bases` entry point
with `scratch/generali_residual_wild_basis_interactions.json`. Its `fit_only`
mode fits/calibrates bands without policy optimization; `--collect` compares
the three interaction bases against checksummed MLP curves from
`mlp-action-diagnostics` via `generali_slide_report.run_interaction_comparison`.
Current deliverables are in the separate `action-interaction-basis-study`
revision of the same family. Preserve all 11 customer/action products, raw
action powers, original split and full-length multiplier coordinates. MATH
7.20 specifies the 24/25/26-column spaces; no MLP training occurs in this mode.

The Generali residual-basis follow-up uses the existing diagnostic entry point's
`--fit-wild-bases scratch/generali_residual_wild_basis_study.json` mode and
`scratch/generali_residual_basis_study.py` adapter. Its reusable
`experiments.envelopes.feature_wild` module calibrates coefficient-ellipsoid
bands conditional on frozen features. Preserve the approved 40/40/20 customer
split, paired original multiplier seeds, fixed 20k policy cohort and full-row
evaluation. See `docs/generali_residual_basis_study.md` for the representation,
runtime and validation contract. Do not mix its affine control with the original
full-data/action-supremum baseline. Completed task contracts are immutable;
interrupted bootstrap batches and repository-solver iterates are resumable.
Wall-time stops keep solver NPZ checkpoints and `*.interrupted.json` diagnostics,
then raise before finalizing the MLP fit or policy/task summary. Only solver
termination (including an iteration cap) produces replayable final solver JSON.
The frozen-feature derivation and exact derivatives are in MATH section 7.20.
The completed eight-task study lives under shared results at
`glm-spline-profit-dispersion/residual-basis-study/`. All policy solves converged;
both MLP representation fits exhausted 1,000 iterations. Completed intermediate
bootstrap checkpoints are archived via
`scratch/retired_experiments/generali_residual_basis_checkpoints_20261027.json`;
the full band/policy/network states and original contracts remain current.
The follow-up audit found source rows 356127, 276076 and 521036 have
`X_vehicle_age=-7975`; polynomial extrapolation on these records dominates the
cubic population means. Preserve historical artifacts and resolve the encoding
explicitly before any cleaned-data revision. Residual holdout RMSE is not true
beta error or a certificate of uniform accuracy at new policy actions.

The ten-record sensitivity revision is configured by
`scratch/generali_residual_wild_basis_study_trimmed.json`; its immutable selection
and original artifact hashes are in `scratch/generali_residual_basis_flagged_rows.json`.
Use original split memberships and full-length bootstrap coordinates before
filtering. None of these exclusions intersects beta fitting or the saved 20k
policy cohort. Preserve the original source worktree as well as its artifacts;
its contracts include absolute source paths. See the same study guide.
The exclusion revision completed 8/8 tasks in
`glm-spline-profit-dispersion/residual-basis-study-trimmed/`; all policies
converged, while both MLP fits reached 1,000 steps. The saved comparison and
validation separate exclusion-only replay from refitting. Completed bootstrap
checkpoints are archived in the matching `-checkpoints` directory, indexed by
`scratch/retired_experiments/generali_residual_basis_trimmed_checkpoints_20261027.json`.
Do not replace the retained comparison variants or change their source contracts.

Project context: simulation and optimization repo. Users should be able to specify an experiment config and compare how different gradient methods perform across different objectives and policy types. Primary entry point is `main.py`.

The design-weighted one-point comparison is a `design_weighted` study mode of
the existing `wild_bootstrap_envelopes` family, configured by
`manifests/residual-design-weighted.json`. Reusable optional WLS geometry lives
in `envelopes/wild.py`; `design_weighted_study.py` verifies historical input and
draw hashes and owns checkpoints/collection, while `design_weighted_companion.py`
owns repository policy solves and convex gap certificates. Results live in
`residual-heteroskedastic-leverage-fixed-noise/design-weighted-ols/` under the
shared results root. All 299 unchanged rows have weight one; only moved row zero
is downweighted. Tau comes from central design leverage and never from responses.
Assume linearity of g=f-fhat, not f. Both methods use symmetric residual transfer;
do not compare these widths/coverage directly with the old asymmetric transfer.
The labeled quadratic companion changes f and fhat together, leaving g and noise
unchanged. Its common-reference widths average all repetitions; own-policy
diagnostics use repetition zero. Every action comes from repository solvers.
Nonsmooth solver status and the independent strong-convexity gap certificate are
separate diagnostics; retain unsuccessful scalar refinement records even when
their endpoints pass the certificate. See `docs/design_weighted_leverage.md`.

## Core Working Rules

- **Mandatory repository optimizer use for every reported optimum.** Scripts,
  notebooks, scratch drivers, and ad-hoc analyses that compute, mark, compare,
  or report an optimum, optimizer action, or optimizer shift must invoke the
  optimizer setup in `src/optimization/` (or replay an exact saved output from
  that setup with artifact provenance). Plotting/evaluation grids may render an
  objective, but must never select the reported solution with `argmin`,
  `argmax`, sorting, or an equivalent grid scan. Do not silently substitute a
  direct SciPy optimizer, a hand-written optimization loop, or an analytical
  extremum for the repository optimizer.
- **Any exception requires advance, top-level disclosure and approval.** If an
  agent believes the repository optimizer is broken, unsuitable, or impossible
  to use for the requested analysis, the agent must state that prominently at
  the top of its user-facing response *before* implementing or running the
  alternative, explain the concrete issue and proposed deviation, and wait for
  explicit user approval. Record any approved exception in the generated
  experiment documentation. Never bury this disclosure in logs, code comments,
  or an end-of-task summary.
- Prefer small, focused changes with clear doc updates. Prior to making code changes, think about whether the code addition is necessary and if it keeps a clean, intuitive repo structure for the public api. 
- A requested change normally extends the existing experiment family. Keep its
  canonical family name and configuration entry point; express changed settings
  as parameters, sweep axes, or identifiable run revisions. Do not create another
  family, driver, or top-level result project for each adjustment. Preserve saved
  runs and their original contracts; never overwrite incompatible completed runs
  to keep a name stable. See `docs/experiment_workflow.md`.
- Keep simulation logic deterministic when a seed is set.
- When adding any new stochastic or nondeterministic process (sampling, splits,
  initialization, mini-batching, perturbations, randomized package calls, or
  parallelism), ask whether it needs its own seed stream in the experiment seed
  setup before implementation. Do not silently reuse an unrelated seed; document
  which seed controls the process.
- Include short comments or specs for functions when helpful.
- Prefer vectorized or cached computations when they preserve existing logic.
- Save every newly generated plot or figure as PDF, not PNG. Apply this to new
  runs and regenerated outputs; do not migrate artifacts from previously
  completed experiments unless the user explicitly requests it.
- Do not rely on prior chat context as the source of truth; repo context may be stale across terminals, worktrees, or later sessions.
- Before implementing a stochastic objective indexed by a finite or continuous
  domain, explicitly document and confirm: the index domain; dependence or
  covariance across inputs; the exact off-grid evaluation rule; whether any
  plotted line is interpolation or visualization only; optimizer query and
  boundary behavior; the global-reference method and certification tolerance;
  the domain covered by the confidence statement and its calibration proof;
  and which sweep axes reuse the same random draw and seed streams. Put these
  representation decisions in the plan and generated experiment documentation.
  Never describe connected finite samples as a continuous random function.

## Logical Rules

- Prefer optimized math operations from online packages instead of implementing from scratch (for gradient descent methods, objective definitions, etc ...)

## Natural-language experiment requests

- Treat natural-language requests as configuration of the existing experiment
  scaffolding. Inspect the relevant family manifest, registered preset, setup
  documentation, and saved artifacts before choosing an implementation. Prefer
  existing manifest/configuration overrides and report recipes; a request to run
  or change an experiment is not, by itself, a request to write a new driver,
  module, manifest kind, or natural-language parser.
- Resolve whether the request is optimization only, band construction only,
  optimization of a band-derived objective, or band evaluation of an existing
  optimized policy. Replotting or evaluating saved outputs must not silently
  trigger fitting, resampling, or optimization.
- Ask concise, grouped questions when consequential choices cannot be inferred
  from the prompt or the identified setup: synthetic versus Generali setting;
  function/predictor, data/cohort and response; objective target and sign;
  policy, action domain and constraints; first-order/zeroth-order estimator and
  solver, initialization and budget; band method/variant, confidence domain and
  level; seed pairing/repetitions; and launch resources or requested outputs.
  Ask only about unresolved choices relevant to this request. Inherit established
  choices when the user clearly refers to an existing setup, identify their
  source, and do not ask again about choices already specified or approved.
- Preserve uncertainty: distinguish explicit choices, inherited settings,
  reasonable assumptions, and unresolved scientific questions. Do not replace
  an unknown setting, optimizer, calibration assumption, or truth reference with
  an arbitrary default. Continue independent inspection/configuration work, but
  wait for answers before launching work that depends on a consequential unknown.
- Before launch, briefly state the resolved setting, target, optimizer/band,
  seeds, output location, and inherited assumptions. Record executable choices
  in the manifest and resolved run metadata, with explanations in the family's
  setup documentation. This summary is not an extra approval gate when the
  request and existing setup already determine the run.
- Reuse existing seed ownership and exact paired draws. Apply the Core Working
  Rules above before adding a stochastic process or changing its representation.
  Keep model-based quantities, empirical coverage, analytical guarantees, and
  descriptive support metrics distinct; preserve unknown/failed outcomes.
- If the scaffolding cannot express the request, identify the specific missing
  capability and propose the smallest reusable extension before writing runtime
  code. Label proposed interfaces as unsupported until implemented. Keep changes
  in the same experiment family and preserve incompatible completed runs.
- Retirement means movement to tracked `scratch/` (study code, manifests and
  study-only material) and shared `scratch-results/` (outputs), with relocation
  records. Keep reusable mathematics and active studies in `src/`; do not delete
  studies or equate archiving Generali results with retiring its data/workflow.

## Pull Request Reviews

- When asked to review a pull request, read `REVIEW.md` first and follow its
  architecture, workflow, docs, interface, and output-format checklist.

## Skills

- `~/skills/research-report/SKILL.md`: shared post-run/post-sweep analysis skill —
  summarize results from existing `summary.json`/CSV outputs, suggest
  pareto/sweep-axis diagnostic plots, and (when prompted) write reports to
  `results/agent-reports/`. Use it after a feature lands or a sweep finishes.

## Session Workflow

### Start of Session
Before editing code:

1. Read `AGENTS.md`.
2. Read `README.md`.
3. Inspect the relevant entry points and neighboring files.
4. Check recent tests related to the feature area.
5. Confirm the current branch and task scope.
6. **Check out a new branch before making any changes.** Never commit directly
   to `main`. Use a descriptive branch name (e.g., `feature/add-pca-tests`,
   `fix/armijo-edge-case`, `refactor/test-reorg`).
7. If working in a parallel terminal or worktree, assume other branches may have changed the repo recently and re-check branch state.
8. If repo structure or behavior appears inconsistent with `README.md` or `AGENTS.md`, update docs as part of the task.

### Worktree Workflow

- Treat `/home/anakhag/projects/generali-pricing/generali-pricing-simulation`
  as the canonical/main checkout for this repo.
- For large feature additions or parallel feature work, create a dedicated git
  worktree before editing so multiple branches can be developed independently.
  Small documentation edits, tiny fixes, or follow-ups on an already appropriate
  feature branch do not require a new worktree.
- Keep feature worktrees outside the canonical checkout under the parent-level
  convention
  `/home/anakhag/projects/generali-pricing/worktrees/<branch-slug>`.
  Do not create nested worktrees inside the repo checkout or under an extra
  `worktrees/generali-pricing-simulation/` directory.
- Create the parent worktree directory only when a feature worktree is actually
  needed. From the canonical checkout, use a filesystem-safe slug that mirrors
  the branch name, for example:

```bash
mkdir -p ../worktrees
git worktree add ../worktrees/feature-policy-grid -b feature/policy-grid
```

- If the branch already exists, omit `-b` and pass the existing branch name.
- After entering a worktree, re-read `AGENTS.md`, confirm the branch/status, and
  assume other worktrees may have changed the repo recently.
- When cleaning completed worktrees, verify their commits are reachable from a
  retained ref, inspect tracked/untracked/ignored files, check local processes
  and queued/running jobs, and record the exact path, commit and data symlinks
  before removal. Preserve unique artifacts first. Saved absolute source paths
  may require recreating the checkout at its original path for replay; use the
  recovery index rather than rewriting saved contracts. Keep active/unmerged
  worktrees. The 2026-10-23 cleanup is recorded in
  `scratch/retired_experiments/worktrees_20261023.json`.
  The 2026-10-28 follow-up is indexed in
  `scratch/retired_experiments/worktrees_20261028.json`; it preserves original
  pre-rebase histories under local `refs/archive/worktree-cleanup-20261028/`.
  The two dirty residual-basis source worktrees remain required by saved
  contracts even though their implementation PRs have merged.
  The 2026-11-02 cleanup is indexed in
  `scratch/retired_experiments/worktrees_20261102.json`: the two PR #193/#194
  integration worktrees and eight merged/superseded branch names were removed.
  Five exact-source checkouts remain detached at their original paths: both
  residual-basis sources, the action-power source and reporter, and the slide
  source. Local `refs/archive/worktree-cleanup-20261102/` preserve branch tips
  and exact snapshots of dirty source files. Keep Design-Bench and the unmerged
  interaction-bands branch. No experiment outputs or source contracts changed.
- Gitignored data artifacts (`src/data/dataset.csv` and `src/data/models/`)
  exist only in the canonical checkout, so real-data tests fail in a fresh
  worktree until they are symlinked in:

```bash
ln -sfn <canonical>/src/data/models <worktree>/src/data/models
ln -sf <canonical>/src/data/dataset.csv <worktree>/src/data/dataset.csv
```

### End of Session
Before finishing a build session:

1. Run relevant tests.
2. Run the demo if runtime behavior changed.
3. Update `README.md` if behavior, structure, configuration, or usage changed.
4. Update `AGENTS.md` if organization or workflow knowledge changed.
5. Leave a concise summary so another agent can continue from the branch without chat context.

### Experiment output cleanup

- Keep one clearly named current deliverables folder per analysis, with
  descriptive PDF names. Do not leave numbered retry directories, interrupted
  attempts or redundant figure revisions beside the current result.
- Before handoff, verify no live work or unique artifacts would be lost; remove
  empty attempts and archive useful superseded/interrupted outputs under shared
  `scratch-results/`. Preserve requested scientific comparisons as named variants.
- Record old/new paths and checksums in `scratch/retired_experiments/`, preserve
  completed file contents/provenance, and update active configs and documentation.
  Keep required calibration/model inputs available and verify replay references.
  Routine cleanup of the agent's own redundant attempts is already authorized.

Opening or pushing a PR is a review handoff. Leave it open unless the user
explicitly asks to merge that PR; permission to implement, commit, or push does
not authorize merging.

## Modes

### Plan Mode
- Do not edit code.
- In plan mode, classify whether a task is `worktree-required` before editing.
  Use an external worktree for changes that add a new reusable `src/` module or span infrastructure areas such as seeding, config, runner behavior, package exports, or generated docs; a feature branch in the canonical checkout is not sufficient for those tasks.
- Propose implementation approach, file targets, and unit-test structure.
- Ask whether the proposed test structure is appropriate before implementing tests.
- For non-trivial changes, ask whether the user wants incremental commits during
  implementation. If the user approves, make small logical commits as work
  lands during build mode; otherwise leave changes uncommitted.
- Call out any expected `README.md` or `AGENTS.md` updates.
- For any feature that integrates with core pipeline logic, write a checklist
  plan before build mode. The plan must cover user-facing goals, implementation
  questions, integration points, the lowest-code viable design, public API/docs
  exposure, test strategy, seed/determinism implications, data/model/reporting
  effects, and migration or compatibility concerns.
- Reread core feature plans through a system-design lens before implementation:
  verify that responsibilities stay in the right modules, abstractions are not
  added prematurely, public surfaces are intentional, and the change does not
  bypass existing extension points.
- For large feature changes or code additions, scan for dead code that the new
  design would replace. In plan mode, suggest specific removals and explain why;
  only remove dead code in build mode after the user approves the removal.

### Build Mode
- Make focused code changes.
- Keep docs in sync with implementation.
- Run validation commands after changes.
- Prepare a concise handoff summary suitable for a commit, PR, or later session.
- **Incremental commits for non-trivial changes.** When a change is larger than
  a few lines, check out a dedicated branch (if not already on one) and commit
  incrementally as logically distinct pieces of work land, rather than
  batching everything into a single end-of-session commit.
  - Prefer small, readable commits with short commit messages.
  - Group files into a commit only when they belong to the same logical change;
    if a change naturally splits by file or small file group, commit that way
    instead of batching unrelated edits together.
  - If the change is testable by the agent (unit tests, deterministic
    behavior, no manual UI/data inspection required), confirm with the user
    whether to open a PR once tests pass.
  - If the change likely needs manual testing by the user (runtime behavior,
    plots, real-data artifacts, W&B output), just commit to the branch and
    let the user drive the PR after their manual verification.

### Math Changes

When modifying or adding code that implements a mathematical formula:

1. **Identify the formula.** Find the corresponding entry in `MATH.md`. If none
   exists, add one before proceeding.
2. **Cross-reference.** Verify the implementation matches the `MATH.md` formula
   line-by-line. Pay attention to signs, index ranges, and normalization
   constants.
3. **Derive or verify.** For gradient changes, derive the gradient by hand from
   the value formula (or confirm it matches a textbook/paper reference). For
   estimator changes, confirm convergence properties (e.g., unbiasedness) hold.
4. **Suggest verification tests.** Propose 2–3 small tests the user can run to
   confirm correctness. Examples:
   - "Gradient should be zero at the known optimum u*."
   - "Finite-difference gradient should match analytical within 1e-5."
   - "Estimator variance should decrease as n_grad_samples increases."
   - "Transformed data should have identity covariance."
5. **Update MATH.md.** If the formula changed, update the `MATH.md` entry and
   the source docstring in the same commit.

## Source of Truth

The 2026-11-02 branch audit and suggested integration sequence are in
`docs/branch_merge_20261102.md`. PR #193 (reporting) and PR #194 (action powers)
merged in that order; Design-Bench remains deferred. Preserve the detached source
worktrees listed in the cleanup index above. Action-power integration retained
the newer interrupted-solver behavior and excluded duplicated history.
The residual driver's `--slide-report ... --mlp-heldout-residuals` view replays
the latest trimmed spline/XGBoost MLP into one test-residual scatter at shared
`glm-spline-profit-dispersion/mlp-heldout-residuals/`. Its x-axis is saved
beta-transpose-phi (17 coordinates including intercept), not one hidden feature.
Keep all 142,997 retained original holdout rows and verify customer disjointness
from both residual-learning pools. Preserve source/input hashes and exact
coordinates; never refit on test responses or call this a linearity certificate.
The ten-record post-selection and unknown base-predictor training memberships
still qualify the holdout claim. See the residual-basis study guide.

The existing residual driver's `--slide-report ... --mlp-actions` mode replays
the trimmed spline/XGBoost MLP-band policy and the original GLM sensitivity
tertiles. Its current report is shared `glm-spline-profit-dispersion/mlp-action-diagnostics/`.
Historical and recommended actions use identical retained rows; histograms keep
all group rows in the density denominator and disclose out-of-window tails.
Fixed action queries are diagnostics, never new optimizer outputs. The MLP is
the frozen residual representation; the action rule is sigmoid-linear.
`--slide-report ... --mlp-lower-bands` adds matched mean lower-profit curves
and the four saved action distributions to that same report folder, with
separate `lower_band_provenance.json`. It also scores all four bands at the
same personalized MLP actions. Replay original exact action-power queries and
load their preserved representation source for personalized evaluations;
do not replace them with the original full-data affine band. The common-action
prediction mean subtracts the ten excluded rows from the saved full-row sum.
`--mlp-norm-bands` reuses that report's exact matched band loader, selecting the
stable minimum/median/maximum norm among the 715,013 retained rows. Norm means
the saved 11 GLM-whitened numeric coordinates, excluding action; do not replace
it with raw-unit or learned-feature norms. Current representatives are source
rows 52581, 588464 and 294556. Separate `customer_norm_provenance.json` protects
this extension. Width is customer-dependent: the MLP width rises from .1 to .2
for the minimum-norm row, falls for the median, and is almost constant for the
maximum. Distinguish fitted residual shift from coefficient-band width. Logged
holdout residual error and wider bands are not counterfactual coverage evidence.

The 2026-10-22 merge-first cleanup inventory is in
`docs/local_work_cleanup_20261022.md`. It records the consolidated branches,
historical t3 attempts, and the Generali artifact inventory. Both archival
passes are indexed in `scratch/retired_experiments/relocations.json` and
`relocations_followup_20261022.json` in that same directory; recovery notes are in
`scratch/retired_experiments/README.md`. The downstream module
responsibilities and stable-family convention are in `docs/experiment_workflow.md`.

When behavior and documentation disagree, use this priority:

1. Current implementation in the relevant source module
2. Tests
3. `MATH.md`
4. `README.md`
5. `AGENTS.md`

If lower-priority docs are stale, update them in the same task.

## Code Organization

- `scratch/plot_generali_profit_residuals.py` evaluates descriptive historical
  profit residuals for GLM and exact spline/XGBoost on all common eligible rows.
  Its fresh run revisions live under shared `results/glm-spline-profit-dispersion/`.
  It verifies the full spline cache hashes/IDs and direct-model parity, retains
  every historical action and residual, and supports checksummed `--replay`
  without model evaluation. Never use the 200-customer spline artifact's raw
  XGBoost fallback for this full-population comparison. See MATH section 6.
  For compact vector rendering use `--action-renderer density`; central views use
  `--central-fraction .95` and optionally `--trim-actions`. The latter intersects
  marginal quantile selections, so report actual retained counts from
  `plot_selection.json`; `plot_rows.npz` records displayed source IDs. Full
  residual arrays and numerical summaries remain unchanged in these replays.
  After the 2026-10-26 user-requested cleanup, the active family contains only
  `residuals-20261026/` (full-data density) and `central95/` (residual-only
  central density). Superseded renders are under shared
  `scratch-results/glm-spline-profit-dispersion/rendering-trials-20261026/`.
  The tracked `scratch/retired_experiments/generali_residual_outputs_20261026.json`
  maps old absolute paths without rewriting saved provenance.
  The user subsequently requested a smaller action PDF at the original path.
  Its complete scatter report is preserved at
  `rendering-trials-20261026/residuals-20261026-original-scatter/` in that archive;
  `scratch/retired_experiments/generali_residual_compact_20261026.json` records
  the authorized PDF replacement and provenance revision. All data rows remain.
  `--explore --replay <saved-report>` adds `customer-exploration-20261026/` in
  the same family. It reuses the wild-report `_slice_indices` helper on saved
  GLM-whitened numeric features for smallest/median/largest norms, then plots
  both frozen predictors with one observed point per customer. Never draw an
  observed profit/residual curve across unlogged actions. The Q-Q and action-bin
  diagnostics describe pooled residuals, with an explicitly labeled action
  zoom; percentile ribbons are not confidence bands. No basis is fitted.
  `--split-churn --replay <saved-report>` writes `churn-split-20261026/` with
  full/central-95% histograms by true `is_churn`, validated against dataset rows.
  Cuts are within each group/model; densities integrate to one per displayed
  subset. Full-group summaries remain untrimmed. This outcome split is diagnostic,
  not a phi covariate or a claim of individual-outcome bootstrap coverage.
  `--fit-wild-linear scratch/generali_residual_wild_linear.json` explicitly enables
  residual fitting/bootstrap from saved residuals. Its companion
  `scratch/generali_residual_wild.py` orchestrates existing `WildLinearDesign`
  mathematics, not another driver or family. The baseline uses 11 saved whitened
  numeric features plus intercept/action, customer-ID-disjoint 80/20 validation,
  then a full-data refit and 1,999 paired row-wise Rademacher draws at delta=.05.
  Separate split/method streams and per-draw seeds preserve batching and future
  basis pairing. Outputs live in `wild-linear-20261026/` in the same family.
  Report unknown real-data mean-function coverage, high leverage and repeated-ID
  dependence limitations; no optimization or individual prediction intervals.
  `--render-wild <saved-run> --output-dir <fresh-directory>` only replays exact
  saved endpoints. Fitted/bootstrap state remains in `wild-linear-20261026/`;
  its superseded band PDFs are archived through
  `scratch/retired_experiments/generali_wild_outputs_20261026.json`.
  `--optimize-wild scratch/generali_wild_policy.json` replays that fit into
  `wild-policy/`. The companion `scratch/generali_wild_policy.py`
  averages actual endpoints across all contexts for plots, but optimizes their
  personalized evaluations through `BandObjective` and the repository first-order
  trust-constr solver. Reuse the presentation's saved 20k cohort, policy-side
  preprocessing, [-.1,.2] bounds and acceptance floor. The exact QR action-fiber
  cache is checked against saved-band replay; neither band nor predictor is
  grid-interpolated for optimization. Record model-based profit separately from
  the lower bound, sample/full-cohort constraints, and local optimizer status.
  `--explore-wild scratch/generali_wild_slices.json` uses the companion
  `scratch/generali_wild_slices.py` to replay norm slices and evaluate complete
  historical-action cohorts plus their median-norm customers. No fit, bootstrap,
  sampling or optimization occurs. Keep logged-action group selection distinct
  from the queried plot action. Support diagnostics use the saved numeric
  representation and exclude same-ID records as neighbours; all selected rows
  are calibration observations, so empirical extremeness is not a validated OOD
  label. Report residual half-width separately from the lower penalty; large
  positive residual correction can produce a large upper envelope but zero
  lower penalty. Current plots are in `wild-band-exploration/` in the same family.
  `--render-wild-slices <saved-report>` replays its verified group-mean CSV and
  cohort row IDs into two group PDFs. `--wild-action-bounds -1 2` with
  `--explore-wild` evaluates both norm and historical-action figures on that
  explicit interval, without changing calibration or policy bounds. All four
  current PDFs have descriptive names directly in `wild-band-exploration/`.
  Interrupted policy attempts, old narrow slices and duplicate fit renders
  are outside the current-results tree; the relocation index above preserves
  their hashes and original contracts. The completed policy run was renamed
  `wild-policy`; slice replay checks its files at that current location.
  `--wild-elasticity` with the same `--explore-wild` configuration selects the
  median-ranked customer in each existing GLM absolute-acceptance-derivative
  tertile. The default common reference is the saved cohort's median logged
  action; `--wild-elasticity-reference U` overrides it. Both predictor rows use
  the same three customers. Current profit/residual PDFs, full ranking, selected
  raw features, coordinates and checksummed replay metadata live in
  `wild-band-elasticity/`. This reuses the original full-data affine band, not
  the later coefficient-ellipsoid study. It checks original band-coordinate
  parity and logged profits without fitting, draws or optimization.
  The profit-only display revision uses [-0.1, 0.2], retaining the original
  residual figure and full curve coordinates. `plot-overrides.json` records
  the figure's limits; `profit_plot_replay.json` contains the exact invocation
  of `_render_band_curves` and input/source hashes. Original wide PDF/provenance
  and documentation are archived under shared `scratch-results/`, indexed by
  `scratch/retired_experiments/generali_elasticity_profit_window_20261030.json`.
  The retained construction summary describes the original evaluated grid;
  current per-figure display limits are in the override file.
  `--slide-report scratch/generali_slideshow.json` adds the spline/XGBoost-only
  slide recipe; `basis_policy_fill` and `policy_fill_alpha` control policy fills.
  `_render_basis_policy_actions` replays the saved policy histogram CSV alone;
  record figure overrides/provenance and archive the previous PDF before replay.
  The report retains the
  slide collection in `slideshow-spline-xgboost/figures/`, with companion CSV/NPZ
  evidence in `data/` and itemized Beamer frames. `scratch/generali_slide_report.py`
  assembles existing reporting functions, verified saved artifacts, deterministic
  full-context band queries and exact saved solver endpoints; its text companion
  `scratch/generali_slide_text.py` owns the frames and tables. The original
  full-data affine band and matched trimmed action-power/MLP coefficient bands
  must remain explicitly separate. Green-point capture is realized-outcome
  inclusion at each logged action, not conditional-mean coverage. Synthetic
  examples reuse repetition 0 and only data center 10. Query caches validate
  saved band/grid identities; a completed report must be archived before
  regeneration. `_render_band_curves` accepts a model subset and optional
  figure-title suppression while retaining its original two-model defaults.
- The active synthetic catalog retains the three paired residual-heteroskedastic
  distribution manifests and six `residual-leverage-fixed-noise-outlier-*.json`
  manifests. Terminal-distribution results, all residual-heteroskedastic report
  folders, those six fixed-noise result folders, and current data-location
  illustrations stay active. Earlier generic-envelope, wild-bootstrap leverage/
  outlier, and varying-noise residual-leverage manifests are archived under
  `scratch/retired_experiments/{uncertainty_envelopes,wild_bootstrap_diagnostics}/`.
- Completed Generali optimization/analysis results, including two frontier
  outputs formerly under the canonical `outputs/`, are now in `scratch-results/`
  by explicit user request. Preserve Generali source, datasets, models, caches,
  seven manifests, and reusable launchers. Archived results remain recoverable;
  consult the follow-up relocation map before reading an old absolute path.
- Concluded study orchestration now also lives in
  `scratch/retired_experiments/studies/`; shared mathematics and current runners
  remain in `src/`. The implemented interface is documented in
  `docs/experiment_workflow.md`. In particular, preserve the asymmetric residual
  transfer, fixed moved-row noise, seed pairing, and source-contract checks.

Before adding code, inspect the surrounding module structure and choose the narrowest sensible location for the change.

Guidelines:
- The downstream target is reusable optimization configuration/execution,
  uncertainty-band construction (OLS, wild bootstrap, or support metric), and
  synthetic/Generali setting specification under `src/`. Concluded study-specific
  orchestration belongs in `scratch/`; preserve reusable mathematical helpers
  before retiring source modules. The first pass moved 18 historical manifests
  and nine drivers into `scratch/retired_experiments/`; the follow-up archived
  another 29 synthetic manifests. Both relocation indexes are there. Shared mathematics remain in `src/`; production code must not import scratch.
  Source moves and recovery paths are recorded in `source_relocations_20261023.json`.
- Classify new work before choosing files. Reproducible analyses use the
  existing manifest runner with a validated reporting recipe; reusable model,
  data, objective, and plotting behavior belongs under `src/`. Reserve scripts
  for thin launchers and `scratch/` for short-lived, non-reported probes.
- `scratch/` is a tracked (committed) area for drivers of concluded experiments
  and short-lived probes. Retire a `scripts/` driver here once its experiment is
  done rather than deleting it, and drop its `scripts/` docs entries — `scratch/`
  contents are intentionally left out of the AGENTS/README scripts docs. Promote
  back to `scripts/` only if it becomes reusable tooling again.
- `scratch/plot_planted_logistic_support_bias_diagnostics.py` reads a completed
  planted-logistic support-bias sweep CSV/summaries and writes post-run true-gap
  bar charts plus constant-action oracle-vs-biased objective slices; it never
  reruns optimization.
- `scratch/retired_real_data_analysis/` preserves concluded real-data drivers
  for provenance only. They are not supported entry points and must not be
  imported by production code.
- `src/reporting/real_data.py` is the model-neutral seam for real-data model
  resolution, eligible cohorts, prediction matrices, profit statistics, and
  PDF/provenance output. Select GLM, XGBoost, monotone-spline XGBoost, or exact
  per-customer splines through its model key instead of copying analysis code.
- `src/data/coverage.py` owns reusable historical-action support calculations;
  `src/objective/gridded.py` owns validated customer-grid interpolation and the
  support-lower-bound objective used by repository optimizers.
- `src/reporting/exact_spline_cache.py` owns exact-spline response-cache
  identity and replay. Cache identity includes cohort, eligible-row, action-grid,
  and spline-weight hashes.
- `scripts/build_full_monotone_spline_cache.py` remains the thin supported cache
  builder and imports only shared `src/` interfaces.
- Keep the boundary strict: do not hide reusable pipeline logic inside a script,
  and do not promote analysis-only code into `src/` without a concrete reusable
  integration point.
- Extend an existing module when responsibilities clearly match.
- Create a new file only when it introduces a reusable concept or prevents an existing file from becoming overloaded.
- Avoid scattering similar logic across multiple files.
- Prefer consistency with existing naming and folder conventions.
- When files or folders are added, moved, removed, or repurposed, record the change in `AGENTS.md`.

### Manifest Sweep Methodology

For any new request to run a sweep or grid of experiments, start from a JSON
manifest and `scripts/run_experiment_manifest.py` unless the user explicitly asks
for a one-off exploratory script. The manifest is the orchestration source of
truth; do not hide sweep axes, seed policy, optimizer choices, truth references,
or Slurm behavior in Python constants when they can be expressed in the manifest.

Required fields for optimization-only manifests (band exceptions below):
- `name`: project/result directory slug.
- `objective.preset`: registered config preset. Optional `objective.overrides`
  are the base objective/data-ladder overrides.
- `objective_modifications`: explicit ordered list of objective wrappers, even
  when the list is empty. Use this for denoising/noise/bias/regularization
  toggles instead of hand-building wrapper chains in scripts.
- `optimizer`: explicit optimizer config and at minimum `step_rule`; include
  `compute_backend`, `t_steps`, `step_size`, `n_grad_samples`,
  `enabled_estimators`, and constraint/penalty knobs as needed.
- `seeds`: explicit `run_seeds`, `anchor_seed`, and `vary`; optional `fixed`
  pins individual seed streams. There is no implicit seed-vary policy in a
  manifest.
- `truth`: explicit source of derived metrics. Allowed `source` values are
  `none` (no truth-derived metrics), `clean_base_objective` (the denoised/debiased base objective after stripping
  manifest objective modifications) and `summary_json` with explicit `path` and
  `estimator`. Do not invent a default truth run.
- `launch`: explicit `mode` (`local`, `slurm`, or `auto`) and `array`
  (`none` or `variant`). Optional `array_max_parallel` and `requires_jax`
  document Slurm behavior; `requires_jax` may be inferred from `compute_backend`
  but should be set when the manifest must force GPU submission.

Optional manifest fields:
- `reporting`: ordered post-run report recipes. Each item has a unique `name`,
  registered `recipe`, and recipe-specific `options`. Reports run in the normal
  collector under `reports/<name>/` and skip when their `provenance.json`
  already exists unless `options.force` is true. Do not introduce a separate
  real-data-analysis manifest kind; extend this field and its recipe registry.

`kind: "policy_capacity"` is the dedicated real-data exception to the generic
preset/truth schema. Its source of truth is
`manifests/policy_capacity_glm_xgb.json`; it uses `models`, `cohort`, `policy`,
fixed `acceptance`, `optimizer`, `seeds.split_seeds`, `curve_cache`, and
`launch.array: "condition"`. One array task owns one deterministic
split/training-model/degree fit and its two evaluator replays (360 tasks total),
while the dependent collector owns cross-split confidence intervals and PDFs.
The manifest also fixes the smaller per-task CPU/time/memory profile. Do not
turn acceptance into a sweep axis for this experiment.
The same runner also accepts `policy.basis: "total_degree_polynomial"` for the
XGBoost interaction-capacity experiment; this basis uses unclipped monomials
after train-only standardization and counts parameters as
`comb(state_dim + degree, degree)`.

Variant axes belong under `matrix` or `variants`. Scalar matrix entries override
the same config key; labeled entries may provide nested `overrides`, which is
the preferred way to toggle noise/bias objective modifications or data-ladder
settings while keeping names readable.

Manifest execution verifies `run-contract.json` before resuming or skipping.
The contract binds variant/seed choices, source/package identity and referenced
inputs. Resume runs only missing seeds. A changed contract or completed-run
`--force` requires a fresh location in the same family; never overwrite results.
Legacy summaries remain readable for reporting, but are not verified resumes.
The source contract conservatively includes every `src/**/*.py` file, even for
unrelated/documentation edits. `provenance.source_hashes` caches digests by path,
device/inode, size, mtime and ctime while enumerating and checking files each time;
input artifacts remain uncached. Do not replace source mismatches with warnings
or combine outputs from different implementations. Collectors compare saved
configuration identity without rehashing current sources.

`experiments.band_workflow` owns band fit/load, output integrity, completeness
and saved-theta endpoint replay. Validate existing recorded artifacts before
resume even when other seeds are unfinished; never rebind changed bytes to a
new hash. Missing derived exports are recoverable from saved state/theta even
with their markers present; missing recorded fitted state or optimizer summaries
must not silently trigger fitting or optimization. Generic lifecycle and shared
`seed_reporter_stack_factory` belong in `execution.py`. Configuration callers use
public `configs.real_data_factory.make_policy`; JSON conversion uses public
`provenance.jsonable`. Task-specific field combinations belong in the manifest's
`_validate_task_fields` helper.

The existing optimization manifest accepts `task: optimize` (default), `band`,
or `optimize_with_band`. Band-only omits objective/optimizer/optimizer seeds;
setting provenance owns its observations and multipliers. Band optimization uses
the registered `band_policy` preset and explicit endpoint/sense/policy/optimizer.
`truth.source: none` preserves unavailable truth. Settings are existing synthetic
study references, explicit observed NPZ inputs, or explicit Generali support rows.
See `docs/experiment_workflow.md` for fields, capabilities and saved artifacts.
Do not expand method applicability, infer a Generali calibration response, or
substitute a new stochastic representation merely to fit this interface.

Default artifact structure:
- Project root: `results/<manifest-name>/EXPERIMENT.md`, project-level
  `seed_grid_finals.csv`, `seed_grid_summary.csv`, optional
  `derived_metrics.csv`, and project-level seed-grid plots for multi-variant
  manifests. Optional manifest reports live under `reports/<report-name>/`.
- Variant root: `summary-seed-<seed>.json`, `seed_grid_finals.csv`,
  `seed_grid_summary.csv`, seed metric bar plots, seed frontier plot, and seed
  loss bands.
- Seed run leaves: `seeds/seed-<seed>/` with the normal reporter artifacts.
  Heavy per-seed plots are off unless `per_seed_plots: true` is in the manifest
  (unsupported for band tasks, which save numeric endpoint exports). Seed-sweep
  metric, frontier and loss-band outputs are PDFs.

Default launch array structure:
- `launch.array: "variant"` creates `LaunchPlan.task_count = len(variants)` and
  maps task index `i` to variant `i`; each task runs all requested seeds for
  that variant. Slurm `--array` submits `0..task_count-1` and a dependent
  collector rebuilds project-level CSVs/plots from saved summaries.
- `launch.array: "none"` creates one task that runs all variants and seeds
  serially, then collects outputs in the same process/job.

Minimal manifest shape:

```json
{
  "name": "quadratic-noise-grid",
  "objective": {
    "preset": "synthetic_quadratic_base",
    "overrides": {"dimension": 10}
  },
  "objective_modifications": [],
  "optimizer": {
    "step_rule": "l-bfgs-b",
    "compute_backend": "numpy",
    "t_steps": 100,
    "step_size": 0.01,
    "n_grad_samples": 64,
    "enabled_estimators": ["first_order", "finite_difference", "stein_difference"],
    "plot": true
  },
  "seeds": {
    "run_seeds": [7, 8, 9],
    "anchor_seed": 7,
    "vary": ["theta", "optimizer", "noise"]
  },
  "truth": {"source": "clean_base_objective"},
  "launch": {"mode": "slurm", "array": "variant", "array_max_parallel": 6},
  "matrix": {
    "noise": [
      {"label": "clean", "value": "none", "overrides": {"objective_modifications": []}},
      {
        "label": "homo-0.1",
        "value": 0.1,
        "overrides": {
          "objective_modifications": [
            {
              "type": "noise",
              "noise": {
                "type": "HomoskedasticGaussianNoise",
                "std": 0.1,
                "seed": 11
              }
            }
          ]
        }
      }
    ]
  }
}
```

Attach reusable real-data reporting to that same shape, for example:

```json
"reporting": [{
  "name": "profit-dispersion",
  "recipe": "real_data_profit_dispersion",
  "options": {
    "models": ["glm", "exact_spline_xgb"],
    "cohort": {"sample_size": 20000, "seed": 20260831},
    "action_grid": {"min": -0.1, "max": 0.2, "count": 301}
  }
}]
```

Changing the `models` array is the supported model swap. Available keys are
`glm`, `xgb`, `monotone_spline_xgb`, and `exact_spline_xgb`.

### Key Components

- `scratch/retired_experiments/studies/envelopes/` preserves the concluded
  `kind: "uncertainty_envelopes"` study through its archived launcher. Shared
  `src/experiments/envelopes/` owns reusable fitting/evaluation/replay; `core.py` owns data/target/envelope
  records, typed coverage results, finite containment, signed excess metrics,
  and complete-denominator empirical aggregation. `linear.py` supplies contextual
  OLS known-variance transfer, the conditional moment bound, and exact-rational
  all-real containment for represented coefficients (MATH.md §7.8).
  `study.py` owns validated adapter selection, named context/action/observation/
  method seed streams, saved or synthetic calibration inputs, per-repetition
  checkpoints, source/artifact identity, collection, and local/Slurm launch.
  Python builders receive observed data, the frozen predictor, target, settings,
  and method RNG; they never receive truth. `reporting.py` replays verified
  point artifacts into two vector PDFs without fitting. Analytical bounds,
  realized containment, and empirical estimates remain distinct; unknown,
  failed, or missing repetitions suppress empirical estimates. Diagnostic grids
  do not define continuum coverage. No action optimizer/reference is involved.
  `diagnostics.py` owns reusable `write_diagnostic_reports`, exported from
  `scratch.retired_experiments.studies.envelopes` and called by archived collection.
  It writes `reports/diagnostics/01_context_coverage.pdf`,
  `02_mean_envelope.pdf`, `03_radius_decomposition.pdf`,
  `04_context_slices.pdf`, and `diagnostics.json` with saved curves/provenance.
  Coverage averages per-context simultaneous-action certificates across the
  requested repetitions; a diagnostic-window check never replaces the declared
  target. Missing/unknown outcomes remain unresolved, not dropped.
  New finite-target checks save one per-context certificate covering every
  declared action; constant-affine all-real checks record every context as
  uncovered when truth and predictor action slopes differ. Mean/slice
  curves use one saved successful realization and equal context weights,
  independent of flattened diagnostic weights. They use raw response coordinates.
  Slice selection deterministically uses low/lower-median/high Euclidean norms;
  normal-context centrality is not a guarantee of coverage difficulty.
  The transfer decomposition averages absolute discrepancy before adding width.
  A literal constant radius has no native decomposition; an optional verified
  paired analytical project supplies only an external auxiliary slice reference.
  `write_diagnostic_reports(..., average_repetitions=True)` instead averages
  every complete requested realization at the same fixed design, preserving
  mean absolute discrepancy rather than taking the absolute mean discrepancy.
  The `uncertainty-envelopes-constant-3-2000.json` and
  `uncertainty-envelopes-analytical-radius-2000.json` manifests preserve the
  original n=60, sigma=1 example with 2,000 paired response draws. The comparison
  driver's `--average` mode writes joint-coverage bars and mean radius/minimum
  margin curves under `uncertainty-envelopes-comparison-2000/`; the context
  minimum is computed within each realization before averaging realizations.
  The `uncertainty-envelopes*.json` manifests cover analytical, repeated-response,
  and constant-radius cases; usage and custom adapters are documented in
  `docs/uncertainty_envelopes.md`. Existing bootstrap experiments are unchanged.
  `linear.check_constant_linear_containment` checks literal constant radii
  against affine truth/predictor on the real line. `reporting.write_comparison`
  verifies paired saved diagnostics and renders a two-panel
  `01_coverage_comparison.pdf`. It subtracts the known additive context term
  g(x) and intersects adjusted envelopes across all contexts; common truth
  inside that intersection means every context is covered at that action.
  The overlap shading is not an individual radius. The mean adjusted frozen
  predictor is orientation only, not the coverage reference. The predictor is
  hand specified in the paired manifests; auxiliary OLS is fitted. Saved
  sources/responses/radii are replayed without refitting. `adjusted_coverage.npz`
  and `comparison.json` preserve derived endpoints, flags, and provenance.
  Its `02_radius_excess.pdf` overlays both constructions in two axes using
  that same all-context intersection: half-width H=(U-L)/2 masked when empty,
  and signed excess S=min(h-L,U-h)=min_i(r_i-|fhat_i-f_i|), retaining negatives
  even when the intersection is empty. `collapsed_tightness.npz` saves those
  curves and empty flags; `comparison.json` records both PDF/NPZ artifacts.
  Existing mean radius/excess metrics in `metrics.csv` are unchanged.
  `scratch/render_uncertainty_envelope_comparison.py --simple` adds
  `04_simple_comparison.pdf` and `simple_comparison.json` from the same saved
  diagnostics, preserving previous figures. Its two panels show minimum
  signed excess across contexts and mean individual radius on [-2,2], without
  context adjustment or interval intersection. The constant-radius curve is 3.
  Sampled coverage margins are neither coverage probabilities nor continuum
  certificates; source certificates remain separate. No refit or new draw occurs.
  The rendering driver archives the old coverage slices only after replacement
  renders successfully; the source experiments' reports are preserved.
  The constant-3/writeup manifests retain a shared design and diagnostic window;
  interval endpoint containment is separate from the all-real certificate.
  `reporting.write_calibration_plot` replays the same observed dataset into
  `03_calibration_dataset.pdf` with three shared-action panels on [-2,2]:
  the original adjusted common envelope/truth/mean predictor plus noisy y-g(x),
  all-context means of radius/auxiliary width/predictor discrepancy, and
  logged-action counts in width-0.5 bins with a rug. The fixed dataset has
  58/60 actions in the window and two above 2, explicitly noted. Width uses
  global joint-design leverage, not inverse local action density; the common
  intersection half-width is not the mean radius. No refits are performed.
  `calibration_action_support.json` records curves, counts, and provenance.
  `tests/reporting/test_envelope_calibration_plot.py` checks the saved-data
  display and artifact replay.
  `docs/uncertainty_envelopes_simulation.tex` is the standalone mathematical
  description of the concrete paired simulation, ready to copy into a writeup.
  `scratch/plot_linear_envelope_dimension_sweep.py` extends the saved analytical
  example with zero-coefficient nuisance covariates for p=d+2=5,10,...,100.
  It uses n=12p and paired existing seed streams, preserving
  the original n=60,p=5 calibration case. It fits via `fit_linear_transfer`,
  averages radius/components over calibration contexts and saved diagnostic
  actions, and checks the separate logged-row RMS identity. The PDF, inputs,
  fits, CSV, and provenance live in `results/uncertainty-envelopes-dimension-sweep/`.
  This is a width illustration, not an optimizer or coverage experiment.

- `src/experiments/envelopes/wild.py` owns raw-residual wild-bootstrap
  coefficient draws and all-real
  auxiliary/transferred coverage calculations (MATH.md §7.9).
  `wild_study.py` implements `kind: "wild_bootstrap_envelopes"` through the
  shared manifest launcher and the bounded finite-Fourier GP variance profile;
  `wild_reporting.py` owns saved-result PDFs.
  The archived `scratch/retired_experiments/wild_bootstrap_diagnostics/manifests/uncertainty-envelopes-wild-bootstrap.json` preserves the historical fixed p=5,
  paired n/B/delta sweeps, 2,000 outer repetitions, and separate profile,
  context, action, observation, and multiplier seed streams. The GP profile is
  frozen; errors are independent conditional on it and the frozen design.
  Coverage is joint over all saved contexts and every real action, not a
  context average or a diagnostic-grid check. Bootstrap coverage is empirical,
  with no finite-sample guarantee or monotonicity claim. This study performs
  no downstream action optimization or regret calculation. Usage and artifact
  interpretation are in `docs/wild_bootstrap_envelopes.md`.

- `scratch/retired_experiments/studies/offline_bootstrap.py` owns the fixed-offline-data experiment
  (`kind: "offline_bootstrap"`, `manifests/offline_bootstrap.json`). It loads a
  saved predictor and observed data, freezes paired response variants, resamples
  full-rank pairs, calibrates finite-B quantiles, and varies N/B/sigma separately
  without outer-dataset simulation. Its `offline_bootstrap_math.py` companion
  handles transferred-envelope containment and repository-optimizer actions
  with whole-line gap certificates. The positive
  finite-Fourier GP defines a saved variance profile, not correlated observation
  errors; empirical RMS normalization covers the full saved action reservoir.
  Dedicated GP, bootstrap, and rejection seeds preserve replay; full-batch
  first-order optimization uses explicit deterministic starts.
  Rank-deficient resamples are redrawn only for this new experiment; historical
  bootstrap procedures remain unchanged. `offline_bootstrap_reporting.py`
  writes three PDFs with explicit containment/optimization failures, fixed
  predictor regret, and conditional bounds. Containment on R is not a sampling
  coverage probability, and finite-B certification is not a finite-N bootstrap
  theorem. See MATH.md §7.7 and `docs/offline_bootstrap.md`.

- `scratch/retired_experiments/studies/coverage_kernel_sweep.py` and its reporting companion
  implement `kind: "coverage_kernel_n_sweep"` (MATH.md §7.4). The fixed
  Gaussian bandwidth `b=0.1` and two-sided Gaussian quantile define a
  support-based radius for the quadratic OLS fit. The manifest pairs the same
  100 datasets and 14 training sizes as the dense bootstrap sweep, without
  bootstrap resampling or a B axis. The repository optimizer supplies every
  reported action; conservative interval bounds certify the LCB gap and
  all-real two-sided containment, with explicit unresolved counts. Three
  default-Matplotlib PDFs, saved streams/fits, and source hashes make the run
  reproducible. `test_coverage_kernel_sweep.py` checks formula, gradient,
  paired streams, optimizer provenance, and artifact generation.

- `scratch/retired_experiments/studies/coverage_kernel_parameter_sweep.py` and its reporting
  companion replay the saved Gaussian-support N sweep for two one-at-a-time
  axes: `kind: "coverage_kernel_q_sweep"` changes q at b=0.1, and
  `kind: "coverage_kernel_b_sweep"` changes b at the original Gaussian
  quantile. All 100 datasets and 14 N prefixes remain paired. The baseline
  setting reuses its exact saved repository-optimizer result; other actions
  use the repository optimizer and all-real gap verifier. Saved source
  artifacts and source-code hashes are checked before replay. For the
  unnormalized support sum, increasing b mechanically narrows the envelope,
  so this is not an isolated density-smoothing comparison. Full N×axis CSVs
  and four preselected N curves in each of three default-Matplotlib PDFs are
  documented by MATH.md §7.4 and tested in
  `test_coverage_kernel_parameter_sweep.py`.
- `scratch/retired_experiments/studies/bootstrap_cartesian_coverage.py` extends completed N/B coverage
  runs using the `grid` and `reuse_projects` fields of the joint-coverage manifest
  kind. It verifies data/seed/numerical-source contracts and artifact hashes,
  retains each longest saved bootstrap prefix, and fits only missing suffixes.
  Each N is checkpointed separately. The collector validates all Cartesian
  cells and writes coverage and pointwise Wilson-uncertainty heatmaps; existing
  diagonal/controlled artifacts are preserved. The production manifest is
  `bootstrap_ols_cartesian_coverage.json`; see MATH §7.6,
  `docs/bootstrap_cartesian_coverage.md` and `test_bootstrap_cartesian_coverage.py`.

- `scratch/retired_experiments/studies/bootstrap_joint_coverage.py` implements the dedicated joint
  N/B coverage-only manifest through the shared launcher. It reuses the existing
  pairs refitter, named streams and whole-line certificates; no optimizer action
  or extra objective is introduced. `bootstrap_ols_joint_coverage.json` fixes
  N=B from 20 to 5000 and 2000 outer datasets, grouped ten per CPU array task.
  Every dataset is checkpointed, with row-index hashes and seed/shape metadata
  for compact deterministic replay. Collection validates all datasets and
  reports only empirical coverage and Wilson intervals in CSV/PDF. See
  `docs/bootstrap_joint_coverage.md`, MATH §7.5 and
  `tests/experiments/test_bootstrap_joint_coverage.py`.

- `scratch/retired_experiments/studies/bootstrap_band_sweep.py` and its `_reporting.py` companion
  implement `kind: "bootstrap_ols_controlled_sweep"` through the shared manifest
  launcher. They pair normal inputs/observation noise/bootstrap streams across
  any requested subset of sigma/N/B, certify bootstrap containment on R, and
  use repository first-order L-BFGS-B without bounds for LCB and true-reference
  actions. Exact polynomial
  sign cells verify returned actions' global gaps; they never select actions.
  Report width at the true optimum, not infinite whole-line maximum width.
  Three metric PDFs and per-dataset NPZ/JSONs keep failed/unbounded/degenerate
  optimization denominators explicit. Historical outputs remain unchanged; new runs use pairs-specific names.
  `docs/bootstrap_pairs.md` records the sampling and representation contract.
  ORCD array tasks each own one independent dataset; the dependent collector
  validates and aggregates all 100 datasets. `test_bootstrap_band_sweep.py` checks pairing, refit identities,
  exact sign cells, analytical gradients, unconstrained solver use, and replay.
  `bootstrap_ols_dense_n_sweep.json` fixes sigma=1 and B=2000 for a paired,
  16-point training-size sweep from N=20 through N=5000. The combined sweep
  fixes baseline N=100 and includes fine B and sigma grids; axes are separate.

- `scratch/retired_experiments/studies/bootstrap_band_continuous.py` analytically replays the saved
  bootstrap OLS experiment on the whole real line (MATH.md §7.2). It computes
  coverage statistics from the quartic stationary equation/tail limit, then
  certifies supremum brackets and actual containment via exact rational
  polynomial nonnegativity (SymPy root counts and square-free factors). This
  implements the user's explicit analytical coverage request; it does not
  select optimizer actions. Saved data and bootstrap coefficients are replayed
  unchanged; truth only evaluates the recalibrated band. The new manifest kind
  `bootstrap_ols_continuous_replay` uses the shared manifest launcher and writes
  a distinct result tree, never overwriting the historical grid analysis.
  `bootstrap_band_continuous_reporting.py` renders four mathematical PDFs;
  rendering samples and finite display windows never enter calibration or
  containment. Exact sign tests certify represented numerical polynomials;
  approximate bootstrap sampling coverage is still validated empirically.
  `tests/experiments/test_bootstrap_band_continuous.py` tests finite/tail
  suprema, exact roots with multiplicity, numerical-proposal recovery, source
  replay, saved certificates, and PDF collection.

- `scratch/retired_experiments/studies/bootstrap_band.py` implements the original-row pairs
  bootstrap OLS band of MATH.md §7.1. It fits observations, uses the original
  prediction SE in bootstrap denominators, and reports finite-grid coverage.
  `bootstrap_band(...)` has no truth argument; `evaluate_band(...)` is separate.
  The `bootstrap_ols_grid_band` kind routes through the existing manifest runner
  using `manifests/bootstrap_ols_grid_band.json`; stage 1 is one dataset and stage
  2 independently repeats datasets over explicit n/noise axes. The grid maximum
  is the requested coverage statistic, not an optimized action. There are no
  optimizer selections or coefficient ellipsoids. Calibration is approximate,
  and does not establish continuous or exact finite-sample coverage.
- `scratch/retired_experiments/studies/bootstrap_band_reporting.py` regenerates five PDF-only
  diagnostic figures from saved data. Per-condition NPZs preserve observations,
  OLS/bootstrap coefficients, bootstrap maxima, and grid bands. Summary hashes
  validate the source/manifest contract and artifacts before completion reuse.
  `tests/experiments/test_bootstrap_band.py` checks OLS/refit equivalence,
  fixed-denominator calibration, coverage events, and artifact replay.

#### Objective Layer (`src/objective/`)

- **`src/objective/_math.py`** (private)
  - `_sigmoid(z)`: numerically stable vectorized sigmoid

- **`src/objective/base.py`**
  - `sample_states(rng, n, dim)`: sample n state vectors from N(0, I), returns (n, dim) array
  - `Policy`: batch-only policy interface (`value`, `grad`, `weighted_grad`) operating on 2D arrays; `weighted_grad` is the VJP-style fast path for `sum_i weights_i * d pi_theta(x_i)/dtheta`
  - `Objective`: theta-space interface class (`value`, `grad`)
  - `default_rng(seed)`: wrapper around `np.random.default_rng`

- **`src/objective/noise.py`**
  - `ObjectiveNoise`: interface for deterministic additive action-level fields $$\delta(x,u)$$ plus optional policy-free theta-space queries
  - `HomoskedasticGaussianNoise`: standard/constant-std Gaussian noise keyed by exact `(x, u, seed)` for policy objectives or exact `(theta, seed)` for policy-free objectives, so repeated evaluations at the same query return the same noise
  - `HeteroskedasticGaussianNoise`: Gaussian noise sharing the same keyed unit-normal field with std $$\sigma_0 + \gamma\,|u - u_c|$$ growing with action distance from `u_center` (typically the planted optimum), so queries near the global minimum stay nearly noiseless; `growth=0` reproduces the homoskedastic adapter exactly
  - `NoisyObjective`: wraps policy objectives as $$\hat{M}(x,u)=M(x,u)+\delta(x,u)$$ and policy-free objectives with one theta-keyed homoskedastic draw; intentionally raises for analytical `grad()` because the noisy objective has no analytical gradient; delegates acceptance metrics/constraints to the base objective and exposes clean `base_value()` / `base_value_at_u()` for reporting
  - `NoNoise`: zero-noise adapter for tests or disabled noise wiring

#### Objective Package Layout

`src/objective/objectives/` is split by **provenance**, and the boundary is enforced
by `tests/objective/test_package_boundary.py`:

- `generali/` — bound to the real dataset and trained artifacts under `src/data`
  (`model_based.py`, `prepared_glm.py`, `jax_prepared_glm.py`)
- `synthetic/` — self-contained, analytically known optima, **must never import
  `data`** so they stay usable as fast fixtures and reference benchmarks in a
  checkout with no artifacts (`ladder.py`, `planted_logistic.py`,
  `fixed_regression.py`, `proof_validation.py`)
- top level — wrappers that serve both (`biased.py`; `objective/noise.py`)

`objectives/__init__.py` re-exports the full surface, so `from objective import X`
and `from objective.objectives import X` are unaffected by the layout. Put a new
objective in the subpackage matching its provenance; if it needs the dataset, it
belongs under `generali/`.

- **`src/objective/objectives/synthetic/fixed_regression.py`** (source of truth for objective math)
  - `FixedRegressionObjective`: pricing objective $$f(u;x) = a(x,u)(\ell(x) - r(u))$$
  - `from_parameters` classmethod; batch evaluation via `value()`, `grad()`, `value_at_u()`
  - Also the default policy-based fixture across ~20 test files; see Known Issues before removing

- **`src/objective/objectives/synthetic/ladder.py`**
  - Synthetic ladder of policy-free theta-space benchmark functions over the decision vector $$w=\theta$$ with globally known minimizers by construction (`from_seed` instances are fully deterministic; true-gap metrics need no reference runs); formulas and global-minimum proofs live in MATH.md section 3.7
  - `SyntheticFunction`: ladder contract — `optimal_theta()`, `optimal_value()`, `min_kink_distance()` (FD-probe exclusion near kinks), `adversarial_probes()` (global-minimality stress points), and `is_convex` / `is_smooth` metadata flags consumed by contract tests
  - `to_dict()` / `from_dict()` / `rung_name()`: replayable serialization. Seeded factories record their construction spec via `_record_spec`; `to_dict()` emits `{rung, spec, w_star, fingerprint}` — `w_star` so saved runs report true gaps without rebuilding, and the fingerprint so `from_dict()` fails loudly if a `from_seed` construction ever changes rather than silently replaying a different function. Instances built directly (not via a factory) carry `spec: None` and cannot be replayed
  - `StronglyConvexQuadratic` (rung 1): seeded rotated quadratic with log-spaced spectrum controlled by `condition_number` and `mu`; `isotropic(dim)` is the unit-conditioned $$\frac12\|w\|_2^2$$ case at $$w^*=0$$ (replaces the former `QuadraticObjective`)
  - `SmoothedNonconvex` (rung 2): quadratic well deepened at $$w^*$$ plus compactly supported mollifier traps; construction enforces support clearance from $$w^*$$, pairwise disjoint supports, and the per-trap depth budget that keeps $$w^*$$ the unique global minimizer. **`depth_fraction` decides whether the traps are real local minima and is not validated** — 0.9 (default) traps every basin, 0.1 traps none and silently makes the rung unimodal; both ends are pinned by tests
  - `PiecewiseConvex` / `PiecewiseNonconvexDoubleWell` (rungs 3-4): structural stubs — seeded construction and field validation are locked down, but `_f`/`_grad_f` raise `NotImplementedError` until implemented (intended forms in MATH.md); the registry guard test forces newly implemented rungs into `IMPLEMENTED_SYNTHETIC_LADDER` and thereby into the shared contract tests
  - `SYNTHETIC_LADDER` / `IMPLEMENTED_SYNTHETIC_LADDER`: rung registry used by contract tests and the ladder config factory

- **`src/objective/objectives/synthetic/proof_validation.py`**
  - `ZerothOrderProofObjective`: one-dimensional policy-free benchmark
    $$f(x)=x^2+\frac12(\sin x-x)$$ with $$x^*=0$$, $$\mu=1.5$$,
    $$L=2.5$$, and $$\rho=0.5$$; used by the committed zeroth-order proof manifests

- **`src/objective/objectives/biased.py`**
  - `ActionBias`: action-level deterministic bias interface used by `BiasedObjective`; no additional seed stream is needed
  - `LinearActionBias`: global optimism wrapper term $$b(u)=-\lambda_{bias}u$$
  - `UpperSupportHingeBias`: upper-support optimism term $$b(u)=-\lambda_{bias}(u-h)_+$$ with optional smooth hinge; exact inside support and optimistic only above support
  - `BiasedObjective`: deterministic wrapper $$\hat{M}(x,u)=M(x,u)+b(x,u)$$ that exposes biased optimization values/gradients while `base_value()` / `base_value_at_u()` report the wrapped true objective
  - Canonical implementations now live in `src/objective/modifications/bias.py`,
    which also provides policy-free `ThetaBiasedObjective` plus
    `LinearThetaBias`, `ArctanThetaBias`, and `ArctanRemainderThetaBias`; all use
    the existing optimizer seed stream because their fields are deterministic

- **`src/objective/modifications/regularization.py`**
  - `ThetaRegularizer`: deterministic additive theta-space regularizer
    interface used by `RegularizedObjective`
  - `ConstantThetaRegularizer`: constant-value trajectory-invariance control
  - `IntervalDistanceThetaRegularizer`: linear distance from a covered interval,
    with a constant derivative outside coverage and zero value inside
  - `SmoothSaturatingIntervalThetaRegularizer`: bounded $$C^\infty$$ envelope
    that is zero on a covered interval and increases monotonically but
    nonconvexly with distance outside it
  - All regularizers are replayably serializable through
    `regularizer_to_dict(...)` / `regularizer_from_dict(...)`; keep generally
    reusable envelope math here, while scalar root finding and sweep-specific
    calibration remain under `scripts/`

- **`src/objective/objectives/generali/model_based.py`**
  - `ModelBasedObjective`: pricing objective $$f(u;x) = a(x,u)(\hat{Y}(x) - (u + 1) \cdot p(x))$$ backed by trained sklearn/XGBoost models
  - Takes `acceptance_model` / `loss_model` artifact bundles that can apply saved external preprocessing before calling the inner sklearn/XGBoost model
  - Owns the policy-side raw-to-processed bridge: raw `x_batch` may be a DataFrame and stays at the objective boundary; by default, the acceptance bundle's saved `FeatureProcessor` is reused internally for `u(theta, x)` and `du/dtheta`
  - Optional `policy_preprocessor` / `policy_feature_cols` decouple policy inputs from the sealed acceptance/loss artifact preprocessing; black-box model calls still receive raw `x` and use saved artifact preprocessors internally
  - Policy output `u` remains centered at 0 for the acceptance model; only the revenue term shifts to multiplier `u + 1`
  - Optional config-driven mean-acceptance floor is implemented either as a smooth penalty on the objective or directly as a SciPy `trust-constr` nonlinear constraint, depending on `step_rule`
  - Mutable diagnostic counters (`eval_counts()`, `reset_eval_counts()`) record objective value calls and acceptance/loss prediction rows for aggregate reporting
  - The canonical 052726 acceptance artifacts predict direct `p_accept` in class 1; do not flip to `1 - p_churn` for these artifacts
  - Uses extracted GLM/linear coefficients for array-native acceptance and loss predictions when available; XGB and unsupported artifacts fall back to estimator prediction calls
  - Caches policy features, GLM base logits, and loss predictions for repeated fixed `x_batch` arrays; final acceptance probabilities are not cached because they depend on `u`
  - `eval_counts()` also reports prediction/objective timing counters and cache hit/miss counters for performance diagnostics
  - `u_coef` sets the effective GLM acceptance coefficient on generated `U` for both values and analytical gradients; `None` uses the artifact coefficient or central FD for unsupported artifacts
  - `loss_source="observed"` keeps model-predicted acceptance but replaces the loss-model prediction with row-aligned historical `Y_G_Loss` carried on the real-data `x_fixed` DataFrame
  - Acceptance artifacts may provide `predict_acceptance(raw_frame, u)` and `d_acceptance_du(raw_frame, u)` hooks; both XGBoost spline adapters use them to retain policy-ID lookup columns and provide analytical gradients
  - `value()`, `grad()`, `value_at_u()`

- **`src/objective/objectives/generali/prepared_glm.py`**
  - `PreparedGLMBatch`: compact numeric GLM batch with columns `[base_logit, loss, premium, policy_features...]`
  - `PreparedGLMObjective`: pure NumPy GLM objective over prepared batches; no pandas/sklearn calls in the hot path
  - `prepare_glm_batch(...)` / `prepare_glm_objective(...)`: materialize a GLM-backed `ModelBasedObjective` after artifact preprocessing has run once

- **`src/objective/objectives/generali/jax_prepared_glm.py`**
  - `JaxPreparedGLMObjective`: fixed-batch JAX version of the prepared GLM objective for SciPy callback use; transfers prepared arrays to device once and exposes NumPy-returning `value()`, `grad()`, value-only action hooks, `mean_acceptance()`, and `mean_acceptance_grad()` methods
  - `JaxPreparedGLMScipyAdapter`: explicit callback adapter with objective, gradient, constraint-margin, and constraint-Jacobian shapes for validation/benchmarking
  - `prepare_jax_glm_objective(...)`: materializes a GLM-backed `ModelBasedObjective` into a JAX objective after CPU artifact preprocessing; currently supports fixed full-batch first-order and zeroth-order GLM trust-constr/optax runs with constant policies plus linear/softmax policies over finite materializable feature maps, including built-in higher-order maps and `CallableFeatureMap`; the expanded policy design matrix is materialized once before device transfer
  - `MLPPolicy` is also supported on the JAX backend: theta is unpacked into `[W1, b1, W2, b2, W3, b3]` inside a jitted forward pass on the mapped features, so value/grad/mean_acceptance flow through autodiff (works with `first_order`, `finite_difference`, `gauss_stein`, `spsa`, `optax-adam`, and `trust-constr`). The action-space policy Jacobian (`policy_grad`/`policy_weighted_grad`, used only by `stein_difference` and diagnostics) is intentionally not materialized for MLP and raises `NotImplementedError`

- **`src/objective/objectives/synthetic/planted_logistic.py`**
  - `PlantedLogisticObjective`: convex logistic objective with known optimum `u_star`
  - `optimal_u()` method exposes the planted optimum

- **`src/objective/policy.py`**
  - Implements `Policy` with batch methods `value(theta, x_batch)`, `grad(theta, x_batch)`, and `weighted_grad(theta, x_batch, weights)`
  - Feature-map classes: `IdentityFeatureMap`, `QuadraticFeatureMap`, `CubicFeatureMap`, `QuarticFeatureMap`, `CallableFeatureMap`; policies prepend the intercept internally, so custom maps return `varphi(x)`, not `[1, varphi(x)]`
  - `policy_theta_dim(policy, state_dim)`: helper for resolving theta dimension from the policy feature map
  - Concrete policies: `ConstantPolicy`, `LinearPolicy`, `SoftmaxPolicy`, `MLPPolicy`, `FeatureProcessedPolicy`
  - `SoftmaxPolicy`: bounded canonical sigmoid policy `action_low + (action_high - action_low) * sigmoid(theta^T phi(x))`; defaults to action range `(-0.5, 0.5)` and supports custom bounds such as `(-0.1, 0.2)`
  - `MLPPolicy`: two-layer MLP with `tanh` activations and bounded `0.5 - sigmoid(z)` head; default hidden width 16; flat theta layout `[W1, b1, W2, b2, W3, b3]`
  - `mlp_init_theta(rng, *, d_in, hidden)`: Glorot-uniform random init for `MLPPolicy.theta_dim`-sized theta (zero-init breaks because hidden units stay symmetric)
  - `policy_from_kind(kind)`: factory function (kinds: `constant`, `linear`, `softmax`, `mlp`)

- **`src/objective/policy_preprocessing.py`**
  - `PolicyFeaturePreprocessor`: policy-side fit-once standardization, whitening/sphering, and optional PCA truncation independent of black-box artifact preprocessing
  - `fit_policy_feature_preprocessor(...)`: convenience constructor for fitted policy preprocessors
  - `make_policy_features(...)`: applies a fitted policy preprocessor to raw policy-state rows
  - Full-state serialization via `to_state()` / `from_state(...)` persists fitted arrays such as means, scales, eigenvalues, and transform matrices for exact saved-policy replay

- **`src/objective/utils.py`**
  - `optimal_u(objective)`: public helper to extract u* from objective if available
  - Private helpers: `_theta_grad_from_u_grad`, `_mean_action`, `_action_value_at_u`

#### Data Layer (`src/data/`)

- **`src/data/dataset.csv`**
  - Canonical real-data source CSV used by all real-data loaders; the current file is the 052726 raw single-year export and both GLM/XGB configs use complete eligible rows from it

- **`src/data/dataset_metadata.py`**
  - Tracked source of truth for the 052726 dataset schema, objective X column groups, excluded target/action/lookahead columns, canonical CSV path, model artifact paths, and artifact/preprocessor notes
  - `USED_X_COLS` / `ACCEPTANCE_STATE_COLS` / `LOSS_FEATURE_COLS` are the only numerical source covariates allowed into objective computation; `X_upcoming_premium`, historical `U`, `Y_G_Loss`, `is_churn`, IDs, and dates are excluded from policy/loss features, while the spline preset carries `id` only as a curve lookup key
  - Update this file whenever `src/data/dataset.csv`, model artifacts, model paths, column semantics, or dataset schema changes
  - When updating any `src/data` artifact or schema, confirm `dataset_metadata.py` matches the current CSV columns and model artifact paths, then run data-loader and model-artifact inference tests

- **`src/data/models/linear/`**
  - Date-free `acceptance.pkl` and `loss.pkl` runtime artifacts for the logistic-acceptance and Ridge-loss models

- **`src/data/models/xgb/`**
  - Date-free `acceptance.pkl` and `loss.pkl` runtime artifacts exported from fold index 0 of the newest source CV bundles; source filenames, hashes, and fold remain inside artifact metadata

- **`src/data/models/monotone-spline-xgb/`**
  - Portable `acceptance-curves.npz` cache containing 200 per-policy monotone PCHIP churn curves derived from `models/xgb/acceptance.pkl`
  - Runtime validation enforces probability bounds, monotone churn, and non-negative upper-tail slopes; unknown IDs fall back to the canonical raw XGB acceptance model

- **`src/data/monotone_spline_xgb.py`**
  - Owns curve fitting, portable artifact I/O, cached evaluation, analytical cached-curve derivatives, and raw-XGB fallback behind one acceptance-model interface

- **`src/data/full_monotone_spline_cache.py`**
  - Owns the scalable full-customer cache schema, atomic/checksummed shard I/O,
    shard validation, and lazy vectorized values-plus-derivatives Hermite
    evaluation keyed by stable canonical dataset row indices

- **`src/data/unused/`**
  - Legacy CSV/notebook exports not used by the current loader; retained only as temporary archive material before deletion

- **`src/data/feature_processor.py`**
  - `FeatureProcessor`: notebook-extracted whitening/PCA preprocessor used by the bundled real-data artifacts

- **`src/data/loader.py`**
  - `FEATURE_COLS_GLM` / `FEATURE_COLS_XGB`: 19-column 052726 objective X feature list shared by GLM and XGB configs; excludes lookahead `X_upcoming_premium`
  - `ACCEPTANCE_STATE_COLS`: 19 raw X cols passed to acceptance artifacts before fitted preprocessing; generated policy `U` is appended internally
  - `LOSS_FEATURE_COLS`: 18 raw X cols passed to loss artifacts before fitted preprocessing; excludes `X_policy_premium`
  - `dataset_csv_path()`: returns the canonical real-data source CSV path
  - `dataset_column_roles()`: reports used X cols, excluded lookahead X cols, target/action cols, and objective-excluded cols
  - `eligible_csv_row_indices(model_type)`: returns all complete eligible canonical dataset CSV row positions for full-row real-data bucket experiments
  - `sample_csv_row_indices(model_type, n_rows, seed)`: samples complete eligible canonical dataset CSV row positions without replacement for real-data configs
  - `load_x_frame(model_type, n_rows=5000, row_indices=None, seed=None)`: loads raw X covariates as a DataFrame, preserving categorical strings for artifact preprocessing
  - `load_x_array(...)`: compatibility wrapper returning the raw X frame as an object array; prefer `load_x_frame` for real-data configs
  - `load_observed_u_array(model_type, n_rows=5000, row_indices=None, seed=None)`: loads observed pricing multipliers from sampled canonical dataset rows for diagnostics and plots
  - `load_observed_loss_array(model_type, n_rows=5000, row_indices=None, seed=None)`: loads observed historical `Y_G_Loss` from sampled canonical dataset rows for observed-loss real-data objectives
  - `load_mean_observed_acceptance(model_type)`: computes `1 - is_churn` over complete eligible rows
  - `load_model_artifacts(model_type)`: loads one of the three canonical pairs: `linear`, `xgb`, or `monotone_spline_xgb`; the monotone family composes its cached acceptance curves with canonical XGB acceptance and loss artifacts
  - `ModelArtifactBundle.model_frame(raw_frame)`: converts raw notebook-space columns into the exact model-input frame expected by the bundled estimator
  - `extract_glm_u_coef(glm_pipeline)`: extracts effective d_logit(p_accept)/dU from the inner fitted GLM artifact for analytical gradient computation

- **`src/data/coverage.py`**
  - Shared deterministic eligible-row indexing and historical-action support
    calculations for real-data reports and gridded objectives

#### Optimization Layer (`src/optimization/`)

- **`src/optimization/base.py`**
  - `Optimization`: class-based optimization entry point
  - `Optimization.solve(theta_start)`: dispatches to SciPy `minimize` for `step_rule="l-bfgs-b"` / `"trust-constr"`, to the optax update loop for `step_rule="optax-adam"` / `"optax-sgd"`, and to an internal manual gradient loop for `step_rule="constant"` / `"armijo"`; handles mini-batching, trace recording, and optional step-size history for manual and optax rules
  - Uses separate RNG streams for mini-batch sampling (`batch_rng`) and stochastic gradient perturbations (`gradient_rng`); `rng` remains a backward-compatible fallback
  - Contains only constructor + solve orchestration; batching/objective helpers live in `src/optimization/helpers.py`
  - Solvers consume theta-level objectives only (`value(theta, x_batch)`, `grad(theta, x_batch)`)

- **`src/optimization/helpers.py`**
  - `scipy_method(...)`: maps configured algorithm string to SciPy method name
  - `sample_indices(...)`, `x_batch(...)`: mini-batch index/data helpers
  - `finite_difference_theta_grad(...)`: shared coordinate-wise finite-difference helper for value-only theta gradients
  - `objective_value_on_indices(...)`, `objective_grad_on_indices(...)`, `mean_action_on_indices(...)`: shared objective evaluation helpers used by optimizer + gradient methods

- **`src/optimization/gradients/methods.py`**
  - `GradientMethod`: base interface for pluggable gradient estimators
  - `FirstOrderGradient`: exact theta-gradient from `objective.grad(...)`
  - `FiniteDifferenceGradient`: deterministic central finite-difference theta-gradient from value queries
  - `GaussSteinGradient`: value-only theta-space Gaussian-Stein estimator
  - `SteinDifferenceGradient`: action-space Stein-SPSA hybrid estimator mapped through `policy.grad(...)`
  - `SPSAGradient`: two-sided SPSA theta-gradient estimator

- **`src/optimization/solvers.py`**
  - `run_constant_minimize(...)`, `run_first_order_minimize(...)`, `run_finite_difference_minimize(...)`, `run_gauss_stein_minimize(...)`, `run_stein_difference_minimize(...)`, `run_spsa_minimize(...)`: compatibility wrappers that instantiate `Optimization` with the corresponding gradient object and call `solve(...)`

- **`src/optimization/steps.py`**
  - `STEP_RULE_LBFGSB`, `STEP_RULE_TRUST_CONSTR`, `STEP_RULE_CONSTANT`, `STEP_RULE_ARMIJO`, `STEP_RULE_OPTAX_ADAM`, `STEP_RULE_OPTAX_SGD`, `OPTAX_STEP_RULES`, `STEP_RULES`
  - `constant_step_size(step_size)`: returns the step size unchanged
  - `armijo_backtracking_step_size(...)`: Armijo line search utility used by the optimizer's manual `step_rule="armijo"` path

- **`src/optimization/optax_loop.py`**
  - `optax_step_rule_optimizer(algorithm, step_size)`: maps `"optax-adam"` / `"optax-sgd"` to the optax gradient transformation with `step_size` as learning rate
  - `run_optax_minimize_loop(...)`: manual optax update loop mirroring the constant/armijo path — mini-batch via `batch_rng`, theta grads from the configured `GradientMethod` (all estimators work), `grad_norm_tol` early stopping, per-step trace recording; deterministic given the gradient stream, so no new seed stream is needed
  - `optax.lbfgs` is intentionally unsupported: its linesearch requires a JAX-traceable value_fn, which NumPy objectives cannot provide; acceptance floors on optax rules go through the existing penalty/Lagrangian objective paths

#### Experiment Layer (`src/experiments/`)

- **`src/experiments/config.py`**
  - `ExperimentConfig`: frozen dataclass with extensive `__post_init__` validation
  - Primary fields: `objective` (theta objective) and `theta0` (initial theta)
  - `compute_backend`: `"numpy"` by default; `"jax"` swaps GLM training callbacks to the fixed-batch JAX prepared objective for parity/speed experiments across `first_order`, `finite_difference`, `gauss_stein`, `spsa`, and `stein_difference`; it supports `step_rule="trust-constr"` (SciPy driver) or the optax rules `"optax-adam"` / `"optax-sgd"`; JAX runs require `batch_size=None`
  - `x_fixed: np.ndarray | None = None`: when set, runner uses this 2D array as state batch instead of sampling from N(0, I)
  - `x_fixed_row_indices: np.ndarray | None = None`: source acceptance-CSV row positions for `x_fixed`; real-data configs pass this so observed-`U` reporting uses the same selected rows
  - `train_fraction` / `test_fraction`: deterministic run-level split fractions over selected rows; they must sum to `1.0`, `train_fraction` must be positive, and optimizers fit on train rows only
  - Objective/policy wiring is explicit; configs pass a concrete theta-level objective instance
  - `batch_size: int | None = None` enables stochastic mini-batch optimization when set
  - `acceptance_floor` can be enforced directly with `step_rule="trust-constr"` or via the smooth penalty path using `acceptance_penalty_weight` / `acceptance_penalty_temperature`
  - `lagrangian_lambda` enables the scalarized model-based target $$J(\theta) + \lambda(\text{floor} - \bar{a}(\theta))$$ on unconstrained step rules; experiment summaries still report the raw objective $$J(\theta)$$
  - `CorrectnessSpec`: controls how "true" gradients are computed (`"exact"`, `"denoised_exact"`, `"numdiff"`, `"none"`); `denoised_exact` unwraps the full `base_objective` chain to the innermost clean objective, so it references the true first-order gradient through any deterministic wrapper stack (e.g. `NoisyObjective(BiasedObjective(base))`), not just a single `NoisyObjective`
  - `verbose: bool = False` controls terminal output of per-step metrics
  - Preset-composition helpers: `make_*_objective`, `make_softmax_policy`, `make_model_based_objective`,
    `canonical_training_block`, `canonical_runtime_block`, and `build_experiment_config`

- **`src/experiments/configs/`** (preset registry)
  - `__init__.py`: `get_config(name, overrides=None)` and `list_configs()` registry. Two tables: `_FACTORY_BASES` maps a preset name to `(factory, base payload)` — factories accept objective-specific axes before standard `ExperimentConfig` overrides — and `_MODULE_BASES` maps a name to a module exposing `CONFIG`. Add a factory-backed preset by adding one `_FACTORY_BASES` row
  - `synthetic_ladder.py`: `build_synthetic_ladder_config(rung=..., dimension=..., function_seed=..., function_params=...)` builds ladder presets over `SYNTHETIC_LADDER` rungs (registry names `synthetic_quadratic_base`, `synthetic_smoothed_nonconvex_base`); defaults to `step_rule="l-bfgs-b"` (the rungs are pure NumPy — do not default these to an optax rule, which drags JAX into every ladder run and test), `theta0=None` (drawn from the theta seed stream), and estimators `first_order`/`finite_difference`/`spsa`/`stein_difference` — `gauss_stein` is excluded by default (one-sided score estimator, too high variance) and `stein_difference` runs in its two-sided theta-space mode; `perturbation_space="u"` and stub rungs are rejected with clear errors
  - `real_data_factory.py`: `build_real_data_config(...)` centralizes GLM/XGB artifact loading, row selection, policy construction, feature-order overrides, softmax action-bound overrides, policy-side no-PCA preprocessing, GLM-only `u_coef` acceptance overrides, acceptance-floor modes, estimator defaults, and theta initialization; omitted or `None` `n_samples` uses all complete eligible rows, while an integer `n_samples` samples without replacement
    - `loss_source="observed"` is an override axis that appends `Y_G_Loss` to the fixed real-data frame and configures `ModelBasedObjective` to use it as the loss term; default `"predicted"` keeps the artifact loss model
  - `fixed_regression_base.py`: base fixed-regression config (4D, L-BFGS-B step rule, W&B enabled)
  - `planted_logistic_base.py`: planted logistic base config (3D, L-BFGS-B step rule, 5000 steps, u*=1.1)
  - `zeroth_order_proof_base.py`: one-dimensional constant-step NumPy preset
    with fixed `theta0=[1]` for finite-difference/Stein proof checks
  - `real_data_linear_base`: canonical linear-family base built by `real_data_factory.py`; `real_data_glm_base` remains a compatibility preset name
    - `compute_backend="jax"` keeps `step_rule="trust-constr"` and swaps supported GLM training callbacks to the fixed-batch JAX prepared objective; use with constant/linear/softmax policies, finite materializable linear/softmax feature maps, and supported estimators `first_order`, `finite_difference`, `gauss_stein`, `spsa`, and `stein_difference`
  - `real_data_xgb_base`: registry-only base built by `real_data_factory.py`; supports the same override axes, with XGB defaults excluding `first_order`
  - `real_data_monotone_spline_xgb_base`: NumPy-only canonical wrapper family over XGB acceptance/loss; uses all complete rows, cached spline derivatives for 200 profiles, raw-XGB fallback elsewhere, and action bounds `[0, 0.16]`
  - `config_template.py`: copy-first scaffold with `None` placeholders for all `ExperimentConfig` fields plus objective/correctness parameter blocks; not registered as a runnable preset

- **`src/experiments/initialization.py`**
  - `objective_theta_dim(objective, state_dim)`: resolves an objective-owned theta dimension before falling back to policy dimensions
  - `random_theta0(state_dim, policy, rng, parameter_dim=None)`: generates random initial theta with an optional objective-owned dimension

- **`src/experiments/correctness.py`**
  - `TrueThetaGradFn`: callable type alias for theta-gradient diagnostics
  - `resolve_true_grad_theta_fn(objective, correctness)`: resolves the "true" theta-gradient function from correctness spec
  - Uses `optimization.helpers.finite_difference_theta_grad(...)` for correctness-mode numerical theta gradients

- **`src/experiments/run.py`**
  - `run_experiment(config, step_reporter)`: main runner; uses `config.x_fixed` as state array when set, otherwise samples from N(0, I); applies the train/test split after row selection/sampling; runs enabled estimators on train rows; evaluates final objectives and optional policies on train/test rows; returns `ExperimentResult` (pure computation, no I/O)
  - Policy-free objectives support theta-space estimators and objective/theta reporting; action-only constant estimators, u-space perturbations, and constant-u baselines remain policy/action capabilities
  - Owns estimator dispatch through `_ESTIMATOR_ORDER` / `_ESTIMATOR_SPECS`, which map enabled estimator keys to `optimization.solvers` wrappers
  - `enabled_estimators` may include `"constant"`, which optimizes a one-scalar `ConstantPolicy` copy of the configured objective; `constant_u_baselines` remains fixed-action evaluation only
  - `compute_backend="jax"` converts supported GLM train batches to `JaxPreparedGLMObjective` before optimizer execution and requires `trust-constr` with full batches; `NoisyObjective(ModelBasedObjective(...))` is unwrapped, prepared as JAX GLM, and re-wrapped for zeroth-order noisy value queries

- **`src/experiments/paths.py`**
  - `results_root()`: lazy shared external results root, using `GENERALI_RESULTS_ROOT` when set and otherwise `~/projects/generali-pricing/results`; do not derive output defaults from `cwd` or `__file__`

- **`src/experiments/execution.py`**
  - `default_reporter_stack(config, *, json_reporter=None, include_plots=True)`: single source of truth for the reporter stack ordering (`PolicyArtifactReporter` before `JsonReporter`, plots before W&B upload); pass `json_reporter` to swap in a custom `JsonReporter` (e.g. seed sweeps' per-seed summary target) in the same slot and `include_plots=False` to drop the `PlotReporter`. `sweep_utils._seed_reporter_stack_factory` delegates here instead of re-hardcoding the order
  - `execute_experiment_run(name, config, runs_root=None, run_metadata=None, ...)`: creates `RunContext`, runs `run_experiment(...)`, finalizes reporters, and returns `ExecutedRun` with the result and output context; omitted `runs_root` uses `results_root()`

- **`src/experiments/launch.py`**
  - Shared local/Slurm orchestration seam for launch-aware entry points. Scripts define a `LaunchPlan` with explicit task decomposition (`run_task(index, context)`), optional serial `run_all(...)`, and optional `collect(...)`; the launcher owns `--launch auto|local|slurm`, `--array`, `--array-max-parallel`, `--task-index`, `--sweep-id`, Slurm parent/child branching, JAX GPU preflight for task jobs, task-record JSONs, and collector execution
  - Array mode never receives an opaque sweep loop: each Slurm array child resolves `SLURM_ARRAY_TASK_ID` and calls exactly one `run_task`. Local `--task-index N` uses the same task path for debugging
  - `LaunchPlan.runs_root` defaults to the shared external `results_root()` when unset; array task records live under `results/<project>/sweeps/<sweep-id>/tasks/task_<idx>.json`; collectors should read these records and rebuild aggregate CSVs/plots from normal per-task summaries or payloads

- **`src/experiments/slurm.py`**
  - Low-level ORCD Slurm adapter for launch-aware entry points; lightweight run-spec inspection selects a CPU or GPU profile before expensive config/data loading
  - NumPy-only runs auto-submit to `mit_normal` with CPU/memory/time resources; any explicit `compute_backend="jax"` run auto-submits to `mit_normal_gpu` with `--gres=gpu:l40s:1`
  - Supports single-job submissions, Slurm arrays via `SlurmArraySpec`, and dependent collector jobs (e.g. `afterany:<array_job_id>`). Slurm logs go under `results/slurm/%x-%j.out` by default (from the shared external `results_root()`); child jobs rerun the same entry point with `--no-sbatch`, activate `simulation_env`, export checkout-local `src` on `PYTHONPATH`, and require JAX GPU availability for JAX task jobs

- **`src/experiments/sweep_utils.py`**
  - `expand_override_grid(...)`: cartesian product of override values
  - `apply_config_overrides(...)`: validates and applies top-level `ExperimentConfig` overrides
  - `expand_sweep_overrides(...)`: pure `(variant_name, override_dict)` expansion (no `get_config`), so callers can merge a per-seed `seed_setup` into overrides before the config is built (required to reach the real-data factory)
  - `generate_sweep_runs(...)`: expands a base preset into named sweep variants; accepts either `override_grid` (cartesian product) or an explicit `override_list` of per-run override dicts; real-data override grids may include factory axes such as `policy_kind` and `constraint_mode`; either override form may include an `_run_name` key to set an explicit run name instead of the derived display name
  - `run_sweep(...)`: **canonical seed-aware sweep.** Replicates every variant across `run_seeds`, building each run's `SeedSetup` with `replicate_seed_setup(seed, anchor_seed, vary=..., fixed=...)`; by default `vary=("theta",)` keeps data/split/noise identical across replicates and only reinitializes policy `theta`. Per-seed runs share one variant folder (`summary-seed-<seed>.json` at the variant root, heavy artifacts under `seeds/seed-<seed>/`); writes per-variant and cross-variant aggregate error-bar plots plus `seed_grid_summary.csv`. Returns `SweepResult(project_dir, run_results, summary_rows)`. A plain seed sweep is the no-axis case (`override_list`/`override_grid` omitted). **Pitfall:** with `vary=("theta",)` the stochastic estimators (`stein_difference`/`spsa`/`gauss_stein`) reuse one perturbation stream across replicates, so their error bars capture init sensitivity only; add `"optimizer"` to `vary` to also capture estimator stochasticity.
  - `run_preset_sweep(...)`: legacy single-seed axis sweep; same `override_grid`/`override_list` signature as `generate_sweep_runs(...)`; executes variants through `execute_experiment_run(...)` and returns `SweepRunResult` records (each now also carries `run_seed`, `None` for single-seed sweeps)

- **`src/experiments/manifest.py`**
  - Manifest parser/planner for reusable sweep orchestration. It validates the
    explicit JSON contract, expands `matrix`/`variants` into named override
    payloads, writes `EXPERIMENT.md`, verifies contracts and skips completed variants,
    delegates actual optimization to `sweep_utils.run_sweep(...)`, and rebuilds
    project-level `seed_grid_*.csv` plus `derived_metrics.csv` from saved
    `summary-seed-*.json` files; optional `reporting` recipes run during
    collection under the same manifest contract
  - Truth sources are intentionally narrow: `clean_base_objective` strips
    objective modifications before looking for known optimum metadata, while
    `summary_json` requires an explicit path and estimator and compares learned
    theta against that saved reference

- **`src/experiments/provenance.py`**
  - Shared SHA-256 records for files, arrays, and generated artifacts; use these
    helpers instead of defining report-specific hash formats

- **`src/experiments/policy_capacity.py`**
  - Dedicated GLM/XGBoost capacity runner. It binds the shared 200-customer
    cohort, train-only policy standardization, additive Chebyshev degree ladder,
    sweep-local widened XGBoost curve cache, split-task outputs, cross-model
    evaluation, confidence-interval collection, and policy-state sidecars.
  - `reporting.visualization` owns its four canonical plot families, each saved
    as separate GLM and XGBoost PDFs. Capacity plotting emits PDF only, never
    PNG or other raster previews. The primary axis is policy parameter count,
    and acceptance is CSV-only diagnostics.
  - `manifests/policy_capacity_glm_xgb_u_0_0p16.json` is the matched
    restricted-range replication: it keeps the cohort, splits, degree ladder,
    and acceptance floor fixed, constrains `u` to `[0, 0.16]`, and initializes
    the bounded softmax policy at the finite midpoint `u=0.08`.
  - `manifests/policy_capacity_xgb_u_0_0p16_degree_32.json` is the XGBoost-only
    overparameterized extension. It retains the 50/50 splits and full
    low-degree curve, then continues through degree 32 (609 parameters).

- **`src/experiments/policy_lcb/`**
  - Reusable policy-LCB module with shared Gaussian quantiles, coverage/oracle
    diagnostics, result serialization, seed-array launch dispatch, and five
    adapters. `experiments.finite_policy_lcb` is a compatibility alias for the
    finite adapter, including private monkeypatch/test behavior.
  - The finite adapter preserves the Proposition 11.2 construction
    $$V^\pi=\pi$$ and $$\widehat V^\pi=\pi+\pi Z^\pi$$ over eleven policies,
    with independent policy noise, Bonferroni coverage, and exact exhaustive
    selection. Its manifest and result tree are unchanged.
  - The continuous adapter uses $$\Pi=[0,1]$$ and one scalar $$Z_s$$ shared by
    every policy. Its manifest-configurable true-value curves include the
    identity endpoint fixture and the primary concave quadratic
    $$V(\pi)=5\pi-5\pi^2$$. It minimizes the convex negative LCB with projected
    first-order, finite-difference, and Stein-difference updates from paired
    starts, records exact analytic gaps, and writes per-seed JSON/trajectory
    leaves plus cross-seed median/IQR and mean/bootstrap-CI plots.
  - The `finite_grid_variable_lcb` adapter in `finite_grid.py` exactly maximizes
    a concave quadratic surrogate over a manifest-defined dense grid. It pairs
    one independent Gaussian vector across uncertainty centers, noise scales,
    Bonferroni/pointwise calibrations, and nominal/uniform/variable selectors;
    writes replayable seed JSONs and raw/summary CSVs; and renders aggregate
    validity, tightness, optimizer-protection, regret, and center-sweep plots.
    The uncertainty center is the minimum-width point and remains distinct from
    the true optimum and deterministic penalized target. Its independent
    Gaussian coordinates exist only on the manifest grid; connected plot lines
    are visualization only and do not define a continuous stochastic process.
  - The `continuous_gp_variable_lcb` adapter in `continuous_gp.py` evaluates an
    exact finite-rank Fourier GP formula at every real-valued query. It uses a
    Bonferroni covering net plus an analytic coefficient-norm smoothness
    remainder for one seed-independent continuum-wide band, and certifies
    nominal/LCB global reference values by scalar branch-and-bound. All 2,000
    GP paths receive reference metrics; the predeclared first 200 also run
    projected first-order, central finite-difference, and 64-sample antithetic
    Stein-difference trajectories. ZO probes use the documented real-line
    analytic extension while iterates remain in `[0,1]`.
  - `continuous_gp_core.py` is the pure in-process seam shared by both Fourier-GP
    adapters. It owns the analytic path/uncertainty formulas, decomposed
    landscape, covering-net inversion, shape-ratio and weighted-supremum
    certificates, and scalar branch-and-bound. `continuous_gp.py` retains the
    §3.6.6 manifest/reporting adapter and its compatibility landscape interface.
  - The `continuous_gp_regret_decomposition` adapter in
    `continuous_gp_decomposition.py` separates `(c_f, m_f)` from `(c_E, m_E)`,
    de-duplicates overlapping one-axis/factorial conditions, evaluates all 200
    paired Fourier paths, and stores raw plus best-of-three finite-difference and
    Stein checkpoints. `continuous_gp_decomposition_reporting.py` reads the
    saved results and writes coverage/decomposition/model summaries and the five
    predeclared plots without rerunning optimization.
  - Continuum-wide coverage uses $$q_\delta=\Phi^{-1}(1-\delta/2)$$ because the
    shared error process has rank one: the event for every positive policy is
    the same event $$|Z_s|\le q_\delta$$. Continuity alone does not remove
    multiplicity; a policy-varying Gaussian process would require a supremum or
    policy-class complexity bound.
  - Continuous problem noise varies across run seeds; the separate Stein stream
    is deliberately fixed across seeds/deltas/starts, and the reporting seed
    controls bootstrap intervals only.

- **`src/experiments/sweep_reporting.py`**
  - Aggregate sweep-output helpers for recurring scripts: timestamped aggregate directories, final estimator row collection for scalar config sweeps, CSV writing, and standard action/acceptance plus Pareto frontier plots
  - Cross-seed aggregation (home of the generalized `seed_repeats._summary_rows`): `collect_seed_grid_final_rows(...)` / `aggregate_seed_grid_rows(...)` group per-(variant, estimator) finals to mean/std/min/max over seeds; `write_seed_grid_outputs(...)` writes `seed_grid_finals.csv` + `seed_grid_summary.csv` and the aggregate error-bar plots; `objective_traces_by_estimator(...)` groups per-seed traces for loss-band plots
  - Simple sweep scripts should call this module instead of carrying local `_write_rows`, timestamp-dir, and private plotting-helper logic

- **`src/experiments/sensitivity_buckets.py`**
  - `median_observed_u(...)`: computes the median historical `U` over complete eligible rows
  - `glm_price_sensitivity_scores(...)`: scores rows by local GLM acceptance sensitivity $$|d p_{accept}(x, u_{ref}) / du|$$
  - `glm_price_derivative_matrix(...)`: vectorized customer-by-`u` signed GLM derivative matrix $$d p_{accept}(x, u) / du$$
  - `glm_price_sensitivity_matrix(...)`: vectorized customer-by-`u` GLM sensitivity matrix for action-grid diagnostics
  - `split_sensitivity_tertiles(...)`, `build_glm_sensitivity_buckets(...)`: split eligible rows into low/medium/high sensitivity buckets for bucketed real-data experiments

- **`src/experiments/policy_pca_grid.py`**
  - `PolicyPcaGridSpec`: configuration for the unconstrained GLM policy PCA-dimensionality grid
  - `run_policy_pca_grid(...)`: runs `pca_dim x policy_class x seed` conditions with configurable policy-side preprocessing while preserving raw-`x` black-box calls; policy classes include constant, linear/quadratic/third/fourth-order `LinearPolicy`, matching `SoftmaxPolicy` variants, and MLP
  - `write_policy_pca_outputs(...)`: writes aggregate finals/traces CSVs, summary markdown, PCA/richness-gap plots, and final `u`/acceptance spread plots

- **`src/experiments/results.py`**
  - `OptimizationTrace`: per-step trace with optional u values, objective values, gradient estimates, optional theta values, step sizes, and model-based mean-acceptance diagnostics
  - `EstimatorResult`: final theta, optional u, value, wall-clock time, and optional acceptance-constraint diagnostics
  - `PolicyEvaluation`: final objective metrics on a split plus optional mean/quantile u and acceptance/loss/revenue diagnostics
  - `ExperimentResult`: full result including config, train samples in `x_samples`, optional `x_test`, split row/index metadata, traces, final train/test policy metrics, and optional u_star

- **`src/experiments/seeds/`** (package; replaces the former `seeding.py` module)
  - `streams.py`: seed primitives — `SeedSetup`/`ResolvedSeedSetup`, `resolve_seed_setup(...)` (legacy configs without `seed_setup` use `ExperimentConfig.seed` for every stream; explicit `SeedSetup` derives omitted streams from `run_seed`), `derive_seed`, `rng_from_seed`, and `optimizer_rngs(...)` (order-independent per-estimator batch and gradient RNGs from `optimizer_seed`)
  - `replicate.py`: seed-vary policy — `SeedStream` literal, `validate_vary(...)`, and `replicate_seed_setup(run_seed, anchor_seed, *, vary=("theta",), fixed=None)` which pins non-`vary` streams to `anchor_seed` and follows `run_seed` for `vary` streams (`vary=("all",)` leaves streams unset; `fixed` pins a stream). This is the single source of truth for "what varies across replicates"; `run_sweep` and `seed_repeats` both use it
  - `__init__.py`: re-exports the full public seed surface; import from `experiments.seeds`

- **`src/experiments/seed_repeats.py`**
  - `SeedRepeatSpec`: repeated-run orchestrator over explicit seed streams; default varies only `optimizer_seed` while fixing data/split/theta/noise to the first run seed. `seed_setup_for_repeat(...)` now delegates to `replicate_seed_setup(...)`
  - `run_seed_repeats(...)`: runs a preset once per `run_seed`, writes normal per-run outputs plus `seed_repeats.csv` and `seed_repeats_summary.csv`. Prefer `sweep_utils.run_sweep(...)` for new seed-aware sweeps

- **`src/experiments/policy_validation.py`**
  - Shared optimizer-independent final evaluation helpers; `evaluate_policy` always reports objective metrics and adds action metrics only when the objective has a policy

- **`src/experiments/policy_artifacts.py`**
  - `PolicyArtifact`: reloadable trained-policy object saved as `policies/<estimator>/policy.json` plus `arrays.npz`
  - Separates policy input preprocessing (`raw x -> z`, including artifact preprocessing and optional policy-side whitening/PCA) from policy feature mapping (`z -> varphi(z) -> phi(z)`)
  - Persists theta, train/test/all CSV row bindings, objective/model metadata, policy head/feature-map specs, and full fitted policy-side preprocessing arrays
  - `load_policy_artifact(...).predict_u(split="train")` and `.evaluate(split="train")` rerun validation without optimizer training

- **`src/experiments/reporting/`**
  - `context.py`: `RunContext` and `create_run_context(...)` output-directory helpers; omitted `runs_root` uses `results_root()`, normal run leaves are flat `<slug>__<timestamp>`, caller-fixed `run_dir` is used verbatim for per-seed replicates, and optional `run_metadata` is carried into summaries
  - `base.py`: `StepReporter`, `Reporter`, and `ReporterStack` interfaces/composition
  - `console.py`: `ConsoleReporter` terminal output; per-step output controlled by `verbose`
  - `step_logger.py`: `FileStepLogger` writes per-step metrics to `plots/optimization/steps.csv`
  - `artifacts.py`: `PolicyArtifactReporter` writes reloadable trained-policy artifacts before `JsonReporter` records their relative paths
  - `json_summary.py`: `JsonReporter` and `build_summary_payload(...)` write `summary.json`, including estimator-level `train` and optional `test` policy metric blocks plus a `preset` block when `run_metadata` is set; `JsonReporter(summary_name=..., summary_dir=...)` parameterizes the filename/location so seed sweeps write `summary-seed-<seed>.json` at the variant root
  - `plots.py`: `PlotReporter` generates optimization and policy diagnostics, writes per-plot timings, and caps model-based theta contour subsampling/grid sizes
  - `wandb.py`: `WandbReporter` uploads run summaries and generated artifacts to W&B when enabled
  - `recipes.py`: validates named manifest report specs and dispatches the
    completion-aware report registry; `real_data_profit_dispersion` is the
    initial model-swappable recipe

#### Reporting Layer (`src/reporting/`)

- **`src/reporting/real_data.py`**
  - Resolves supported real-data model bundles by key, builds deterministic
    cohorts and prediction/profit matrices, and writes standard vector-PDF,
    CSV, and provenance outputs

- **`src/reporting/profit_dispersion.py`**
  - Shared population mean/standard-deviation and median/MAD summaries plus the
    canonical exact-spline anchor weights

- **`src/reporting/exact_spline_cache.py`**
  - Exact per-customer spline response cache with cohort, eligible-row,
    action-grid, and spline-weight identity checks

- **`src/reporting/logging.py`**
  - `log_step(method, step, u, value, ...)`: prints one step to console
  - `log_summary(result)`: prints full experiment summary to console

- **`src/reporting/visualization.py`**
  - `ESTIMATOR_STYLES`: color/label config per estimator
  - `plot_loss_curves(...)`: objective vs step; optional |u - u*| subplot
  - `plot_gradient_norms(...)`: true theta gradient norms; optional error subplot
  - `plot_step_sizes(...)`: per-step step sizes (log scale y-axis)
  - `plot_objective_u_slice(...)`: objective vs u grid (no gradient subplot)
  - `plot_theta_objective_contours(...)`: 2D contour plot with optimization paths; use adaptive linear/log/symlog color scaling when objective ranges make a single linear scale unreadable
  - `plot_comparison_objective_curves(...)`, `plot_comparison_u_curves(...)`, `plot_comparison_final_metric(...)`: aggregate policy-comparison plots; final metrics render as grouped bars by policy with estimator colors and policy hatching
  - Model-based real-data run plots under `plots/policy_train/` and `plots/policy_test/` include `final_summary_metrics.png`, `u_histogram.png`, `acceptance_histograms.png`, `delta_u_histogram.png`, `delta_u_by_sensitivity.png`, `objective_contribution_summary.png`, and per-estimator `u_acceptance/<estimator>.png` files with binned mean acceptance, customer-level acceptance-vs-`u` scatter, and raw objective contribution histograms
  - Public `plot_sweep_tradeoffs(...)` and `plot_sweep_pareto_frontier(...)` power generic sweep frontier plots; lambda-specific wrappers call these helpers
  - Seed-aggregated error-bar plots for `run_sweep`: `plot_seed_grid_metric_bars(...)` (grouped bars per variant with `yerr` across seeds), `plot_seed_grid_frontier(...)` (mean acceptance vs mean objective with `xerr`/`yerr`), and `plot_seed_loss_bands(...)` (mean objective-vs-step with a +/- std band); consume `aggregate_seed_grid_rows(...)` output / per-seed traces
  - `select_theta_axes_max_variance(...)`: picks the two theta axes with highest variance for contour plots

### Entry Point (`main.py`)

- Reads `RUN_CONFIGS` list; entries may be a config name or `(config_name, overrides)` tuple passed to `get_config(config_name, overrides=overrides)`
- Builds a `LaunchPlan` with one task per `RUN_CONFIGS` entry. `python main.py` defaults to `--launch auto`, which submits through `src/experiments/launch.py`/`slurm.py` when outside Slurm; use `--launch local` or `--no-sbatch` for intentional local/debug execution
- `python main.py --launch slurm --array` submits one Slurm array task per `RUN_CONFIGS` entry; without `--array`, all configs run serially in one job/current process
- `main.py` prepends its checkout-local `src` directory to `sys.path`, and Slurm child jobs export the submitting checkout's `src` on `PYTHONPATH`, so worktree runs do not accidentally import the canonical checkout's editable install
- CPU-only specs submit to ORCD `mit_normal`; specs with `compute_backend="jax"` submit to `mit_normal_gpu` with one L40S GPU and fail fast if JAX reports only CPU in the child job
- For each config spec: delegates the run lifecycle to `experiments.execution.execute_experiment_run(...)`, which creates `RunContext`, assembles the default `ReporterStack`, calls `run_experiment()`, finalizes reporters, and stores preset/override metadata in `summary.json`
- All I/O is handled by reporters, not by the runner
- `scripts/run_experiment_manifest.py` is the default reusable sweep entry point.
  It loads a JSON manifest, uses the manifest's explicit launch policy as the
  default `LaunchPlan`, maps `launch.array: "variant"` to one task per variant,
  and maps `launch.array: "none"` to one serial task. Generic tasks reject
  `--force` on completed variants; `--runs-root` selects a fresh result revision.
  Archived policy-LCB kinds use the scratch dispatcher; see
  `scratch/retired_experiments/README.md` and its relocation records.
  `kind: "policy_capacity"` routes through the condition-array capacity plan,
  where each task runs one split/model/degree fit and the collector writes
  sweep-level CSVs and PDFs.
- `scripts/run_sweep.py` is a minimal generic seed-aware preset sweep launcher around `experiments.sweep_utils.run_sweep(...)`. It accepts a base preset plus JSON override mapping/list/grid inputs, optional seed-vary/fixed-stream arguments, and `--requires-jax` to force the GPU Slurm profile. It should stay experiment-agnostic; dedicated scientific grids belong in their own scripts.
- `scripts/run_noisy_glm_theta_variance_sweep.py` runs the all-data trust-constrained GLM noisy-objective sweeps on GPU/JAX. It defaults to the saved first-order no-noise truth summary at `results/real_data_glm_base__20260706_124627/summary.json`, centers heteroskedastic noise at that run's final mean `u`, sweeps theta starts along the real initialization-to-truth line by L2 distance, sweeps homoskedastic/heteroskedastic noise variance for zeroth-order estimators, writes `noisy_glm_theta_variance_finals.csv` / `noisy_glm_theta_variance_summary.csv`, and regenerates theta-distance/objective-gap plots per grid project.
- `scripts/run_glm_u_coef_sweep.py` runs the softmax/no-PCA/trust-constr GLM setup over 200000 sampled rows and `u_coef in {-4, -5, -8, -10, -20}`, keeps per-run distribution plots enabled, and writes aggregate `glm_u_coef_sweep.csv` plus frontier plots under `results/glm-u-coef-sweep/u_coef_frontier_<timestamp>/`. It is launch-aware but defaults to local execution; `--launch slurm --array` runs one `u_coef` value per array task and a dependent collector combines row payloads into the existing frontier outputs
- `scripts/run_glm_softmax_alpha_sweep.py` runs the trust-constrained softmax/no-PCA/linear-feature GLM setup over symmetric action bounds `[-alpha, alpha]` for `alpha in {0.5, 0.4, 0.3, 0.2, 0.15, 0.125, 0.1, 0.075}`, saves normal per-alpha policy artifacts, and writes aggregate final objective/profit plots plus artifact-replayed acceptance-threshold and per-alpha `u`-bin expected-profit summaries under `results/glm-softmax-alpha-sweep/alpha_sweep_<timestamp>/`. It is launch-aware; `--launch slurm --array` runs one alpha per array task and a dependent collector combines final-row payloads plus artifact-replayed bin summaries into the existing aggregate outputs
- `scripts/run_glm_sensitivity_bucket_experiment.py` buckets all complete eligible GLM rows into low/medium/high local price-sensitivity tertiles at median observed `U`, runs the softmax/no-PCA/trust-constr GLM setup on every row in each bucket, keeps per-run distribution plots enabled, and writes aggregate `glm_sensitivity_bucket_experiment.csv` plus comparison plots under `results/glm-sensitivity-buckets/sensitivity_bucket_summary_<timestamp>/`. It is launch-aware; `--launch slurm --array` runs one bucket per array task and the collector recomputes bucket definitions for plots
- `scripts/run_glm_reference_elasticity_bucket_experiment.py` repeats the GLM bucket experiment for reference actions `u_ref in {-0.1, 0.1, 0.2, 0.3}`, ranks rows by elasticity magnitude at each reference action, runs only `first_order`, annotates summary charts with average bucket elasticity magnitude, and writes per-reference summaries under `results/glm-reference-elasticity-buckets/`. It is launch-aware; `--launch slurm --array` runs one `(u_ref, bucket)` pair per array task
- `scripts/plot_glm_sensitivity_distribution.py` computes GLM customer elasticities $$d p_{accept}(x, u) / du$$ over a default `u in [-0.3, 0.3]` grid, writes a mean/quantile elasticity-by-`u` curve, selected-`u` elasticity histograms for `{-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3}` with default `0.5-99.5%` x-axis clipping marked, and CSV summaries under `results/glm-sensitivity-distribution/`
- `scripts/plot_policy_acceptance_grid.py` loads a saved policy artifact, scores artifact-bound rows by mean absolute acceptance sensitivity over a simulated `u` grid and by predicted loss, randomly samples clients from low/medium/high tertiles for each score, and writes two three-panel client-level acceptance-curve plots plus `sampled_clients.csv` under `results/policy-acceptance-grid/`; omit `--seed` to resample clients each run
- `scripts/plot_saved_acceptance_floor_frontier.py` re-plots acceptance-floor Pareto frontiers from a saved `acceptance_floor_sweep.csv` (or the latest matching frontier directory) without rerunning optimization; defaults to `first_order` and writes estimator-suffixed Pareto PNGs
- `scripts/query_acceptance_at_u.py` loads a config preset or default GLM/XGB model type and reports mean acceptance for supplied or evenly sampled constant `u` values without running optimization; writes acceptance-curve and historical-`U` rug plots under `results/acceptance_queries/` by default and optionally writes `u,n,mean_acceptance` CSV output
- `scripts/evaluate_historical_policy_objective.py` reads a saved run `summary.json`, reconstructs selected CSV row positions from full-eligible mode or seed/`n_samples`, prints the estimator theta used, and evaluates final policy prices under historical acceptance `1 - is_churn` and observed `Y_G_Loss`; writes aggregate `summary.json` and row-level `per_row.csv` under `historical_policy_objective/<estimator>/`
  - Prefer `--policy-artifact results/.../policies/<estimator>/policy.json` for new runs; `--summary-json` remains a legacy fallback for outputs created before policy artifacts existed
  - Supports `--objective model` to replay the trained model objective and `--objective historical` for the observed-outcome diagnostic; both support `--split train|test|all`, where `all` means all selected run rows before splitting
  - `--u-source historical --acceptance-source historical|model --technical-price-source historical|model` runs script-only historical-`U` diagnostics without optimized policy actions; `--model-type glm|xgb` selects deterministic complete eligible rows unless `--summary-json` is supplied to reuse a saved run sample; `--acceptance-model-historical-u` is a shortcut for model acceptance plus historical technical price
- `scripts/run_policy_pca_grid.py` runs the GLM policy PCA-dimensionality grid over configured PCA dimensions and policy classes `(constant, linear, quadratic, third_order, fourth_order, softmax_linear, softmax_quadratic, softmax_third_order, softmax_fourth_order, mlp)`; unconstrained is default, `--constrained` uses `trust-constr` with the observed GLM acceptance floor and a 500-step default cap; outputs aggregate CSVs, summary markdown, and headline/spread plots under `results/policy-pca-grid/`; prints per-condition progress by default and supports `--quiet`. It is launch-aware; `--launch slurm --array` runs one `(pca_dim, policy_class, seed)` condition per array task and the collector writes combined grid outputs
- `scripts/benchmark_optax_vs_trust_constr.py` benchmarks SciPy minimize against the optax step rules: a planted-logistic group (theta dim 200 LinearPolicy; L-BFGS-B vs `optax-adam`/`optax-sgd`) and a real-data GLM group on the fixed JAX prepared batch (trust-constr with the observed acceptance floor vs optax rules on the smooth-penalty formulation of the same floor). Writes `benchmark.csv` under `results/optax-benchmark/`. On shared CPU nodes pin `OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS` (and `JAX_PLATFORMS=cpu` off-GPU) — JAX import plus OpenBLAS thread oversubscription inside a CPU-limited slice can slow NumPy matmuls by orders of magnitude and wash out solver timings
- `scripts/benchmark_experiment_speed.py` benchmarks GLM analytical acceptance vs sklearn `predict_proba`, Stein-difference gradient timing/call counts, repeated objective-cache behavior, and full-vs-subsampled contour grid timing; use it to quantify whether performance changes speed up real-data diagnostics without relying on flaky pytest time thresholds
- `scripts/prepare_runtime_model_artifacts.py` exports the selected CV folds into the date-free `linear/` and `xgb/` runtime files, rebuilds the 200-profile monotone curve cache against the exported XGB acceptance model, records provenance metadata, and optionally prunes every non-canonical runtime artifact

## Known Issues and Dead Code

These are documented here so agents can account for them and clean them up
when appropriate.

### Ladder rungs 3-4 are unimplemented stubs

`PiecewiseConvex` and `PiecewiseNonconvexDoubleWell` in
`src/objective/objectives/synthetic/ladder.py` carry seeded construction and full
field validation, but `_f` / `_grad_f` / `min_kink_distance` raise
`NotImplementedError`. They are deliberately retained for later implementation;
intended formulas are in MATH.md 3.7.3 / 3.7.4. `build_synthetic_ladder_config`
rejects them, and `test_stub_rungs_raise_until_implemented` fails once they are
implemented, forcing them into `IMPLEMENTED_SYNTHETIC_LADDER` and thereby into the
shared contract tests. Their validation logic is unexercised and may need revising
when the math lands.

### Objective serialization is only half-collapsed

`_objective_to_dict` in `src/experiments/config.py` now raises instead of falling
back to a bare `{"type": ...}` (which silently dropped the parameters a saved run
needs to rebuild its objective), and the ladder owns `to_dict()`/`from_dict()`.
The rest is still an isinstance ladder in `config.py`, composed with three more —
`_policy_to_dict`, `_noise_to_dict`, `_action_bias_to_dict`. Finishing the collapse
means pushing `to_dict()` onto `Policy` (5 classes), `FeatureMap` (5),
`ObjectiveNoise` (3), and `ActionBias` (2), because objectives live in `objective/`
and cannot import from `experiments/`. Deferred as its own change.

### Deferred removals — verify blast radius before acting

Three removals were scoped and then deliberately deferred. In each case the
*preset* looked dead while the underlying object was load-bearing; measure both
before deleting.

- **`planted_logistic`** — `planted_logistic_base` is the `BASE_PRESET` for four
  archived noise/bias drivers in `scratch/retired_experiments/noise_and_bias/`, the
  canonical example in `experiments/manifest.py` docs/tests, and a fixture in ~17
  test files. `run_support_bias_noise_grid.py` also rebuilds
  `PlantedLogisticObjective` from saved `summary.json` configs, so removing it
  makes existing saved runs unscorable.
- **`fixed_regression`** — `FixedRegressionObjective` is constructed as the fixture
  in ~20 test files across `tests/optimization/`, `tests/reporting/`, and
  `tests/experiments/`. It and `planted_logistic` are the only policy-based
  objectives that need no data artifacts; removing both would leave the entire
  policy/action layer testable only via `generali/` objectives that require
  gitignored artifacts.
- **`real_data_xgb_base`** — removing the preset alone leaves a half-state:
  `build_real_data_config(model_type="xgb")`, `FEATURE_COLS_XGB`, and
  `src/data/models/xgb/` all remain, reachable from the factory but not the
  registry. It also changes what `scripts/query_acceptance_at_u.py --model-type xgb`
  reports (raw XGB over all eligible rows vs. a spline approximation over 200 rows
  on `[0, 0.16]`), and several tests assert raw-XGB behavior the spline does not
  share (`u_coef` rejection, `first_order` exclusion). A real removal spans preset +
  factory + loader + artifacts + tests.

### The full test suite cannot run on a login node

Tests that initialize JAX abort in `make_cpu_client` on CPU-limited login nodes.
This is environmental and reproduces on `main` (e.g. `tests/optimization/test_optax_step_rule.py`);
it is not caused by any recent change. Run the JAX-touching tests on a GPU node, or
exclude `tests/objective/test_jax_prepared_glm*`, `tests/optimization/test_jax_*`,
`tests/optimization/test_optax_step_rule.py`, and
`tests/experiments/test_noisy_objective_backend.py` when validating locally.

## Testing

- Add or update small, focused unit tests for each change.
- Keep tests deterministic with explicit seeds.
- Avoid plotting, filesystem I/O, or long-running simulations in tests.
- Prefer testing pure functions and small components.
- Keep tests fast.
- Tests are organized into subdirectories mirroring `src/`:
  - `tests/objective/` — objective, policy, and math utility tests
  - `tests/optimization/` — gradient estimator, step rule, and helper tests
  - `tests/data/` — loader and feature processor tests
  - `tests/experiments/` — config, runner, and sweep tests
  - `tests/reporting/` — visualization and logging tests
  - `tests/integration/` — end-to-end tests
- Tests for one-off or ad-hoc analysis scripts belong under `tests/scripts/`,
  mirroring the relevant `scripts/` filename or script domain.
- Place new tests in the subdirectory matching the module under test.

### Current Test Coverage

#### `tests/objective/`
| Test File | Area |
|---|---|
| `test_math.py` | `_sigmoid` stability, symmetry, monotonicity, derivative |
| `test_utils.py` | `_theta_grad_from_u_grad` chain rule, `optimal_u`, `_action_value_at_u` |
| `test_objective_models.py` | FixedRegressionObjective value and gradient correctness |
| `test_objective_batch.py` | Deterministic objective private batch helpers and `value_at_u` |
| `test_objective_package_exports.py` | objective package API exports remain importable |
| `test_planted_logistic_objective.py` | Planted logistic gradient at u_star and minimum |
| `test_synthetic_functions.py` | Synthetic ladder contract: seeded determinism, FD gradient parity (kink-aware), zero gradient at optimum, global minimality on random + adversarial probes, x_batch irrelevance, registry/stub guards, smoothed-nonconvex construction invariants, and that default-`depth_fraction` traps are genuine local minima while shallow ones are not |
| `test_objective_serialization.py` | Objectives serialize replayably: unregistered objectives raise instead of degrading to a bare `{"type": ...}`; ladder presets round-trip through `to_dict`/`from_dict`; changed constructions and factory-less instances are rejected |
| `test_package_boundary.py` | Enforces the objective seam: no module under `objectives/synthetic/` may import `data` |
| `test_biased_objective.py` | Deterministic linear/support action-bias wrapper value, action-gradient, theta-gradient, reporting, and serialization |
| `test_noise.py` | Gaussian noise adapters (homoskedastic + heteroskedastic keying, determinism, seed-stream wiring) and `NoisyObjective` behavior |
| `test_model_based_objective.py` | `value()`, `grad()` shape, `value_at_u()`, analytical vs FD grad agreement |
| `test_jax_prepared_glm_objective.py` | JAX prepared GLM value, per-row action-value hooks, gradient, policy-u, acceptance, and SciPy adapter parity |
| `test_policy_batch.py` | Policy batch `value/grad` shapes, bounds, and kind labels (incl. `MLPPolicy`) |
| `test_mlp_policy_grad.py` | `MLPPolicy.grad` matches per-coordinate FD Jacobian; `mlp_init_theta` symmetry-breaking |
| `test_jax_prepared_glm_objective.py` | JAX prepared GLM value, per-row action-value hooks, gradient, policy-u, acceptance, and SciPy adapter parity |
| `test_policy_preprocessing.py` | Policy-side standardization, whitening, PCA dimensionality, and transform validation |
| `test_policy_u_histograms.py` | Policy u-distribution visualization |
| `test_objective_modifications.py` | Objective modification composition, support-envelope formulas/gradients, serialization, and compatibility validation |
| `test_zeroth_order_proof_objective.py` | Strongly convex proof objective, theta-bias formulas/bounds, composition, and serialization |

#### `tests/optimization/`
| Test File | Area |
|---|---|
| `test_helpers.py` | `_clamp_theta`, `sample_indices`, `x_batch`, `finite_difference_theta_grad` |
| `test_gradient_methods_math.py` | Gauss-Stein, SPSA, Stein-Difference convergence; FD u-space vs theta-space; SPSA variance |
| `test_step_rules.py` | Armijo sufficient decrease, edge cases, input validation |
| `test_optax_step_rule.py` | Optax adam/sgd loop: convergence, determinism, sgd-vs-constant parity, JAX GLM penalty run |
| `test_finite_difference_gradient.py` | Finite-difference gradient accuracy and determinism |
| `test_gradient_resampling.py` | Gradient method resampling behavior |
| `test_jax_trust_constr_callbacks.py` | JAX prepared GLM callbacks and zeroth-order gradients match CPU prepared GLM under SciPy trust-constr |
| `test_optimization_class.py` | Class-based optimizer entry point and gradient-object behavior |
| `test_minibatch_stochasticity.py` | Mini-batch determinism and full-batch equivalence |
| `test_minimize_orders.py` | SciPy first/Gauss-Stein/Stein-difference/SPSA wrappers |
| `test_early_stopping.py` | grad_norm_tol early stopping |
| `test_trust_constr_constraint.py` | Trust-region constraint acceptance floor |
| `test_jax_trust_constr_callbacks.py` | JAX prepared GLM callbacks and zeroth-order gradients match CPU prepared GLM under SciPy trust-constr |

#### `tests/data/`
| Test File | Area |
|---|---|
| `test_data_loader.py` | `load_x_frame` shape/columns, model artifact types, U normalization, CSV column sets |
| `test_dataset_metadata.py` | Canonical dataset metadata matches CSV schema and artifact metadata |
| `test_feature_processor.py` | Centering, sphering, PCA whitening, inverse transform, categorical encoding |
| `test_model_artifact_inference.py` | GLM/XGB artifact inference and model-based objective smoke tests on canonical rows |
| `test_monotone_spline_xgb.py` | Array-only round-trip, probability/monotonicity validation, cached derivatives, and raw-XGB fallback |
| `test_model_artifact_hierarchy.py` | Three runtime families plus separate calibration inputs, fold-0 lineage, and monotone-wrapper base hash |

#### `tests/experiments/`
| Test File | Area |
|---|---|
| `test_envelope_core.py` | Finite-target per-context containment requires coverage of every declared action, including mixed outcomes |
| `test_envelope_wild.py` | Raw-residual wild bootstrap, all-real auxiliary statistics, and transferred containment |
| `test_envelope_wild_study.py` | Bounded GP profile, wild-bootstrap manifest, paired seeds/prefixes, saved-study replay, artifact identity, collection, and launch routing |
| `test_config.py` | ExperimentConfig validation rules |
| `test_config_template.py` | Config template scaffold |
| `test_correctness_spec.py` | CorrectnessSpec gradient source modes; `denoised_exact` full-chain unwrap to the clean objective |
| `test_execution.py` | Shared experiment run lifecycle and default reporter stack |
| `test_experiment_configs.py` | Config registry (get_config, list_configs) |
| `test_real_data_config.py` | All real-data presets load; x_fixed shape; correct estimator sets |
| `test_enabled_estimators.py` | Selective estimator execution |
| `test_verbose_config.py` | verbose flag defaults and serialization |
| `test_baseline_test.py` | End-to-end smoke test with fixed_regression_base overrides |
| `test_paths.py` | shared results-root environment override and default path |
| `test_launch.py` | Shared launch-plan local execution, Slurm array submission, collector dependency, and array-child task selection |
| `test_manifest.py` | Manifest parsing, explicit truth/seed/optimizer/launch validation, completion skipping, and summary-derived metrics |
| `test_finite_policy_lcb.py` | Finite-policy LCB formulas, paired noise streams, exact selection, oracle inequality, analytic coverage, manifest contract, and aggregate outputs |
| `test_continuous_policy_lcb.py` | Shared-Gaussian continuum formulas, projected estimators, seed pairing, endpoint oracle checks, manifest contract, exact output tree, and plots |
| `test_variable_finite_grid_lcb.py` | Clipped uncertainty geometry, full-cube noise pairing, Bonferroni invariance, exact selectors and deterministic targets, conditional certificates, symmetry, replay/resume, aggregation, and plots |
| `test_continuous_gp_variable_lcb.py` | Analytic Fourier paths and derivatives, smooth uncertainty, uniform certificate constants, certified global references, paired seeds, optimizer subset, replay/resume, aggregation, and plots |
| `test_continuous_gp_regret_decomposition.py` | Shared analytic-core parity, separated landscape derivatives, certificate inversion and shape ratios, de-duplicated grids, original path reuse, paired optimizer checkpoints/query counts, replay/resume, aggregate tables, and five plots |
| `test_policy_lcb_common.py` | Shared policy-LCB math and legacy finite-module compatibility |
| `test_run_context.py` | default results-root output directory, readable run leaves, run metadata, and verbatim run_dir paths |
| `test_noisy_objective_backend.py` | Noisy objective acceptance-control propagation and JAX GLM backend re-wrapping |
| `test_run_experiment_manifest_script.py` | Manifest runner argument parsing and launch-plan wiring |
| `test_run_sweep_script.py` | Generic `scripts/run_sweep.py` argument parsing, JAX launch flag detection, and launcher delegation |
| `test_slurm_launcher.py` | ORCD Slurm profile selection, command construction, array/dependency flags, autosubmit skips, and JAX GPU preflight |
| `test_train_test_split.py` | Runner train/test split, held-out policy metrics, and summary payloads |
| `test_seeding.py` | Seed setup serialization, stream routing, `replicate_seed_setup` vary/fixed policy and legacy parity |
| `test_seed_repeats.py` | Seed-repeat setup construction and aggregate CSV outputs |
| `test_sweep_run.py` | Canonical `run_sweep`: shared variant folder, fixed data/split/noise vs varying theta, non-degenerate error bars |
| `test_sweep_reporting.py` | Aggregate sweep rows, cross-seed grid aggregation, and CSV helpers |
| `test_sweep_utils.py` | Override-grid expansion and preset sweep config/result generation |
| `test_sensitivity_buckets.py` | GLM local price-sensitivity scoring and tertile construction |
| `test_sensitivity_bucket_script.py` | Sensitivity bucket experiment script constants and summaries |
| `test_softmax_alpha_sweep_script.py` | Softmax alpha sweep constants, artifact-replayed profit bins, and aggregate output plots |
| `test_plot_glm_sensitivity_distribution_script.py` | GLM elasticity distribution script summaries and plot outputs |
| `test_reference_elasticity_bucket_script.py` | Reference-u GLM elasticity bucket script constants and plot outputs |
| `test_noisy_glm_theta_variance_sweep_script.py` | Noisy GLM theta/variance truth parsing, variant construction, launch plan, and aggregate outputs |
| `test_policy_pca_grid.py` | Policy PCA grid condition construction and aggregate output writing |
| `test_policy_free_objective.py` | Policy-free dimension resolution, optimization convergence, optional action metrics, and strict JSON serialization |
| `test_synthetic_ladder_config.py` | Synthetic ladder presets: registration, defaults, function-param forwarding, u-space/stub rejection, and deterministic end-to-end smoke runs with true-gap metrics |
| `test_zeroth_order_proof_manifests.py` | Proof preset registration, baseline/bias/envelope manifest grids, seed policy, and FD/Stein smoke execution |

#### `tests/reporting/`
| Test File | Area |
|---|---|
| `test_logging.py` | Step logging output format |
| `test_file_step_logger.py` | FileStepLogger CSV output |
| `test_json_summary_reporter.py` | JsonReporter default and parameterized `summary-seed-<seed>.json` naming/location |
| `test_split_plot_folders.py` | Split policy plot folder creation |
| `test_wandb_reporter.py` | W&B reporter integration |
| `test_reporting_theta_norms.py` | Theta norm visualization |
| `test_plot_u_star.py` | u_star selection for plotting |
| `test_lagrangian_sweep_plots.py` | lambda-wrapper and generic sweep frontier plot generation |
| `test_theta_contours.py` | Contour grid shapes, axis selection |
| `test_trace_theta_values.py` | theta_values recorded in traces |
| `test_visualization_step_sizes.py` | step_sizes plot uses log y-scale |
| `test_visualization_styles.py` | Estimator style configuration |
| `test_policy_delta_u_elasticity.py` | Delta-u histogram and reference sensitivity policy diagnostic plots |
| `test_policy_objective_contribution_summary.py` | Customer objective/profit spread diagnostic plot |
| `test_comparison_plots.py` | aggregate comparison curve plots and grouped final-metric bar charts |
| `test_envelope_diagnostics.py` | Context-average simultaneous coverage and unresolved counts, exact finite-target replay, mean-radius decomposition, stable norm-ranked slices, saved-fit replay, and artifact identity |
| `test_wild_envelope_reporting.py` | Separate auxiliary/transferred joint coverage, auxiliary widths, sweep completeness, saved-context identity, and PDF rendering |

#### `tests/scripts/`
| Test File | Area |
|---|---|
| `test_wild_data_location.py` | `scratch/run_wild_data_location.py`: raw-residual wild refits, continuous value-only LCB queries, and all-real calibration certificates; current mean-10 outputs in shared `results/wild-data-location-20261021-mean10/` and sibling thesis `figures/10-21-update-mean10/`; earlier mean-2.5 artifacts omit the suffix |
| `test_contextual_wild_data_location.py` | `scratch/run_contextual_wild_data_location.py`: six-coefficient wild refits, coefficient-ball simultaneous bounds, personalized continuous queries, and native u-space Stein mean-gradient scaling; outputs in shared `results/wild-contextual-flat-20261021/` and thesis `figures/10-21-update-contextual-flat/` |
| `test_fixed_regression_noise_offset_grid_script.py` | Fixed-regression noise x theta-offset grid constants, warm `run_sweep` delegation, completion detection, metric reconstruction, and launch-plan sizing |
| `test_noise_offset_grid_script.py` | Combined noise x theta-offset grid constants, variant naming round-trip, task specs, and axis-label definitions |
| `test_planted_logistic_action_bias_sweep_script.py` | Planted-logistic action-bias sweep constants, row metrics, and CSV writing |
| `test_planted_logistic_support_bias_sweep_script.py` | Planted-logistic support-bias sweep constants, support metrics, CSV writing, and aggregate plots |
| `test_quadratic_homoskedastic_sweep.py` | Scratch quadratic homoskedastic L-BFGS-B grid construction, noise-only seed policy, clean/noisy metric separation, and failed-run aggregation |
| `test_support_bias_noise_grid_script.py` | Support-bias noise grid objective composition, variant naming round-trip, task specs, zeroth-order estimator set, and clean-objective/bias reconstruction |
| `test_analyze_zeroth_order_proof_validation.py` | Proof-objective population roots, bias landmarks, exact MSE decomposition, and complete analysis plot/table outputs |
| `test_analyze_zeroth_order_envelopes.py` | Envelope population-gradient helpers, smooth/kinked stationary points, calibrated nonconvex bifurcation/global switch, linear boundary threshold, and envelope diagnostic output |

#### `tests/integration/`
| Test File | Area |
|---|---|
| `test_state_vector.py` | `sample_states` shape and dtype |

## Documentation and Maintenance

The residual paired-n/B distribution variants use
`manifests/uncertainty-envelopes-residual-centered-exponential.json` and
`manifests/uncertainty-envelopes-residual-t3-design.json`. Both extend the existing
`envelopes/wild_study.py` runner. After collection,
`scratch/report_wild_distribution_sweep.py` replays baseline/variant wild coverage
and law-specific finite bounds via `wild_reporting.py`, and the existing
context-average renderer. Comparison PDFs live in `plots/comparison/`; variant
OLS/wild widths, slices and context averages remain in `plots/`. Preserve the
saved Gaussian baseline and use its exact seed roots/rank coupling. The
exponential fourth moment is 9, not the Gaussian 3; never apply a Gaussian-only
bound refinement to that variant. See MATH §7.15 and the wild-bootstrap guide.
`scratch/plot_wild_distribution_changes.py` adds saved-input distribution PDFs
and paired wild mean-half-width comparisons (`plots/comparison/09_*`, `10_*`).
It verifies saved repetition hashes and reconstructs the original width metric;
its paired Monte Carlo intervals describe simulation precision, not envelope
coverage. Supply both variants together for the 36-comparison adjustment. See
MATH §7.16. This replay does not modify the simulation sources or saved draws.

### README.md
Keep README concise—a quick-start and overview only. Update when:
- setup or execution steps change
- new user-facing features are added
- basic workflow changes

Point users to `docs/` for detailed API reference.

### docs/ (pdoc-generated)
Regenerate docs when public API changes.

**Regeneration command:**

```bash
conda activate simulation_env
pdoc --math src/objective src/optimization src/experiments src/data src/reporting src/experiments/envelopes/feature_wild.py src/experiments/envelopes/contextual_polynomial.py src/experiments/envelopes/contextual_study.py src/experiments/envelopes/contextual_reporting.py -o docs
```

Run this command whenever docstrings are added, updated, or removed in any
public class or function under `src/`. The command regenerates HTML for all
modules at once so cross-module links stay consistent.
Include `feature_wild.py` explicitly: its re-exported symbols alone do not
regenerate the standalone module page through the package's `__all__`.
The three contextual modules are also explicit standalone documentation targets.

Major classes and methods MUST have docstrings that render via pdoc:
- Objective classes (`FixedRegressionObjective`, `PlantedLogisticObjective`, `ModelBasedObjective`)
- Policy classes (`ConstantPolicy`, `LinearPolicy`, `SoftmaxPolicy`)
- Core interfaces (`Policy`, `Objective`) and sampling helper (`sample_states`)
- Optimization classes (`Optimization`, `GradientMethod` subclasses)
- Experiment config and results (`ExperimentConfig`, `ExperimentResult`, etc.)
- Runner functions (`run_experiment`)
- Data loaders (`load_x_array`, `load_model_artifacts`)

Docstrings should be 1-2 lines with LaTeX where it aids clarity.
Use double delimiters `$$...$$` for math rendering in pdoc (do not use single `$...$`).
Private helpers and internal utilities do not require docstrings.

Update math formulas in docstrings when objective definitions change.

### AGENTS.md
Update `AGENTS.md` when:
- files or folders are added, moved, removed, or repurposed
- module responsibilities change
- development workflow changes
- new recurring pitfalls or lessons are discovered
- new public entry points or reporting paths are introduced
- dead code or known issues are resolved

Do not leave durable organizational knowledge only in code diffs.

### Other Maintenance
- `scratch/wild_data_location_sweeps.json` configures the retained data-location
  driver's `--sweep-config` extension. Shared launch tasks own one independent
  repetition, with paired locations/steepness/nested sample sizes. The current
  revision is `results/wild-data-location-20261021-mean10/steepness-sample-size-20261027/`.
  Its `--collect` path verifies saved NPZ hashes and replays figures only;
  reporting revisions preserve the runtime contract and save separate source
  provenance after checking the archived mathematical sources and evaluator.
  The initial crowded log-label PDFs are archived with checksums in
  `scratch/retired_experiments/wild_data_location_plot_replay_20261027.json`.
  Per-figure action windows live in the result folder's `plot-overrides.json`;
  `_plot_sweep_examples(..., means=[...])` can replay only a requested location.
  The n-sweep/mean-10 view now spans [-2,12]; its earlier zoom and metadata are
  indexed in `scratch/retired_experiments/wild_data_location_action_window_20261027.json`.
  Report mean full width on the fixed original action window, and distinguish
  total optimizer error from movement due to the band. Use the original
  multiplier draw shape before appending columns, so n=300 is exactly paired
  with the historical seed. Tests check independent refits and paired draws;
  see MATH §7.17.
- Update `requirements.txt` when dependencies change.
- Re-export public APIs in package `__init__.py` files when modules are added or moved.

## Validation

Always activate the environment before running tests or the demo.

Run the demo after changes:

```bash
conda activate simulation_env
python main.py
```

Run tests:

```bash
conda activate simulation_env
pytest -q
```

- The active wild-envelope workflow targets `g=f-fhat` and saves residual fit
  coefficients, separate lower/upper radii, and both joint coverage events.
  `WildLinearDesign` supports action-only quadratic features with the existing
  polynomial certificates; the `quadratic-residual` manifests preserve the
  frozen-predictor provenance and moved-point seed pairing. Historical symmetric
  helpers and artifacts remain explicitly labeled for replay.

- The wild-envelope manifest supports `sweep_mode: paired` for zipped, increasing
  n/B schedules. Repetition arrays mark uncomputed cells with `active_conditions`
  and NaN numeric entries; summary rows omit them. `paired_examples.npz` retains
  the same smallest-prefix contexts and first response repetition at each pair.
  `wild_reporting.py` renders the six paired-sweep PDFs without changing grid-mode reports.
- `scratch/plot_context_averaged_envelopes.py` replays a completed paired residual
  sweep into a seventh PDF, coordinate CSV, and provenance JSON. It validates
  saved inputs and mathematical sources, uses repetition 0 at baseline delta,
  and averages over all n calibration contexts. Transfer endpoints before
  averaging; do not clip context means or average only the three saved slices.
- `scratch/plot_wild_finite_sample_coverage.py` calls
  `wild_reporting.write_finite_sample_coverage_report` to replay only paired
  coverage plots 1 and 2 into `plots/finite_sample/`, without OLS. The thesis's
  explicit approximation constants use Gaussian fourth moments and the known
  global noise bounds. Save raw terms even when negative bounds require a zero
  probability floor; do not infer rho/tau from empirical coverage or omit the
  finite-B correction. Verify maximum leverage from the saved design and keep
  original summary/report artifacts unchanged. See MATH §7.14.

- Wild-envelope source contracts include canonical absolute paths as well as
  hashes. Slurm may record `/orcd/home/002/...` where an interactive session
  sees `/home/...`; use the recorded prefix for imports and result paths when
  replaying the collector. Identical hashes with different path aliases are
  not a reason to force-overwrite completed repetitions.

The manuscript OLS/WLS MLP comparison uses the existing residual entry point's
`--manuscript-mlp scratch/generali_manuscript_mlp.json --manuscript-mlp-stage`
`prepare|pilot|optimize|evaluate|report`. Its companion adapter calibrates on the
4,999 eligible held-out rows and selects the same deterministic 20,000 training
covariates for OLS and WLS (kappa=1.5). Use the frozen November 2 MLP and its
original GLM input transform; the user explicitly waived additional checks of
representation-training/calibration separation. Use full-design leverage
weights, not the historical trusted-subset helper. Calibration reuses the saved
coefficient-ellipsoid bootstrap construction, distinct from exact action-supremum
calibration; document this distinction and unknown real-data coverage. Results
live in `results/manuscript-generali-results/wild-bootstrap-mlp/`. Source snapshots
are immutable after prepare; reports replay arrays without refitting or solving.
See MATH §7.24a and `tests/scripts/test_generali_manuscript_mlp.py`.
The completed MLP comparison uses numerical commit `650d062` and Slurm array
31283104. OLS/WLS terminate on xtol at 204/197 iterations, both feasible but
not gradient-converged. `scratch/plot_generali_manuscript_mlp.py` replays four
vector thesis figures and coordinate/metric CSVs; it does not refit or optimize.
Timing pilots and the CPU smoke are archived with checksums in
`scratch/retired_experiments/manuscript_mlp_validation_20261202.json`.
The current result's `verification.json` records 82 focused tests, replay checks,
and thesis validation. The scheduler-only queue adjustment is in `execution.json`.
