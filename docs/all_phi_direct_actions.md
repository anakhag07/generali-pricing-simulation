# All frozen representations with matched smoothed acceptance

Use the existing manuscript-MLP entry point and `phi128-matched-spline` revision,
configured by `scratch/generali_all_phi_direct_actions.json`. This extends the
direct-action study to 12 frozen previous-year maps, two residual heads, and two
gradient estimators. Each estimator has one shared base-naive solve: 50 tasks.
No representation or acceptance curve is retrained. Old contracts are preserved.

Keep the exact 20,000 optimization and 4,999 calibration rows and the matched
calibration-XGB spline cache. Fresh OLS and full-design WLS heads (kappa 1.5)
use observed-minus-smoothed-nominal residuals, the original 1,999 paired
Rademacher draws, and 95% coefficient-ellipsoid calibration. Transfer is
`nominal - max(0, width - residual_fit)` per customer before averaging.

Optimize one price per customer, bounded by [-10%,+20%], with an 88% portfolio
predicted-acceptance floor. All solves restart at uniform +8%. The acceptance
constraint couples prices. Repository `Optimization` / `trust-constr` supplies
every saved iterate; no grid selects an action. First-order references use
exact gradients and diagonal Hessians, with a 5,000-step cap. Stein uses the
repository's action-space Gaussian two-sided differences for BOTH objective and
constraint, sigma .005, m=50, and an initial 500-step budget. It uses sparse zero
Hessian models (no analytic derivative access), keeping 20,000 variables feasible
in memory. The optimality tolerance is 1e-8. Compare feasibility and termination
separately; a first-order result is a numerical proxy, not certified truth.

The objective and constraint streams remain 4283896318 and 1040236053, paired
across maps and heads. Each gradient shares the repository's m scalar Gaussian
draws over customers; there is no new seed stream, row sampling, or minibatching.
Unclipped probes use exact cached Hermite polynomials, constant acceptance below
0%, and clipped endpoint-tangent extrapolation above 16%. Frozen tanh features
are evaluated exactly at the probe actions. A plotting grid renders curves only.

Before bulk launch, verify all maps and action derivatives, compare sigma
.001/.005/.01 at deterministic action vectors against exact derivatives, and
run a ten-step largest-map pilot for each estimator. Diagnostic division by the
Gaussian second moment isolates smoothing distortion; production never uses
this normalization. Primary actions and random streams restart after pilots.

Select the best feasible SAVED REPOSITORY iterate under each arm's own objective,
including the common feasible initialization. Independently replay its acceptance
and frozen features. Record final and selected diagnostics separately. Save scalar
JSONL traces and complete binary action histories; avoid repeated JSON action
vectors. Follow the inherited three-concurrent-GPU limit.

The user selected previous-year OLS predictive test RMSE as the main-text criterion,
giving `mlp-128-128-16-seed-2`. This is descriptive selection on an inspected test
set. Pricing results do not select phi. All main pricing plots use Stein results;
the remaining maps belong in the appendix. Per the latest user instruction,
first-order comparisons are private numerical references and stay outside the draft. Historical
support diagnostics use the fixed logged-action 5th/95th quantiles, globally and
within fixed smooth-acceptance elasticity tertiles. They are descriptive and do
not establish joint covariate-action coverage. Real counterfactual profit is unknown.

Figures retain gray historical prices, maroon selected prices and blue model/band
curves from the thesis. Use ordinary Matplotlib axes, automatic layout, vector PDF,
and compact horizontal panels (10 by 3.1 inches). Layout references are the ICML
style example and Figure 2 of Wan, Sinclair, Shah and Wainwright's
https://arxiv.org/abs/2409.14557; these are layout references, not new data sources.

Shared results: `results/manuscript-generali-results/all-phi-smoothed-direct-actions-floor88/`.
The `report/` subfolder is the current deliverable. Submit the thin worker
`scratch/run_all_phi_direct_actions.sh` with stages validate, prepare, pilot,
optimize (array 0-49, max concurrency 3), and report. Numerical sources freeze
after prepare. Supporting thesis targets are the real-data subsection of
`chapters/12-01-generali-experiments.tex` and `appendices/experimental-details.tex`.

## December 7 quota recovery and report

The original sweep left 21 complete outputs, two partial outputs and 27 absent
outputs after the user-reported quota failure. `recover_all_phi_selected.py`
verified the existing selected allocation for index 16 against the cache, frozen
band and complete scalar trace; `summary.recovered.json` records the missing
full history. The original partial files remain unchanged. Index 17 was archived
with checksums under `scratch-results/all-phi-direct-action-quota-recovery-20261207`.
Array 32089663 completed retries for indices 17,20-24,26-29,32-49 with frozen numerical sources.
Collector 32089877 and appendix update 32090178 completed. The original collector
script was copied by Slurm before appendix synchronization was added, so the
separate synchronization job is needed for this launch only.

`python -m scratch.report_all_phi_progress --output <result> --refresh` validates
saved allocations, reports incomplete tasks explicitly, and renders the main six
Stein figures, five appendix figures, and all-phi tables. `--refresh` archives the previous report with
checksums. The main figures have been visually checked and inserted into the
thesis; all 25 Stein results and all 50 numerical allocations are now available.
The draft appendix uses Stein only; `first_order_reference_tables.tex` and
`comparison.csv` retain first-order comparisons for the user. No numerical
source, fitted model, cached curve or selected action changed. Original numerical sources and
contract remain pinned at 29893fb; reporting-only commits do not change them.

The main phi is the best seed within the architecture having lowest mean
previous-year OLS test RMSE: architecture 128-128-16 (60.574265 +/- 0.003068),
seed 2 (60.571441). The lowest individual score among all twelve is 64-64-16
seed 0 (60.447348), a distinct selection rule. Keep the pinned main phi and make
this distinction explicit. Pricing outcomes do not select the representation.

The completed appendix has one three-criterion comparison and four compact
2-by-3 pricing-distribution figures (one architecture per figure, OLS/WLS rows
and seed columns). `appendix_histogram_coordinates.csv` records all 720 bins;
`stein_desiderata.csv` records the 24 lower-endpoint allocations. Superseded
Generali draft protocols were replaced by the current protocol; their text is
preserved with its hash under `scratch-results/all-phi-direct-action-validation/superseded-appendix/`.
The earlier experiment artifacts and contracts remain unchanged.
