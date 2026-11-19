# Outside noise and matched Generali weighting

This follow-up keeps exactly linear synthetic residuals. The user explicitly
selected informative points versus higher outside noise; no nonlinear residual
or contaminated-mean case is included. Both studies extend existing entry points.

## Synthetic contract

`manifests/residual-design-weighted-outside-noise.json` extends the saved
design-weighted study with SD multipliers 1, 2, 5 and 10 on row zero only.
Reuse all six moved actions (3, 10, 20, 40, 100, 1000), 299 unchanged trusted
rows, the exact saved Gaussian innovations and 1,999 Rademacher draws in each of
2,000 repetitions. The control's outside SD is 0.6991976375961079. Original
central noise scales, residual coefficients, tau multipliers 1/2/4, symmetric
transfer and all-real-action coverage target remain unchanged. Scale one must
reproduce saved historical OLS coefficients, statistics and coverage events.
Every scale verifies the original innovations and multiplier identities.

Width at the common truth reference uses the existing quadratic companion and
the repository optimizer, with its 1e-5 objective-gap certificate. Repetition
zero also retains the existing method-specific policy solves and certificates;
these are illustrative, not Monte Carlo mean policy results. See the original
[contract](design_weighted_leverage.md) for exact off-grid queries, domains,
seed ownership and finite-sample limitations. The noise multiplier is a
deterministic transformation, not a new random stream.

Run from this worktree with the simulation environment activated:

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_experiment_manifest.py manifests/residual-design-weighted-outside-noise.json --launch slurm --array --array-max-parallel 6
```

There are 24 condition tasks, each with one CPU, 4 GB and a 30-minute cap.
Results live under shared
`residual-heteroskedastic-leverage-fixed-noise/design-weighted-outside-noise/`.
Condition folders name both moved location and noise multiplier. No grid
selects an optimizer action. Plots use saved coverage, quantiles and widths.

## Generali contract

`scratch/generali_residual_wild_design_weighted.json`, through the existing
`scratch/plot_generali_profit_residuals.py --fit-wild-bases` entry point, compares
OLS and the same three tau multipliers for the frozen GLM and spline/XGBoost
predictors. It reuses the affine action-power study's saved 715,013-row cohort,
286,015/286,001/142,997 customer split, affine residual map and normalization,
and all 1,999 original full-cohort multiplier coordinates and draw seeds.
The ten historical exclusions are inherited sensitivity exclusions; they are
not presented as a new independent data-cleaning rule.

The trusted region is a deterministic central-support proxy in the joint
11-context-plus-action space. On the representation split, compute coordinate
medians and IQRs; use standard deviation for a zero IQR, then unit scale for
a constant coordinate. The squared standardized radius's 90th percentile
defines a region applied unchanged to all splits. This is not a fitted density
or evidence that outside observations have higher conditional noise.
Use the beta rows in this region to form the central Gram matrix. Preserve
their weight one; cap outside weights by min(1,tau/b), with tau equal to
1, 2 or 4 times maximum central-relative leverage within the trusted subset.
Check rank, positive weights and the leverage bound explicitly.

Only the affine auxiliary fit and its fixed-weight bootstrap change.
The coefficient-ellipsoid calibration and asymmetric residual transfer match
the saved Generali reports. OLS must reproduce their coefficients, bootstrap
statistics, critical value and every cached mean width curve. Weights are
design-dependent, not inverse-variance estimates. Formula: MATH section 7.25.

All 715,013 retained contexts have equal weight in reported action curves;
fitting weights do not change this evaluation population. Queries use exact
affine formulas and the same saved action coordinates, with the principal
plot range [-.1,.2] and retained diagnostic coordinates through [-1,2]. The
coefficient-ball event bounds all feature queries, conditional on the model
and bootstrap approximation; mean-function coverage and approximation bias
remain unknown. Connected plotted points visualize exact evaluations.

Evaluate widths at logged actions and the exact saved affine lower-envelope
policy actions, recording original policy artifacts, solver status and source
contracts. No new policy optimization or action selection occurs. Separate
central/outside and held-out observed-residual RMSE, mean error and SD are
descriptive; none identifies conditional noise or measures mean-band coverage.
There are eight tasks, four CPUs and 12 GB each, with a 30-minute cap and two
concurrent tasks. No new random process, split or seed stream is introduced.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 python scratch/plot_generali_profit_residuals.py --fit-wild-bases scratch/generali_residual_wild_design_weighted.json --replay /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/residuals-20261026 --output-dir /home/anakhag/projects/generali-pricing/results/glm-spline-profit-dispersion/design-weighted-affine --launch slurm --array --array-max-parallel 2
```

## Reproduction and verification

Use the recorded absolute path prefix (`/orcd/home/002/...` on Slurm) for replay.
Changed contracts require a new revision. Historical outputs are preserved.
The prior weighted study's exact numerical sources remain in its existing
`source_snapshot/`, and the implementation is checkpointed at commit `28c921d`.
Never rewrite completed contracts to point at this extension.

Validation covers independent weighted refits and coefficient-ball inequalities,
unit-weight parity, frozen central-region selection, noise changes confined to
the moved row, unchanged seed pairing, historical OLS numerical parity,
complete artifacts and valid vector PDFs. Final source snapshots and provenance
link scripts, configuration, inputs and figures. Research reporting follows the
repository research-report skill and uses completed summaries only.
