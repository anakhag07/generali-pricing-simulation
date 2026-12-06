# First synthetic manuscript round

This extends `wild_bootstrap_envelopes` / `polynomial_residual` through
`protocol: thesis_contextual`, using the normal manifest launcher. Previous
Generali runs and completed polynomial contracts are unchanged.

## Frozen first-round scope

Run only the weighting sweep: n=1000, total degree 3 (35 columns), offset 0,
exactly 50 injected tail rows (25 per sign), 200 independent fixed evaluation
contexts, 200 response repetitions, B=999, delta=.05, OLS and kappa
1/1.25/1.5/1.75/2/2.5/3, homoskedastic and heteroskedastic Gaussian noise.
The homoskedastic variance equals the realized design-average heteroskedastic
variance. The fixed calibration design, innovations and bootstrap signs are
paired across all comparisons. Later representation/size/support studies are
deferred; the first round does not support conclusions about those axes.

The functions are exactly those in the user's December 2 specification:
mu=.1+.2*x1-.15*x2+.1*x3, b=.8+.15*x1+.1*x2*x3,
r=a-mu, f=-r^2, fhat=-.8*r^2+b*r. Actions range over R. All numerical queries
evaluate these formulas; no interpolation or off-grid noise process is used.
Observations have independent normal innovations conditional on a fixed design.
Evaluation contexts use a named child of the context seed, independently of
calibration. Action jitter, tail assignment, observations and multipliers have
separate named roots. Deterministic first-order optimization consumes no RNG.

## Implementation and validation checklist

- Extend the existing polynomial manifest dispatch, not the optimizer or bootstrap.
- Use affine-rescaled total-degree polynomials; preserve the exact feature space,
  with QR rank checks and no regularization. Save transforms and all geometry.
- Reuse full-design weights and fixed-design raw-residual bootstrap.
- Test exact quadratic optima, gradients, noiseless recovery, independent weighted
  refits, unit-weight OLS, leverage bounds, and coverage counterexamples.
- Check actual polynomial function inequalities over R, never replace them with
  coefficient containment. Check central-support intervals separately.
- Use polynomial roots/stationary points and tail signs; ambiguous floating
  calculations fall back to exact rational sign isolation. Validate against
  dense diagnostic grids and rational calculations in smoke tests.
- Run repository first-order optimization with one free action per context;
  kink derivatives follow the active branch. Compare multiple solver endpoints.
  Certify each endpoint's global gap by polynomial inequalities; use algebraic
  stationary/kink candidates only as additional repository-solver starts if needed.
- Numerical reference intervals follow fhat's quadratic tails. No action bounds
  are imposed on actual optimizers. Save unresolved checks and solver failures.
- Freeze source/input contracts after smoke validation, then execute and collect.
- Save per-repetition arrays, metrics, paired differences, vector PDFs and a short
  interpretation. Edit only the 12-01 thesis document and experiment appendix.

Central historical support is the fixed empirical 5th--95th percentile interval
of r=a-mu in the calibration design; each context gets its corresponding action
interval. Mean support widths integrate uniformly over this declared finite
interval using fixed Gauss--Legendre quadrature. Coverage is conditional on this
one design and these evaluation contexts; it is not population-context coverage.

For each repository endpoint r0 with lower value L0, all better actions satisfy
|r-b/1.6| <= sqrt((b^2/3.2-L0)/.8), because lower <= fhat. This is solely a
numerical reference interval. The global gap is enclosed using polynomial
level-set tests, independent of the optimizer's stopping flag. Width at the
oracle action plus the upper gap bounds regret on the transferred coverage
event; numerical validity and empirical bound tightness are reported separately.

Floating polynomial checks concern the saved coefficients. They do not provide
interval enclosures for all fitting/QR roundoff. Unresolved numerical checks
remain unavailable, with their count and coverage bounds retained.

## Completed run and interpretation

All 200 repetitions completed on December 2 under numerical commit `b189dd7`.
The current shared deliverables folder is
`/home/anakhag/projects/generali-pricing/results/synthetic-manuscript-weighting/`.
Read `RESULTS.txt` for interpretation, `summary.csv` and
`paired_comparisons.csv` for estimates and Monte Carlo intervals, and
`verification.json` for independent saved-output checks. All eight plots are
vector PDFs in `figures/`; four are copied unchanged into the authorized
12-01 thesis document, with hashes in `thesis_figure_provenance.json`.

At the prespecified kappa=1.5, heteroskedastic regret falls by 57.0% and width
at truth by 28.1% relative to OLS. Homoskedastic regret falls by 7.1%, while
width increases by 6.9%. Coverage uncertainty intervals overlap; do not infer
an established coverage improvement. Homoskedastic coverage is conservative
in this design. All central-support events hold, although global failures
occur. These findings apply to one fixed, correctly specified design.
No threshold was selected after observing the results.

Validation comprises 147 numerical/neighboring tests, seven math-document
tests, the synthetic demo and the independent saved-output audit. All 640,000
fitted-band actions have successful selected solver termination and global-gap
upper bounds at most 1e-6; no coverage or gap checks remain unresolved.
The audit also checks every global failure witness, samples exact rational
coverage/gap tests, and compares continuous checks with dense diagnostic grids.
The next proposed round is a paired degree-2/3/5 comparison at kappa=1.5;
it has not been executed.

## Reproduction and execution provenance

Use the `simulation_env` environment and export `PYTHONPATH="$PWD/src:$PWD"`
from this worktree. Preparation and numerical execution must use the same
absolute checkout identity: the cluster resolves `/home/...` as
`/orcd/home/002/...`. The initial login-node preparation was archived before
any repetitions ran, then preparation and all numerical work were performed
on compute nodes with unchanged parameters and seeds. The archive index is
`scratch/retired_experiments/synthetic_manuscript_preparation_20261202.json`.

`scratch/submit_synthetic_manuscript.sh` is a Slurm wrapper for the ordinary
manifest entry point. Its completed array is 31374331 (40 tasks, five
repetitions per task), and collector 31374377. `execution.json` and
`cluster_accounting.psv` retain the execution record. The numerical source
snapshot includes MATH.md; subsequent TeX-command spelling fixes there are
display-only. For numerical replay, restore commit `b189dd7` or the preserved
source snapshot and original absolute paths. Never replace an existing
completed contract with current sources.

To audit saved outputs, run
`python scratch/verify_synthetic_manuscript.py ../../results/synthetic-manuscript-weighting`.
To regenerate plots, use the manifest runner with `--collect`, the recorded
result root and its recorded source path alias. Reporting verifies saved
source/input hashes and the query implementation, but does not refit models
or rerun optimization. Display-only revisions and their earlier PDFs are
indexed in `scratch/retired_experiments/synthetic_manuscript_display_20261202.json`.
