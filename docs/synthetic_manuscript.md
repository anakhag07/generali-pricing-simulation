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
