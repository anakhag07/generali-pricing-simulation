# Frozen phi comparison with direct customer prices

This revision of the manuscript-MLP entry point compares base naive pricing
with OLS and full-design WLS lower-bound pricing on the existing 20,000-customer
cohort. It uses the newly completed matched calibration-XGBoost spline cache,
the common portfolio acceptance floor 0.88, and action bounds [-0.1, 0.2].
No phi-corrected naive arm is run. No MLP or acceptance curve is retrained.

The frozen representation is `mlp-128-128-16-seed-2`. The architecture had the
best mean OLS test RMSE in the previous-year study; seed 2 had the smallest OLS
test RMSE within that architecture. This is descriptive selection using an
already inspected test set, not a fresh post-selection evaluation.

Each decision vector contains one price action per customer, rather than
coefficients of a shared context-to-price policy. We maximize mean nominal
profit or mean lower profit, subject to mean predicted acceptance at least
0.88 and the coordinatewise price bounds. The portfolio constraint couples
the prices. This produces an allocation for the fixed cohort, not a policy
that generalizes to new customers.

Fresh OLS and WLS residual heads use the same 4,999 held-out calibration rows.
The targets are observed profit minus the new smoothed model's nominal profit
at logged calibration actions. Previous-year phi and its input/output scaling
remain fixed. WLS uses full-design leverage weights with kappa 1.5. Both heads
reuse the paired 1,999 historical Rademacher draws and the 95% coefficient-ball
construction. The transferred lower endpoint retains the existing rule:
`nominal - max(0, width - residual_fit)`. The residual map depends on the
customer covariates and candidate action; it is not the decision variable.

The solver remains `optimization.Optimization` with `trust-constr`. The class
now accepts optional parameter bounds and sparse objective/acceptance Hessian
callbacks; its defaults are unchanged. This study uses exact first derivatives
and sparse diagonal second derivatives. Spline derivatives come from the
serialized Hermite polynomials; MLP penalty derivatives use float64 JAX on GPU.
No dense 20,000-by-20,000 Jacobian or Hessian is materialized. At the transfer
rule's kink, the autodifferentiation convention supplies a derivative; there
is no global optimality claim for the nonconvex, piecewise-smooth objective.

All three primary solves start at the uniform 8% action, with a 500-iteration
cap and Lagrangian optimality tolerance 1e-8. This differs from the historical
policy study's noisy Stein gradients: the present comparison isolates objective
adjustment without a shared policy restriction or Monte Carlo gradient noise.
It is not a convergence experiment for the thesis's Stein estimator.

A five-step GPU pilot checks feature/band parity, finite-difference agreement
of action gradients and diagonal curvature away from kinks, and projected
runtime. Primary solves restart from 8%. Every final allocation is independently
replayed through the saved spline cache and the direct frozen-feature formulas.
Report feasibility, solver stopping reason, and Lagrangian optimality separately.
Residual-feature approximation and real-data counterfactual truth remain unknown.

Use `scratch/run_phi128_optimization.sh` with stages `validate`, `prepare`,
`pilot`, `optimize` (array 0-2), and `report`. CPU validation/preparation/report
and one-GPU pilot/optimization are dependency linked. Results are shared
`results/manuscript-generali-results/phi128-smoothed-direct-actions-floor88/`.
`pricing_comparison.pdf` and `comparison.csv` replay saved allocations; no
plotting grid selects an action. Historical artifacts and contracts are retained.
