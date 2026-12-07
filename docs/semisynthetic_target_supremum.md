# Semisynthetic target-supremum pilot

The user approved the fitted functions in the shared function-preview artifact
and requested a full-size timing pilot before production. The pilot uses 5,000
fixed calibration pairs, 20,000 fixed optimization customers, 999 Rademacher
draws, three matched-variance noise assignments, and OLS plus kappa 1/1.5/2/3.
It is repetition zero of a proposed 200-repetition study if its final contract
is retained. Only the pilot is authorized for launch in this turn.

The premium function is P(x)=the current premium in euros. Use action a and
the thesis's g=f-fhat, phi, beta-star, tilde-beta_W and transferred endpoints.
The fitted loss/acceptance coefficients remain full precision numerically;
the write-up displays them to two decimal places. The residual head remains
(0,-.10,.10,-.025), with phi=(1,[P(x)a]+,[-P(x)a]+,
P(x)[a-.08-.02*x_b]+). Hidden features are fixed, and all four output
coefficients are re-estimated from fresh synthetic residual responses.

`manifests/semisynthetic-manuscript-target-supremum.json` pins inputs and seeds.
The driver is `scratch.semisynthetic_target_supremum`; the numerical companion
is `scratch.semisynthetic_core`. `--stage pilot` prepares the immutable contract
and executes the two fixed references followed by all fifteen calibrated arms.
`--stage run --repetition 0` resumes completed arms without recomputing them.
Numerical source hashes and snapshots are checked before every run.

The target supremum covers every price in [-.10,.20] for every optimization
customer. On each of the three ReLU pieces the numerator is affine and the
squared scale is quadratic. Evaluate both endpoints and the sole possible
nonzero-ratio stationary point. Constant ratios need only endpoints. Independent
polynomial-root/direct-whitened checks audit sampled bootstrap fibers.
Transferred coverage is checked by both signed ratios and quadratic signs.

Every price allocation comes from repository Optimization / first-order
trust-constr. We optimize in the invertible coordinates
q_i=expit(alpha_i-k_i*a_i), a_i=(alpha_i-logit(q_i))/k_i. This leaves one free
price per customer, preserves exactly the price box, and makes mean(q)>=.88 a
linear constraint. No policy class restriction, action smoothing, or surrogate
objective is introduced. The common start is a_i=.08. Piecewise derivatives
and sparse diagonal curvature are exact away from hinges; the gap audit always
uses the original nonsmooth function. Keep feasible saved repository iterates.

For any eta>=0, the mean of scalar suprema of F_i(a)+eta*q_i(a), minus .88*eta,
bounds the constrained objective above. The solver's acceptance multiplier
supplies eta. Adaptive interval bounds cover all three ReLU pieces. On each
piece, the nominal and corrected branches have second derivative no greater
than that of q(a)*(P*(1+a)-loss+eta), since the band width is the norm of an
affine vector. Interval products bound that curvature, and Taylor parabolas
bound each branch above. Taking the minimum of branch upper bounds is valid
for the transferred lower envelope. Midpoint/endpoints provide only certificate
lower bounds; none selects a reported allocation. Bounds include documented
floating-point safety margins and subdivision-limit diagnostics.

The default target is a 1e-6-euro cohort-mean global-gap bound. A nonconcave
objective can have a nonzero Lagrangian duality gap; report a failed gap target
explicitly instead of labeling a feasible solver result globally optimal. The
pilot can measure costs even when a numerical gate remains unresolved, but that
does not authorize bulk production or relaxing its target. Keep feasibility,
gradient convergence, and objective-gap evidence separate.

Validation: 15 focused tests cover exact features, continuous extrema, objective
derivatives, interval bounds and transferred-coverage parity. A 96-customer
repository-solver smoke exercises truth, nominal, and lower objectives; truth
and lower gap bounds are below 1e-6, while the smoke nominal bound is 4.41e-5.
The latter is retained as an explicit nonconcave reference limitation.

Only selected/final allocations and scalar traces are persisted. Full solver
histories stay in memory during one solve and are released before the next.
The shared result root is `results/manuscript-generali-results/semisynthetic-mlp-target-supremum/run`.
Preview/preflight artifacts outside `run` remain unchanged. Slurm pilot requests
one CPU, 8 GiB, and four hours on mit_preemptable. Runtime is measured separately
for calibration, constrained optimization, and certificates; CPU/memory/storage
measurements determine any subsequent production estimate.

## Completed pilot

Job 32143861 completed repetition zero under numerical commit aa38f40. All
15 lower allocations are feasible and have numerical global-gap bounds at most
7.70e-7. Fourteen terminate on gtol; high-leverage/high-variance OLS takes 1,550
iterations and terminates on xtol, with a passing 6.78e-7 gap bound. The true
reference passes at 7.29e-7; the nominal reference remains a feasible numerical
reference with a 2.20e-5 bound. Selected iterates use a 1e-12 positive acceptance
margin to guard roundoff when mapping back to prices; actual original-function
feasibility is checked independently.

Measured repeated-work time is 884.41 seconds: 18.17 calibration, 859.14 solving,
5.77 certification, and remaining I/O overhead. The references take 99.03 seconds
once. Slurm elapsed is 994 seconds, queue delay 221 seconds, and peak memory
1,021,660 KiB. At eight workers, four validation repetitions followed by the
remaining 195 project 6 hours 23 minutes of compute. Budget 8-9 hours plus queue
and preemption after a 30% allowance, and update from the validation repetitions.
Recommended resources are one CPU and 4 GiB per worker. Production is not launched.

The independent audit is workspace `outputs/semisynthetic-pilot-audit.py`;
evidence is the shared result root's `pilot-audit.json` and `launch/execution.json`.
It independently reconstructs responses/multipliers, calibration and bootstrap
fits, continuous statistics (including critical draws over every target customer),
and all saved allocations. Maximum statistic discrepancy is 1.27e-13; allocation
values replay exactly. Numerical source and input hashes match. Reporting-only
updates do not change the frozen sources or completed artifacts.
