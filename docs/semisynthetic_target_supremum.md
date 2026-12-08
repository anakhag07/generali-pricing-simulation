# Semisynthetic target-supremum experiment

The user approved the fitted functions in the shared function-preview artifact
and requested a full-size timing pilot before production. The pilot uses 5,000
fixed calibration pairs, 20,000 fixed optimization customers, 999 Rademacher
draws, three matched-variance noise assignments, and OLS plus kappa 1/1.5/2/3.
It is repetition zero of the 200-repetition study. The user subsequently
authorized overnight production once all necessary permissions were in place.
The frozen pilot contract is retained without any numerical-source changes.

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
Recommended resources are one CPU and 4 GiB per worker. The subsequent overnight
launch uses sixteen workers; the eight-worker estimate above is retained as
the original pilot projection.

The independent audit is workspace `outputs/semisynthetic-pilot-audit.py`;
evidence is the shared result root's `pilot-audit.json` and `launch/execution.json`.
It independently reconstructs responses/multipliers, calibration and bootstrap
fits, continuous statistics (including critical draws over every target customer),
and all saved allocations. Maximum statistic discrepancy is 1.27e-13; allocation
values replay exactly. Numerical source and input hashes match. Reporting-only
updates do not change the frozen sources or completed artifacts.

## Overnight production authorization and safeguards (2026-12-08 UTC)

The user authorized overnight execution and asked that all required permissions
be addressed before leaving the run unattended. Slurm submission/status and
quota checks are approved. The partition permits 1,024 CPUs and 256 submitted
jobs per user; this experiment requests at most sixteen CPUs and 64 GiB total
for its workers. There were no other live user jobs at the resource check.
Home usage was 183 GiB, below the 195 GiB soft / 200 GiB hard limits; remaining
outputs are projected at approximately 2-3 GiB. Existing simulation_env and
local inputs suffice for workers, audits, and PDF collection.

The five methods are OLS plus WLS at kappa 1, 1.5, 2, and 3. WLS uses
w_i=min(1,(kappa*p/n)/h_i), with full-design leverage h_i. All methods fit the
same fixed four-column ReLU representation; there are no five neural networks
or hidden-layer training runs. ReLU evaluation is cheap, while its nonsmooth
hinges can affect solver termination. The 1e-11 gradient tolerance was chosen
conservatively for the 1e-6 objective-gap target; it is not a statistical
requirement and does not itself certify that objective gap. Retain the audited
settings for this run; the speedup is increased concurrency, not a changed
function, number of repetitions, bootstrap size, or optimizer tolerance.

Validation array 32171195 runs repetitions 1-4. A separate audit gate checks
repetitions 0-4 and the interrupted-result resume test before releasing the
195-task production array (5-199, concurrency 16). The final collector is
scheduled after any production-array outcome so partial failures are recorded.
Invalid dependencies cancel dependent production rather than leaving it waiting
indefinitely. Workers request one CPU, 4 GiB, four hours, and Slurm requeue;
completed method artifacts are reused after restart. Exact job IDs and scheduler
dependencies are recorded in the shared launch/execution.json.

The numerical sources remain aa38f40. New operational companions are
scratch/run_semisynthetic_repetition.sh, scratch/collect_semisynthetic_experiment.sh,
scratch/semisynthetic_production.py, and scratch/semisynthetic_reporting.py.
Their separate production-contract.json pins source hashes and the original
numerical contract. Every bulk worker checks the passed validation gate and
operational hashes before entering the frozen runner. Nineteen focused tests,
the CPU demo, original pilot replay, and interrupted-result resume check pass.
The three report PDFs were rendered and visually checked using repetition zero;
that development preview is archived under scratch-results and is not a
200-repetition result.

The collector independently regenerates responses/multiplier signs, checks
heads and bootstrap refits, evaluates selected bootstrap suprema over all
20,000 customers using the independent Gram formulation, replays every saved
allocation, and recomputes every objective-gap certificate. Coverage failures
are retained as observations; unresolved events remain in the denominator.
The nominal reference's unresolved gap is retained as a separate limitation.
The three clearly labeled semisynthetic PDFs cover simultaneous coverage, true
regret, and the prespecified median/99th-percentile calibration examples. Their
box-only illustrative solutions use the repository optimizer, are explicitly
distinguished from portfolio allocations, and have their own saved gap bounds.
Paired WLS-minus-OLS regret comparisons and figure coordinates are saved as CSV.

At pilot speed, thirteen production waves take approximately 3 hours 12 minutes;
adding the validation wave gives 3 hours 26 minutes. Allow roughly 20 minutes
for full certificate replay and collection. A 4-5 hour planning window excludes
queue/preemption and is updated from validation timings. No additional user
approval or external service is required in this dependency chain.

### New validation accuracy flags

The first 45 completed validation arms contain six gap-target misses, up to
3.00082e-6, with all allocations feasible. Independent replay of repetition 4
passes. Its four misses come from retaining earlier feasible iterates under the
1e-12 margin; saved final iterates have passing gaps, but official outputs remain
unchanged. The user has been asked whether to proceed unchanged with accuracy
flags retained, or hold for the original 1e-6 target. The user subsequently
approved proceeding unchanged with the flags retained. The original strict
gate failed and cancelled its bulk array; its audit and the partial report
are preserved with checksums in scratch-results/semisynthetic-strict-gate-20261208/.
All execution permissions are resolved. No original numerical or operational
source has changed since its respective freeze.

## Approved continuation with accuracy flags

The user explicitly said "you can proceed" after the explanation of the
numerical gap bounds. All five initial repetitions now have completed audits:
75 allocations are feasible and replay correctly; eight gap bounds exceed
1e-6, with maximum 3.1798051e-6 euros per customer. The gradient tolerance,
solver, saved-iterate selection, gap target, functions and scientific sample
sizes remain unchanged. The target becomes a reported accuracy diagnostic
rather than an execution-blocking condition, as explicitly approved.

The reported gap is the certificate's upper bound on the best feasible objective
minus the objective at the saved feasible prices. It can reflect certificate
looseness as well as optimization inaccuracy. Solver gradient/step convergence
is a different diagnostic. For calibrated arms the optimized objective is the
cohort-mean transferred lower endpoint; true-profit regret is measured separately.

New companion scratch/semisynthetic_accuracy_policy.py verifies the completed
strict audit and its artifacts, then releases the execution gate with every
accuracy flag retained. The original gate is preserved separately. Its final
collector wrapper runs the frozen collector and accepts a nonzero exit only
when all 200 repetitions pass replay and the sole unresolved checks are finite
gap-target misses. Missing work, altered artifacts, infeasibility or unknown
coverage still fail. report/execution-status.json distinguishes execution
completion from the accuracy status retained in verification.json and the CSVs.
The additional source/approval contract is launch/accuracy-reporting-policy.json;
aa38f40 numerical sources and fb2591e operational sources remain unchanged.

Validation repetition times range from 7 to 31 minutes. Their five-repetition
mean predicts roughly 3.5 hours for the remaining 195 repetitions at concurrency
16, plus about 20 minutes for collection. Using the slowest validation time gives
about 6.6 hours before collection. Plan for roughly 4-7 hours plus queue and
preemption; retain these measured bounds rather than only the original pilot
estimate. Replacement production array 32178926 runs repetitions 5-199 at
concurrency 16; collector 32178983 follows after any array outcome. The policy
companion is frozen at 4411e34. All 25 focused tests and the CPU demo pass.
The approved execution gate was released after checking all 75 saved allocations
and their immutable audit records. Current job records are in launch/execution.json.

## Completed study

Array 32178926 and collector 32178983 completed all 200 repetitions and 3,000
calibrated portfolio allocations. Every allocation is feasible. All independent
replay and integrity checks pass; no repetitions or coverage events are unresolved.
The execution status is complete_with_accuracy_flags, as explicitly authorized.
There are 502 gap bounds above 1e-6, with maximum 8.822531e-5 euros per customer;
median, 95th and 99th percentiles are 7.529e-7, 3.381e-6 and 1.439e-5.
Termination counts are 2,290 gtol, 678 xtol and 32 solver-budget stops. Preserve
these diagnostics separately from feasibility and execution completion.

The remaining 195-repetition production phase plus collection took 5h39m48s
from the first worker start. The collector took 25m49s. Every one of the 196
production/collector Slurm tasks completed successfully under the approved policy.
All three final PDFs were opened and visually checked. The report/ directory
contains the full metrics, paired contrasts, figure coordinates and provenance,
verification.json and execution-status.json. launch/completion-verification.json
and launch/production-slurm-accounting.json record completion evidence. All three
source contracts were rechecked unchanged. No thesis edits were made.
