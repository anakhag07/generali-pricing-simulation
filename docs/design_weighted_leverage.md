# Design-weighted residual bands with one moved observation

This revision reuses the completed fixed-noise residual-leverage sweep. Its
current deliverables are in the shared results root under
`residual-heteroskedastic-leverage-fixed-noise/design-weighted-ols/`.
Historical environments, repetitions, reports, and contracts are read-only.

## Experiment and implementation checklist

- [x] Extend `WildLinearDesign` with fixed positive design weights; default unit
  weights preserve existing OLS. Reuse its all-real statistic and containment.
- [x] Extend the `wild_bootstrap_envelopes` family with `study_mode: design_weighted`
  through the existing manifest runner and condition-array launcher.
- [x] Verify original inputs, repetition hashes, innovations, multiplier shapes,
  seeds and hashes; compare every recomputed OLS fit/statistic/coverage event.
- [x] Add a replay-only collector with paired Monte Carlo differences, readable
  tables and default-style vector PDFs. No new random streams are introduced.
- [x] Validate independent weighted refits, unit-weight parity, the leverage cap,
  symmetric residual coverage, checkpoint replay, and manifest integration.
- [x] Complete all six conditions and 2,000 repetitions per condition; inspect
  the resulting PDFs and write an evidence-based research report.

Worktree: `feature/design-weighted-leverage`, created from main. Reusable
mathematics remains in `envelopes/wild.py`; the study adapter is
`envelopes/design_weighted_study.py`, and plots remain in `wild_reporting.py`.
There is no new top-level experiment family or standalone driver. No old
mathematics or historical artifact is retired by this extension.

## Fixed scientific contract

The residual, not the unknown mean itself, is assumed linear:

$$g(x,a)=f(x,a)-\widehat f(x,a)
  =-0.2+0.2x_1-0.1x_2-0.25x_3+0.3a.$$

The six original designs have n=300, three fixed Gaussian context coordinates,
and logged actions from the saved Gaussian realization. Only row zero moves,
to a=3,10,20,40,100,1000. Rows 1:300 form the trusted design in every condition.
All their weights are exactly one. This is a prescribed trusted subset, not a
fitted density estimate or a response-based outlier detector. The moved row's
observation SD stays 0.6991976375961079; every other saved SD is unchanged.
Conditional observation errors are independent Gaussians. Shared Fourier
coefficients specify their frozen heteroskedastic scale profile, not correlated
observation errors. The deterministic row-scale override is inherited unchanged.

For feature matrix P with rows (1,x,a), compute the trusted Gram matrix G_C.
Set tau_0 to the maximum leverage in the trusted design (0.0566507020499 for
these saved data). Compare OLS and tau in {tau_0,2 tau_0,4 tau_0}. For the sole
untrusted row, b_0=phi_0' G_C^{-1} phi_0 and w_0=min(1,tau/b_0). Unit weight
is retained when b_0<=tau. Every threshold uses only the design and is frozen
across response and bootstrap repetitions. Check full rank and h_i^W<=tau.

Fit the observed residual vector y_res=Y-fhat with fixed-weight least squares.
If sqrt(W)P=QR, beta=R^{-1}Q' sqrt(W)y_res. Bootstrap the
unscaled fitted residuals e=Y-fhat-P beta using fixed weights, so the coefficient
perturbations are R_QR^{-1} Q' sqrt(W) diag(e) xi. Do not substitute HC2/HC3
residual rescaling or a variance-weighted least-squares model.

Use the historical Rademacher multipliers at exactly (1999,300), the recorded
observation/method seeds, and the ceil(.95*1999)-th bootstrap order statistic.
The supremum statistic is over all 300 calibration context fibers and all real
actions, using the existing affine formula including both tails. Its scale is
ell_W(z)=sqrt(phi(z)' G_W^{-1} phi(z)), a normalization, not a standard error.
The auxiliary band is g_tilde +/- q ell_W. The covariance of beta is the
sandwich G_W^{-1} P' W Sigma W P G_W^{-1}, not simply G_W^{-1}.

Both methods use the same symmetric transferred radius
r=abs(g_tilde)+q ell_W around the fixed predictor. Full width is 2r. The old
asymmetric transferred coverage is not mixed into this comparison. Historical
residual-band coverage is directly comparable and is checked repetition by
repetition. All-real symmetric containment reuses the signed-polynomial checker
in residual coordinates, so it does not assume linearity of f or fhat.

Coverage concerns the known mean residual g (or mean f after transfer), never
individual noisy outcomes. Report joint all-real coverage, coverage at the one
moved logged observation, and joint/fractional coverage at the 299 trusted logged
observations. Central width is reported both at those logged locations and over
all 299 trusted contexts with equal weights on the original 101 actions [-2,2].
The latter is only a width diagnostic; it does not restrict the coverage domain.
The same bootstrap coefficients couple all queries. Every off-grid residual
query uses the exact affine feature map. No interpolation defines a random field.

The historical f and fhat are affine on the real line and have no finite optimum.
The user authorized a separately labeled quadratic companion:
f_Q(x,a)=x_1-.5 x_2+.25 x_3+.5 a-.5 a^2, fhat_Q=f_Q-g. Its observed residuals
Y_Q-fhat_Q=g+epsilon are exactly the same statistical experiment. The historical
stored arithmetic is reused for band fitting rather than subtracting large
quadratic values at extreme actions. No noise process or extra seed is added.

The common reference actions come from `optimization.solvers.run_first_order_minimize`
on the exact negative quadratic truth. Widths and joint true-mean coverage at this
reference use all 2,000 response repetitions and all 300 contexts with equal weights.
For repetition zero only, optimize each method's exact symmetric lower endpoint,
with one free action per context, unrestricted real actions, full batches,
L-BFGS-B, 1,000 iterations, and the manifest tolerances. This deterministic
first-order companion introduces no perturbation or sampling stream. Reuse each
saved band; do not refit during optimization. Save traces and endpoints.

Because abs(g_tilde) creates kinks, a successful solver status alone does not
certify accuracy. For each context the negative lower endpoint is strongly
convex with curvature mu=1. Let s be any number in [-1,1], v the derivative
of the smooth loss plus s times the fitted residual slope, and
epsilon=abs(g_tilde)-s*g_tilde. Then the global objective gap is at most
v^2/(2 mu)+epsilon. The implementation chooses s to reduce this dual certificate,
never to select an action. Endpoints with bounds exceeding 1e-5 are refined by
the repository scalar L-BFGS-B solver, then scalar trust-constr if necessary.
Retain every solver outcome, including line-search warnings at certified kinks.
The plots never select actions. Headline true regret is evaluated directly at
the saved reference and final policy, with the gap-certificate counts reported.

Coverage is empirical conditional on the single saved design. Weighted leverage
control alone is not a bootstrap coverage theorem. Marginal coverage intervals
are 95% Wilson intervals over response repetitions. WLS-minus-OLS differences
use paired repetitions and normal Monte Carlo intervals; rows within a design
are not treated as independent simulation repetitions. Interval comparisons are
descriptive, with no multiplicity adjustment. Missing numerical evaluations stay
unavailable with their fitted state, never false coverage successes or failures.

## Run and collect

```bash
conda activate simulation_env
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python scripts/run_experiment_manifest.py manifests/residual-design-weighted.json --launch local
```

One condition can run with `--task-index 0` through `--task-index 5`, with a shared
`--sweep-id`; `--collect` reads their saved states without fitting or sampling.
The shared Slurm launcher also supports these six condition tasks. Checkpoints
are written every 50 repetitions. Changed numerical source/input contracts
require a new revision. `--force` is rejected. Output state contains all fitted
coefficients, critical values, coverage events, widths, source/seed provenance,
and the complete headline bootstrap coefficients for diagnostic replay.

The final research report is written under shared `results/agent-reports/`.
README, AGENTS, this contract, mathematical notes, and public API documentation
must describe the final behavior. Keep one current deliverables folder and archive
useful pilot diagnostics with hashes; remove only the agent's empty attempts.

## Completed comparison

Slurm array 29672335 and collector 29672336 completed all six conditions. All
12,000 saved observation/multiplier repetitions were verified; all 48,000 fitted
method/repetition evaluations are available. Historical OLS events match exactly;
coefficients and bootstrap statistics agree within floating-point roundoff.
Every one of the 7,200 headline policy coordinates passes the 1e-5 global-gap
certificate. Scalar solver warning statuses remain recorded separately.

At moved action 1000, primary WLS increases joint residual coverage from 81.35%
to 93.15%, with a paired gain interval of 10.2–13.4 percentage points. Mean full
envelope width at the common quadratic truth optimum increases from 0.8779 to
0.9227 (5.10%). Outside-point residual coverage rises from 97.00% to 99.95%.
Weighting recovers the low-leverage coverage level, but does not establish 95%
auxiliary coverage or narrow the central band. The two larger tau settings give
the same qualitative conclusion. The concise report is
`results/agent-reports/2026-11-19-design-weighted-residual-leverage.md` under the
shared parent project; all four vector PDFs and underlying tables are in the
current deliverables folder above. `validation.json` records final verification.
