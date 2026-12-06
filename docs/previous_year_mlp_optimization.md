# Previous-year MLP downstream comparison

This revision compares all twelve completed previous-year-only feature maps
(four architectures, three initialization seeds) on the same 20,000 optimization
covariates used by the earlier manuscript MLP study. It fits fresh OLS and
full-design WLS (kappa 1.5) residual heads on the same 4,999 held-out calibration
rows. No phi is retrained, and calibration outcomes do not select phi.

The two acceptance arms are the supplied `acceptance_model_xgb_calib_split.pkl`
and `acceptance-smoothed-monotone-spline.pkl`, used as delivered. The user
authorized this artifact comparison despite the different embedded trees.
The wrapper's original 200 cached curves are retained: only 6 optimization
rows and 2 calibration rows match them. Other rows retain its raw fallback.
The study restores serialized SciPy polynomial coefficients in memory, replaces
the old one-element-array scalar conversion with `.item()` for NumPy 2, and
verifies their values and tail rules independently. It never edits the supplied
pickle, fits additional curves, or registers this wrapper in the runtime registry.
Consequently, the contrast does not isolate the causal effect of smoothing.

There are 48 calibrated lower-profit solves (12 phi × 2 heads × 2 artifacts)
and two nominal-profit naive baselines. Calibration targets are recomputed for
each artifact, using the same fixed loss predictions and observed profit. The
feature inputs, previous-year scaling, one-hot dictionaries and final feature
scaling remain frozen. U occupies numeric column 10, before one-hot columns.
Full-design weights are computed from the entire calibration feature matrix
and held fixed over bootstrap draws. Both arms share the 1,999 historical
Rademacher draw seeds, row order, and 95% coefficient-ellipsoid calibration.

All policies use the repository `Optimization` with `SteinDifferenceGradient`,
`trust-constr`, m=50, sigma=.01, at most 300 iterations, gtol=1e-6 and initial
constraint penalty 1. Policy inputs reuse the earlier cohort's exact whitening;
the action bounds are [-.1,.2], initial action .08, and the numerical acceptance
floor is 0.8840006029367447 for both artifacts. Objective and constraint streams
restart from 4283896318 and 1040236053 for every solve. Gaussian probes remain
unclipped outside policy bounds. Native float32 tree split intervals are exact;
cached spline tails follow their serialized rules, and MLPs use their exact tanh
formulas off-grid. No grid selects an action. Float64 GPU evaluation caches only
action-independent first-layer terms. Profit bounds transfer asymmetric radii
per customer before averaging. There is no new stochastic process or seed.

The GPU pilot checks all twelve maps against direct NumPy feature replay and
independent triangular-solve band calculations. It runs five repository steps
for the largest map under both artifacts. Production restarts both streams
and initial policy; no pilot solution is reported as a primary result. A failed
parity or timing gate blocks the bulk array. Each completed solve independently
checks its final probabilities against native trees plus original curves, and
its band against direct NumPy replay.

Use the existing entry point:

```bash
python scratch/plot_generali_profit_residuals.py \
  --manuscript-mlp scratch/generali_previous_year_mlp_optimization.json \
  --manuscript-mlp-stage prepare \
  --output-dir /home/anakhag/projects/generali-pricing/results/manuscript-generali-results/previous-year-mlp-acceptance \
  --launch local
```

Stages are `prepare`, `pilot`, `optimize` (50 array tasks), and `report`.
`evaluate` aliases report. `scratch/run_previous_year_mlp_optimization.sh` is a
thin Slurm worker for that entry point. Preparation runs on CPU; pilot and
array use one L40S, 4 CPUs and 32GB per job. Primary tasks reserve one hour and
are limited to three simultaneous tasks. A CPU collector after the array
replays saved policies; incomplete jobs are listed explicitly in `collection.json`.
Contracts pin hashes, sources, environment and immutable parent artifacts.

Deliverables are under shared
`results/manuscript-generali-results/previous-year-mlp-acceptance/`:

- `comparison.csv`: all 50 policies, own-model and cross-model predicted profit
  and acceptance, feasibility, solver status, action changes and boundary counts.
- `architecture_summary.csv`: means and sample SDs over three initialization
  seeds, by architecture, artifact and calibration method.
- `calibration_diagnostics.csv`: in-sample residual errors, condition numbers,
  bootstrap critical values, leverage and information retention.
- `optimization_comparison.pdf` and `price_distributions_and_solver_traces.pdf`:
  replayed vector figures with saved plot coordinates and source provenance.
- `tasks/`: per-policy arrays, checkpoints/traces and complete solver metadata;
  `launch/execution.json`: actual Slurm IDs and resources.

Boundary diagnostics use U≥.19 and U≥.199 and separate the six smooth-cache rows
from the fallback population. Cross-model scoring evaluates each saved policy
under both supplied response functions without optimizing again. Model-predicted
gain is not observed counterfactual gain; real-data simultaneous coverage and
true-objective regret remain unknown. Calibration in-sample errors do not measure
simultaneous coverage. Feasibility, xtol termination and gradient convergence
must be interpreted separately. Historical results and contracts are preserved.
