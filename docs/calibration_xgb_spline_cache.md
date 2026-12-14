# Matched calibration XGBoost spline cache

`scratch/build_calibration_spline_cache.py` applies the `model_processing`
`monotone_smoothing_spline` class to the frozen
`acceptance_model_xgb_calib_split.pkl` (SHA-256
`7c05f6cc646b90a555ae6e5a9f17ddf71c1f5679e8ada70776582eab42c1568c`).
This is a new artifact; the supplied `acceptance-smoothed-monotone-spline.pkl`
and the completed previous-year MLP comparison remain unchanged.

The cache covers the same 20,000 optimization training profiles and 4,999
calibration held-out profiles as `previous-year-mlp-acceptance`. Only covariates
and logged prices enter this preparation. Neither outcomes nor previous-year
representation-training rows enter smoothing.

The user chose the original 17 anchors, 0% through +16% in 1 percentage-point
increments, with the original extrapolation. The fit uses weighted smoothing,
clipping, increasing isotonic churn, and a 500-knot PCHIP interpolator. Weights
are the rounded logged-price frequencies from the 20,000 optimization rows;
zero weights become `1e-9`. This follows the historical full-cache weighting
recipe while keeping calibration rows out of weight estimation. The initial
32-profile feasibility experiment used uniform weights and is not this fit.

Below 0%, acceptance is constant at its 0% value. Above +16%, churn follows the
nonnegative endpoint slope and is clipped to [0, 1]. Thus acceptance cannot
increase with price; flat portions remain possible. The 16% boundary is not a
constraint on the optimizer, whose allowed prices remain -10% through +20%.
An 88% portfolio-average floor is the proposed next optimization setting, not
an individual-customer constraint or a guarantee of +20% prices.

Submit from this worktree using `scratch/run_calibration_spline_cache.sh`, with
the existing CPU partition, 4 CPUs, 16 GB, and a 30-minute wall-time limit.
The first 64 profiles check batched fitting against the original wrapper.
Every saved curve is then checked for monotonicity, probability bounds, identity,
and agreement with the original curve over -15% through +50% and logged prices.
The embedded XGBoost model hash must remain unchanged. Missing curves fail the
build rather than falling back silently to raw trees.

Deliverables are in shared
`results/manuscript-generali-results/calibration-xgb-spline-cache/`:

- `manifest.json`: inputs, exact grid/weights, source snapshots, validation,
  fitting time, serialization time, and wrapper reload time.
- `shards/`: float64 curves in the repository's existing full-cache format.
- `profiles.csv`: exact covariate membership with source CSV row identity.
- `acceptance_model_xgb_calib_split_smoothed.pkl`: original wrapper and curves.
- `acceptance_diagnostics.csv`: raw/smoothed average acceptance at specified
  prices and logged prices. These are evaluations, not optimized policies.

For vectorized inference, use the existing cache API (no SciPy pickle needed):

```python
from data.full_monotone_spline_cache import ShardedMonotoneSplineCache

cache = ShardedMonotoneSplineCache(result_folder, verify_checksums=True)
q = cache.acceptance(source_csv_row_indices, actions, pairwise=True)
```

For original-wrapper inference, use
`scratch.build_calibration_spline_cache.load_wrapper(path, processing_root)`.
It repairs the wrapper's NumPy-2 single-element scalar conversion in memory.
The pickle itself retains the original class without a serialized bound-method
patch. The saved float64 cache is independently compared with the reloaded
wrapper for every profile. No policy is optimized by this cache builder.

The complete build is Slurm job `31959323`, numerical source commit `05a37ce`:
24,999/24,999 curves, zero missing profiles, unchanged embedded XGBoost model,
and maximum saved-cache prediction difference `2.22e-16`. Fitting took 129.17 s,
shard writing and validation 3.96 s, wrapper serialization 1.28 s, and wrapper
reload 1.17 s. Total measured preparation was 150.57 s; Slurm elapsed 2:45.
All 21 focused tests and the repository's two-step CPU demo passed.

On the optimization cohort, mean smoothed acceptance is 88.84% at a uniform
+8% price, 83.13% at +16%, and 80.26% at +20%. Logged-price acceptance is 88.43%.
The existing raw-model naive policy evaluates to 88.27% under the new smoother.
These evaluations establish feasibility of an 88% portfolio floor, not the
price distribution of a new optimum. No 88%-floor optimization has been run by
this cache preparation.
