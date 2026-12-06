# Model artifact hierarchy

There are exactly three runtime model families:

```text
src/data/models/
├── linear/
│   ├── acceptance.pkl
│   └── loss.pkl
├── xgb/
│   ├── acceptance.pkl
│   └── loss.pkl
├── monotone-spline-xgb/
│   └── acceptance-curves.npz
└── calibration-xgb/  (separate analysis inputs)
    ├── acceptance-smoothed-monotone-spline.pkl
    ├── acceptance_model_xgb_calib_split.pkl
    └── financial_loss_model_xgb_calib_split.pkl
```

`linear` contains the date-free logistic-acceptance and Ridge-loss runtime
models. `xgb` contains fold index 0 exported from the newest available
acceptance and loss CV bundles. The exports retain source filenames, hashes,
metrics, and `source_fold=0` inside the pickle rather than in filenames.

`monotone-spline-xgb` is not another independently trained XGB model. Its NPZ
stores only portable PCHIP curve coefficients for 200 deterministic policy
profiles and a hash of `xgb/acceptance.pkl`. At runtime the adapter composes
those curves with `xgb/acceptance.pkl`; policies outside the cache fall back to
that raw XGB model, matching the original wrapper contract. Its loss side is
always `xgb/loss.pkl`.

The cached curves are fitted in churn-probability space using a weighted
smoothing spline, dense-grid isotonic regression, and shape-preserving PCHIP.
They are bounded in `[0, 1]` and monotone non-decreasing in churn (therefore
non-increasing in acceptance). Logit-spline, shifted-sigmoid, dated duplicate
models, conversion-only source pickles, and the old 199-policy comparison
manifest are not part of the runtime hierarchy.

`calibration-xgb` preserves the two supplied calibration-split artifacts unchanged
and the separately supplied smoothing wrapper, renamed without changing its bytes.
The wrapper has a different embedded classifier and 200 cached curves; it currently
fails on cached-curve inference due to SciPy serialization compatibility. It is not
interchangeable with either the supplied calibration classifier or the runtime
`monotone-spline-xgb` family. See the [current input EDA](calibration_inputs_eda.md)
for coverage, probability-column order, compatibility and relocation provenance.
It is not registered as another runtime model family. Its paths and companion CSV
are recorded in `data.dataset_metadata`; runtime export `--prune` preserves this
directory. The original-to-current paths and SHA-256 hashes are recorded in
[`calibration_xgb_relocation_20261128.json`](../scratch/retired_experiments/calibration_xgb_relocation_20261128.json).
See the [dataset and model audit](calibration_xgb_verification.md) before using
these inputs for held-out calibration.
