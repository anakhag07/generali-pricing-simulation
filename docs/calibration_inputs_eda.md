# Generali input roles and EDA — 2026-12-05

The newly supplied previous-year CSV contains **2022 policy starts**, not 2023
starts. Nearly all policies end in 2023. It has no explicit prediction columns:
the filename alone does not establish that predictions were exported, or whether
`Y_G_Loss` is observed loss or a generated technical-price estimate.

## Current files and intended uses

| Actual file under `src/data/` | Rows | Policy start year | Intended use |
|---|---:|---:|---|
| `dataset-train-test.csv` | 740,667 | 2023 | Original training/test source; legacy runtime loaders retain these rows. |
| `dataset-calibration-split.csv` | 705,311 | 2023 | Calibration using only `split=held_out`, subject to existing eligibility and training-ID exclusion safeguards. |
| `dataset-heldout-prev-year.csv` | 186,153 | 2022 | Reserved for fitting phi. |

The optimization cohort is **undecided**. No phi fit, model training, policy
optimization, or calibration-band estimation was performed in this audit.
The `train-test` filename describes the original source's role, not an embedded
split column: it has no train/test labels. The calibration file has 530,093
`train`, 5,000 `held_out`, and 170,218 unlabeled rows. Unlabeled rows are excluded
from calibration. Removing the one held-out policy ID also present in training
leaves 4,999 eligible calibration rows. Historical completed cohorts remain as recorded.

All three paths are regular files, not symlinks. File bytes, row order, columns
and values were preserved. Metadata exports `DATASET_PATH` for the legacy
training/test source, `CALIBRATION_DATASET_PATH`, and
`HELDOUT_PREV_YEAR_DATASET_PATH` for the other two roles. These constants identify
files; they do not themselves filter rows or fit phi.

## Previous-year data findings

- Shape: 186,153 rows × 28 columns, with unique policy IDs and unique
  `(id, start_date)` keys. No IDs or exact policy/start-date records overlap
  either existing 2023 file. This establishes observed file disjointness, not
  verified exclusion from every model's original training history.
- Every `start_date` is in 2022. `end_date` is in 2023 for 186,150 rows and
  2022 for 3 rows. `check_date` includes 158,863 values of `2199-12-31`;
  treat this as a sentinel-like value, not evidence of cohort year.
- There are no `pred`, `proba`, or `oof` fields, and no split labels. The first
  column is an exported unnamed index, rather than the original file's
  `dummy_id`. Its source row semantics are not otherwise established.
- `Y_G_Loss` uses decimal commas. The audit parses that column explicitly after
  semicolon-separated CSV loading, without modifying the input. All 186,153
  values parse; their mean is 143.099 and median is 123.003. Do not interpret
  these as verified observed-outcome summaries until provenance is supplied.
- Missing values occur in driving-license years (880), age (846), vehicle age
  (677), district (6), upcoming premium (5), and `U` (5). There are 184,582 rows
  with complete model covariates and `U`. Whitespace category values are counted
  separately from missing values; the saved preprocessing is used unchanged.
- Mean premium is 289.085 and mean logged action is 0.068258. Actions range from
  −0.815584 to 5.053781; no tails were filtered or clipped. The relation
  `U = X_upcoming_premium / X_policy_premium - 1` holds to floating-point precision.
- Observed acceptance (`1 - is_churn`) is **98.4459%**, versus **88.66%** in
  the 5,000 calibration held-out rows. This substantial cohort difference needs
  consideration when fitting phi; these files alone do not explain its cause.

## Supplied smoothing artifact

The artifact is now
`src/data/models/calibration-xgb/acceptance-smoothed-monotone-spline.pkl`.
Its metadata path is `CALIBRATION_SMOOTHED_ACCEPTANCE_PATH`; it is not registered
as a runtime model replacement. The original acceptance and financial-loss
calibration model filenames are unchanged.

The pickle contains `black_box_objective.SmoothedXGBoostWrapper`, its embedded
200-round classifier, saved preprocessing, and 200 per-policy curves. Source
classes are available in the sibling `model_processing` checkout and are hashed
in the report. The wrapper records `monotone_smoothing_spline` with a fitted
action range of `[0, 0.16]`. Curves use stored PCHIP coefficients, constant churn
below the lower bound, and clipped linear churn extrapolation above the upper bound.

Only 200 policies have stored curves: 154 calibration training rows, 2 held-out
rows and 44 unlabeled rows. None occur in the previous-year file. Policies
without a cached curve, or calls without IDs, use the embedded raw classifier.
An audit of 50 complete previous-year rows confirms exact equality between
wrapper output and its raw fallback. Smoothness therefore does not extend to
all customers. Cache selection and fitting provenance are not supplied.

**Probability-column order matters:** wrapper output is `[acceptance, churn]`;
the underlying XGBoost classifier's output is `[churn, acceptance]`.
The embedded tree dump differs from the separately supplied calibration
acceptance model. A comparison of the wrapper against that model would combine
base-model differences with smoothing effects. The audit compares smoothing
against its own embedded raw model and reports the separate raw-model comparison.

**Cached wrapper inference currently fails** in `simulation_env` with
`AttributeError: 'PchipInterpolator' object has no attribute '_asarray'`.
Loading the pickle successfully does not establish working inference. The
audit does not repair or rewrite the artifact: it independently evaluates the
saved polynomial coefficients using current SciPy `PPoly`. Across 161 fixed
action queries on `[0, 0.16]`, all 200 curves remain finite, have acceptance in
approximately `[0.577119, 0.989785]`, and have no increasing steps above `1e-10`.
This is a grid diagnostic, not a proof of global smoothness or a validated
runtime adapter. The curve PDF is explicitly labeled as coefficient evaluation.

The report's predictive metrics use the **raw embedded classifier** and the
**supplied calibration classifier**, at logged actions on complete previous-year
and eligible calibration rows. They are descriptive diagnostics against the
exported churn labels, not verified training replay or counterfactual evaluation.
The earlier [calibration audit](calibration_xgb_verification.md) also documents
unresolved OOF provenance discrepancies for the supplied calibration pair.

| Cohort (complete X and U) | Model | Mean predicted acceptance | Observed acceptance | ROC AUC | Brier |
|---|---|---:|---:|---:|---:|
| Previous year, 184,582 rows | Wrapper's raw classifier | 89.4517% | 98.4500% | 0.590917 | 0.026460 |
| Previous year, 184,582 rows | Supplied calibration classifier | 89.4310% | 98.4500% | 0.594023 | 0.026626 |
| Eligible calibration, 4,999 rows | Wrapper's raw classifier | 88.2988% | 88.6577% | 0.704906 | 0.094098 |
| Eligible calibration, 4,999 rows | Supplied calibration classifier | 88.3799% | 88.6577% | 0.672330 | 0.096397 |

Both raw models underpredict mean acceptance in the previous-year cohort by
about 9 percentage points. Different class prevalence means Brier scores should
not be compared across cohorts as if they measured the same difficulty. These
numbers do not establish that the wrapper's base model was trained independently
of calibration; its original training membership remains unverified.

## Deliverables and reproduction

The single current output folder is
[`results/calibration-inputs-eda/`](../../results/calibration-inputs-eda/).
It contains `summary.json`, cohort/date/schema/missingness tables, numeric and
categorical distributions, overlap counts, predictive metrics and predictions,
per-curve checks and coordinates, two vector PDFs, and artifact checksums.
`summary.json` records source/input SHA-256 hashes and package versions.

From the simulation checkout:

```bash
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib \
  XDG_CACHE_HOME=/tmp/generali-cache PYTHONDONTWRITEBYTECODE=1 \
  python scratch/audit_calibration_inputs.py
```

The driver refuses to overwrite nonempty output folders. Use `--output-dir` for
a verification replay and `--model-source` if the sibling source checkout was
restored elsewhere. There is no random sampling: tables use all relevant rows,
curve diagnostics use a fixed grid, and illustrative panels use the first four
covered records in source order. Generated distributions retain the full ranges.

Validation: all 37 focused loader, metadata, artifact, pruning and math-document
checks pass. A separate replay reproduced every CSV byte-for-byte and the summary
exactly after removing XGBoost warning timestamps. Both PDFs were opened, checked
for zero embedded raster images and visually inspected for clipping and overlap.
Input/source hashes and local report links were verified. `verification.json`
records these checks and checksums of the removed duplicate replay outputs.
The default `main.py` was not run because it launches a full-data GPU optimization,
which is outside this audit's scope.

## Migration and historical replay

The [relocation record](../scratch/retired_experiments/calibration_inputs_relocation_20261205.json)
contains absolute source/destination paths, byte counts and matching before/after
SHA-256 hashes for all four renamed files, plus the removed calibration symlink.
Historical reports, source snapshots and completed contracts were not rewritten.

To replay a historical contract, restore its pinned source checkout at the
recorded absolute path, copy the matching new-path input bytes to the old path
specified by the relocation record, and verify their SHA-256 hashes. If required
by that historical checkout, recreate its calibration symlink to the restored
old split filename. Restore paths within the historical replay environment;
do not replace the current regular calibration file or edit completed contracts.
The current held-out driver configuration uses the new actual filename; it is
not a replacement for the frozen configuration/source snapshot of a completed run.
