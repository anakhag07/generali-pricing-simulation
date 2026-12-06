# Calibration-split XGBoost audit — 2026-11-28

**Path migration, 2026-12-05:** the filenames below describe the original audit.
`dataset.csv` is now the real file `dataset-train-test.csv`, and
`df_raw_single_year_with_predictions_tp_split.csv` is now the real file
`dataset-calibration-split.csv` (its former symlink was removed). Bytes and completed
audit outputs are unchanged. The audit driver uses current metadata paths. See the
[current input guide](calibration_inputs_eda.md) and its relocation record for replay.

The supplied CSV is an exact filtered subset of `dataset.csv`, with eight added
columns. It is **not** the complete original dataset with only a holdout flag.
The two XGBoost artifacts have matching split counts and expected features, but
their predictions and stored CV metrics do not reproduce the CSV's OOF results.
Their association with the same exact training run remains unverified.

## Dataset identity

| Check | Result |
|---|---:|
| Original `src/data/dataset.csv` | 740,667 rows × 28 columns |
| `src/data/df_raw_single_year_with_predictions_tp_split.csv` | 705,311 rows × 36 columns |
| Original cells changed in retained rows | 0 |
| Rows omitted | 35,356 (4.77%) |
| Omitted because `U` is missing | 20,960 |
| Omitted below original 1st percentile of `U` | 7,198 |
| Omitted above original 99th percentile of `U` | 7,198 |

Matching uses `(id, start_date)`, which is unique in both files. `id` alone is
not unique: there are 100 excess repeated-ID rows in the original and 87 in the
candidate. All retained original values match exactly after round-trip float
parsing, including missing values; their original relative order is preserved.
The candidate row set is exactly reproduced by
`dataset.U.between(dataset.U.quantile(.01), dataset.U.quantile(.99))`.
The two thresholds are −0.1144650244420783 and 0.4327732876659728. Missing `U`
values fail this filter. No other row exclusions are needed to explain the CSV.

The eight added columns are `split`, `fold_number_class`,
`oof_acceptance_proba`, `oof_churn_proba`, `fold_number_reg`,
`oof_premium_pred`, `oof_residual`, and `oof_absolute_error`.
Despite its name, `oof_premium_pred` corresponds to the `Y_G_Loss` prediction:
`oof_residual == Y_G_Loss - oof_premium_pred` holds exactly on every train row.
Acceptance/churn probabilities sum to one exactly, stay in [0, 1], and
`oof_absolute_error == abs(oof_residual)` also holds exactly.

## Split and descriptive checks

| Split | Rows | Share of CSV | Acceptance rate | Mean loss | Mean premium | Mean `U` |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 530,093 | 75.16% | 88.331% | 152.487 | 252.928 | 0.085400 |
| `held_out` | 5,000 | 0.71% | 88.660% | 152.549 | 252.752 | 0.086123 |
| Missing split label | 170,218 | 24.13% | 86.995% | 151.961 | 395.060 | 0.082005 |

All train and held-out rows have complete model covariates. Of the unlabeled
rows, 4,596 have at least one missing model covariate; 165,622 are complete.
Thus missing covariates alone do not explain why these rows are unlabeled.
The unlabeled group also has substantially higher mean premium. Do not silently
classify this group as held out, train, or a representative calibration cohort.
The supplied files do not establish the additional training-pool filter.

The train and held-out groups are similar on these aggregate summaries, but
that does not prove a random or independent split. One ID occurs in both groups
at different start dates; another ID spans train and unlabeled rows. No exact
policy/start-date record spans groups. The split is therefore not fully disjoint
by ID. Local record keys and CSV row positions are in `cross_split_records.csv`.

Only train rows have OOF predictions and fold labels. Held-out and unlabeled
rows have all seven of those fields missing. Classifier and regressor fold
labels agree on every train row: folds 1–3 each have 106,019 rows and folds 4–5
each have 106,018 rows.

## Artifact verification and its limits

Both pickles contain a fitted XGBoost estimator, a fitted `FeatureProcessor`,
five-fold CV results, `dataset="df_train"`, `n_train=530093`, and `n_calib=5000`.
The acceptance classifier uses the existing 19 state features plus `U` and
targets acceptance. The loss regressor uses the existing 18 loss features and
targets `Y_G_Loss`. Neither consumes split flags or OOF columns as features.

These are selected fold models, rather than demonstrated refits on all 530,093
train rows. Acceptance records `best_fold=4`, consistent with one-based CV fold
5; loss records `best_fold=2`, consistent with fold 3. Their CV tables record
approximately 424,074–424,075 fitting rows and 106,018–106,019 validation rows
per fold. Each saved model has 200 boosted rounds.

Using the repository's existing artifact normalization and saved preprocessing:

| Export | Corresponding OOF fold | Mean absolute prediction difference | Maximum difference |
|---|---:|---:|---:|
| Acceptance | 5 | 0.011025 probability | 0.181531 |
| Loss | 3 | 5.337125 | 139.315887 |

No fold reproduces the saved predictions. This is not merely the expected
difference between a single selected model and the other four fold models.
In addition, metrics recomputed **directly from the CSV**, without model loading,
differ from the pickle's stored CV metrics on every fold. For example:

- Acceptance fold 5: CSV AUC 0.682105 versus artifact AUC 0.684148.
- Loss fold 3: CSV MAE 29.322160 versus artifact MAE 28.842827.

The environment emits XGBoost's older-serialization warning when loading these
pickles, although inference succeeds. This is a compatibility caveat, but it
cannot explain the independent CSV-versus-stored-metric differences. Possible
causes include exports from different fits or a different fold/row mapping;
the supplied files do not identify the cause. No pickle contents were changed.

The artifacts record the historical path `artifacts\df_middle_with_split.csv`.
They do not contain an exact training-row manifest or split seed, and the exact
calibration-split training source was not supplied. Metadata agreement therefore
does not prove that every held-out record was excluded during training or model
selection. Resolve the OOF/export discrepancy before relying on that provenance.

## Descriptive predictive performance

| Metric | CSV's five-fold OOF predictions | Saved models on 5,000 held-out rows |
|---|---:|---:|
| Acceptance ROC AUC | 0.678636 | 0.672303 |
| Acceptance log loss | 0.338290 | 0.334466 |
| Acceptance Brier score | 0.098010 | 0.096381 |
| Loss MAE | 29.228906 | 28.884213 |
| Loss RMSE | 49.069509 | 47.997335 |
| Loss R² | 0.632182 | 0.646885 |

The held-out column describes inference in the current repository environment;
it is not a verified reproduction of the original training evaluation. It also
evaluates a single exported model, whereas the OOF column combines five models.
Mean predicted loss is 142.711 versus observed 152.487 in OOF rows, and 143.387
versus observed 152.549 in held-out rows, indicating average underprediction.
These are diagnostics at observed actions; no models were fitted, policies
optimized, or calibration bands constructed.

## Locations, reproduction, and validation

The two original files were moved unchanged to:

- `src/data/models/calibration-xgb/acceptance_model_xgb_calib_split.pkl`
- `src/data/models/calibration-xgb/financial_loss_model_xgb_calib_split.pkl`

Their original/destination paths, sizes and matching SHA-256 hashes are in the
[relocation record](../scratch/retired_experiments/calibration_xgb_relocation_20261128.json).
`data.dataset_metadata` records the new analysis paths separately from the
unchanged runtime model registry. Runtime model `--prune` preserves this folder.

The single deliverables folder is
[`results/calibration-xgb-verification/`](../../results/calibration-xgb-verification/).
It contains `summary.json`, original-column comparison, split and missingness
tables, distributions, cross-split record keys, stored CV tables and comparisons,
per-fold prediction replay errors, metrics, held-out predictions, and checksums.
`summary.json` pins all input files, analysis/inference source hashes, and package
versions. The analysis is deterministic and does not sample or generate figures.

From the simulation checkout, activate `simulation_env` and run:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scratch/verify_calibration_xgb.py
```

The driver refuses to overwrite a nonempty output directory. For a future
revision, archive the existing deliverables with hashes, record the relocation,
and then regenerate the current folder. Retain the original CSVs and pickles.

All 30 focused tests passed, covering the existing data loaders, canonical
metadata, model inference, artifact hierarchy, and a regression check that runtime
pruning preserves calibration artifacts. Generated metadata API documentation was
refreshed. The default `main.py` launches a full-data GPU optimization;
it is unrelated to this analysis and was not run. No simulation behavior changed.
