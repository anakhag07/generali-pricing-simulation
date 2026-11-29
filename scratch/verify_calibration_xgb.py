"""Audit the supplied split CSV and frozen XGB artifacts; no fitting or optimization."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss, log_loss, mean_absolute_error, mean_squared_error,
    r2_score, roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.dataset_metadata import (  # noqa: E402
    CALIBRATION_DATASET_PATH, CALIBRATION_XGB_ARTIFACT_PATHS, DATASET_PATH, USED_X_COLS,
)
from data.loader import _load_pickle, _normalize_artifact  # noqa: E402


def _sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _metrics(role, frame, prediction):
    if role == "acceptance":
        y = 1 - frame.is_churn
        return {"roc_auc": roc_auc_score(y, prediction),
                "log_loss": log_loss(y, prediction),
                "brier_score": brier_score_loss(y, prediction),
                "observed_mean": float(y.mean()),
                "predicted_mean": float(np.mean(prediction))}
    y = frame.Y_G_Loss
    return {"mae": mean_absolute_error(y, prediction),
            "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
            "r2": r2_score(y, prediction),
            "observed_mean": float(y.mean()),
            "predicted_mean": float(np.mean(prediction))}


def _predict(bundle, role, frame):
    parts = []
    for start in range(0, len(frame), 32768):
        x = bundle.model_frame(frame.iloc[start:start + 32768])
        assert not x.isna().any().any(), "Unexpected missing transformed inputs"
        parts.append(bundle.model.predict_proba(x)[:, 1] if role == "acceptance"
                     else bundle.model.predict(x))
    prediction = np.concatenate(parts)
    assert np.isfinite(prediction).all()
    return prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT.parent / "results" / "calibration-xgb-verification")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Preserve completed analysis before rerunning into {out}")
    out.mkdir(parents=True, exist_ok=True)
    inputs = [DATASET_PATH, CALIBRATION_DATASET_PATH, *CALIBRATION_XGB_ARTIFACT_PATHS.values()]
    source_paths = [Path(__file__), ROOT / "src/data/loader.py",
                    ROOT / "src/data/feature_processor.py", ROOT / "src/data/dataset_metadata.py"]
    provenance = {str(p.resolve()): _sha256(p) for p in inputs + source_paths}
    a, b = [pd.read_csv(p, sep=";", low_memory=False, float_precision="round_trip")
            for p in inputs[:2]]
    print(f"Loaded canonical {a.shape} and candidate {b.shape}", flush=True)

    # Policy IDs recur over time; the policy/start-date pair is unique in both inputs.
    key = ["id", "start_date"]
    assert not a.duplicated(key).any() and not b.duplicated(key).any()
    ai, bi = a.set_index(key), b.set_index(key)
    assert bi.index.isin(ai.index).all(), "Candidate contains unknown policy/start-date pairs"
    matched = ai.reindex(bi.index)
    comparison = []
    for c in a.columns:
        if c in key:
            differences = 0
        else:
            equal = (matched[c].eq(bi[c]) | (matched[c].isna() & bi[c].isna())).fillna(False)
            differences = int((~equal).sum())
        comparison.append({"column": c, "different_values": differences,
                           "canonical_missing": int(a[c].isna().sum()),
                           "candidate_missing": int(b[c].isna().sum())})
    pd.DataFrame(comparison).to_csv(out / "original_column_comparison.csv", index=False)
    retained = ai.index.isin(bi.index)
    low, high = a.U.quantile([.01, .99])
    expected = a.U.between(low, high).to_numpy()
    summary = {
        "canonical_shape": list(a.shape), "candidate_shape": list(b.shape),
        "added_columns": [c for c in b if c not in a],
        "alignment_key": key, "changed_original_cells": sum(r["different_values"] for r in comparison),
        "candidate_order_matches_filtered_canonical": bool(ai.index[retained].equals(bi.index)),
        "omitted_rows": int((~retained).sum()),
        "exactly_matches_nonmissing_U_between_canonical_01_99_quantiles": bool(np.array_equal(retained, expected)),
        "canonical_U_quantiles": {"0.01": low, "0.99": high},
        "omitted_missing_U": int((~retained & a.U.isna()).sum()),
        "omitted_lower_U_tail": int((~retained & a.U.lt(low)).sum()),
        "omitted_upper_U_tail": int((~retained & a.U.gt(high)).sum()),
        "canonical_duplicate_id_excess_rows": int(a.id.duplicated().sum()),
        "candidate_duplicate_id_excess_rows": int(b.id.duplicated().sum()),
    }
    split = b.split.fillna("unlabeled")
    rows, distributions, missing = [], [], []
    features = ["U", "Y_G_Loss", "X_policy_premium", "X_age", "X_vehicle_age", "X_claim_tot_value"]
    for label, g in b.groupby(split, sort=True):
        rows.append({"split": label, "rows": len(g), "fraction": len(g) / len(b),
                     "complete_X_rows": int(g[list(USED_X_COLS)].notna().all(axis=1).sum()),
                     "acceptance_rate": float(1 - g.is_churn.mean()),
                     "mean_loss": float(g.Y_G_Loss.mean()), "median_loss": float(g.Y_G_Loss.median()),
                     "mean_U": float(g.U.mean()), "mean_premium": float(g.X_policy_premium.mean())})
        for c in features:
            distributions.append({"split": label, "column": c,
                                  **g[c].describe(percentiles=[.01, .25, .5, .75, .99]).to_dict()})
        missing.extend({"split": label, "column": c, "missing": int(g[c].isna().sum())} for c in b)
    pd.DataFrame(rows).to_csv(out / "split_summary.csv", index=False)
    pd.DataFrame(distributions).to_csv(out / "split_distributions.csv", index=False)
    pd.DataFrame(missing).to_csv(out / "missingness_by_split.csv", index=False)
    summary["splits"] = rows
    overlaps = []
    for x, y in [("train", "held_out"), ("train", "unlabeled"), ("held_out", "unlabeled")]:
        ids = set(b.loc[split.eq(x), "id"]) & set(b.loc[split.eq(y), "id"])
        overlaps.append({"split_a": x, "split_b": y, "shared_ids": len(ids)})
    summary["id_overlap"] = overlaps
    duplicated_split = b.assign(split=split).groupby("id").split.nunique()
    cross_ids = duplicated_split[duplicated_split.gt(1)].index
    b.loc[b.id.isin(cross_ids), [*key, "split"]].assign(
        csv_row_index=lambda x: x.index
    ).to_csv(out / "cross_split_records.csv", index=False)

    train = b.loc[split.eq("train")]
    held = b.loc[split.eq("held_out")]
    extra = summary["added_columns"][1:]
    summary["oof_columns_complete_only_on_train"] = bool(
        b.loc[split.eq("train"), extra].notna().all().all()
        and b.loc[~split.eq("train"), extra].isna().all().all())
    summary["classifier_regressor_fold_labels_identical"] = bool(
        train.fold_number_class.equals(train.fold_number_reg))
    summary["probability_complement_max_abs_error"] = float(
        (train.oof_acceptance_proba + train.oof_churn_proba - 1).abs().max())
    summary["saved_residual_max_abs_error"] = float(
        (train.oof_residual - (train.Y_G_Loss - train.oof_premium_pred)).abs().max())
    summary["saved_absolute_error_max_abs_error"] = float(
        (train.oof_absolute_error - train.oof_residual.abs()).abs().max())
    summary["oof_probabilities_in_unit_interval"] = bool(
        train.oof_acceptance_proba.between(0, 1).all() and train.oof_churn_proba.between(0, 1).all())

    metrics, replays, cv_checks, model_metadata = [], [], [], {}
    for role, path in CALIBRATION_XGB_ARTIFACT_PATHS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            raw = _load_pickle(path)
        bundle = _normalize_artifact(raw)
        # Thread limit affects execution resources only, never the saved artifact.
        bundle.model.n_jobs = 1
        field = "oof_acceptance_proba" if role == "acceptance" else "oof_premium_pred"
        fold_col = "fold_number_class" if role == "acceptance" else "fold_number_reg"
        metric_name = "roc_auc" if role == "acceptance" else "mae"
        metadata_keys = ["model_type", "target", "best_fold", "n_folds", "dataset",
                         "n_train", "n_calib", "labeled_dataset_path", "model_features"]
        model_metadata[role] = {k: raw.get(k) for k in metadata_keys}
        model_metadata[role].update({
            "load_warnings": [str(w.message) for w in caught],
            "booster_attributes": bundle.model.get_booster().attributes(),
            "counts_match_csv": raw["n_train"] == len(train) and raw["n_calib"] == len(held),
            "repository_model_frame_features": list(bundle.model.feature_names_in_),
            "n_boosted_rounds": bundle.model.get_booster().num_boosted_rounds(),
        })
        raw["cv_results"].to_csv(out / f"{role}_artifact_cv_results.csv", index=False)
        metrics.append({"model": role, "evaluation": "saved_five_fold_oof", "rows": len(train),
                        **_metrics(role, train, train[field])})
        prediction = _predict(bundle, role, train)
        for fold, g in train.groupby(fold_col):
            mask = train[fold_col].eq(fold).to_numpy()
            difference = prediction[mask] - g[field].to_numpy()
            replays.append({"model": role, "csv_fold": int(fold), "rows": len(g),
                            "exported_best_fold_zero_based": raw["best_fold"],
                            "mean_abs_prediction_difference": float(np.abs(difference).mean()),
                            "max_abs_prediction_difference": float(np.abs(difference).max()),
                            "fraction_close_rtol_1e-6_atol_1e-6": float(np.isclose(
                                prediction[mask], g[field], rtol=1e-6, atol=1e-6).mean())})
            saved_metric = _metrics(role, g, g[field])[metric_name]
            recorded = float(raw["cv_results"].set_index("fold").loc[int(fold), metric_name])
            cv_checks.append({"model": role, "fold": int(fold), "metric": metric_name,
                              "csv_value": saved_metric, "artifact_value": recorded,
                              "absolute_difference": abs(saved_metric - recorded)})
        held_prediction = _predict(bundle, role, held)
        metrics.append({"model": role, "evaluation": "held_out_repository_inference",
                        "rows": len(held), **_metrics(role, held, held_prediction)})
        pd.DataFrame({"candidate_csv_row_index": held.index, "prediction": held_prediction}).to_csv(
            out / f"{role}_held_out_predictions.csv", index=False)
        print(f"Finished {role} inference and fold checks", flush=True)
    pd.DataFrame(metrics).to_csv(out / "prediction_metrics.csv", index=False)
    pd.DataFrame(replays).to_csv(out / "model_oof_replay.csv", index=False)
    pd.DataFrame(cv_checks).to_csv(out / "stored_cv_metric_comparison.csv", index=False)
    summary["model_metadata"] = model_metadata
    summary["model_oof_replay"] = replays
    summary["prediction_metrics"] = metrics
    summary["inference_limitation"] = (
        "Held-out metrics use the repository's saved-preprocessor inference. Compare the exported "
        "fold with its OOF rows before treating these as a reproduction of the training pipeline. "
        "Counts/features are evidence of association, not proof of training-row exclusion. "
        "No training row manifest, split seed or exact calibration-split training source was supplied.")
    summary["provenance"] = provenance
    summary["environment"] = {"python": platform.python_version(), **{
        name: importlib.metadata.version(name) for name in ["numpy", "pandas", "scikit-learn", "xgboost"]}}
    assert all(_sha256(Path(p)) == digest for p, digest in provenance.items())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    artifacts = {p.name: _sha256(p) for p in sorted(out.iterdir()) if p.is_file()}
    (out / "artifact_checksums.json").write_text(json.dumps(artifacts, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
