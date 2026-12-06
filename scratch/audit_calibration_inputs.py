"""Audit renamed Generali inputs without fitting models, phi, or optimizing actions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import pickle
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import PPoly
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.dataset_metadata import (  # noqa: E402
    CALIBRATION_DATASET_PATH, CALIBRATION_SMOOTHED_ACCEPTANCE_PATH,
    CALIBRATION_XGB_ARTIFACT_PATHS, DATASET_PATH, HELDOUT_PREV_YEAR_DATASET_PATH,
    USED_X_COLS,
)
from data.loader import _load_pickle, _normalize_artifact  # noqa: E402


def _hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read(path):
    df = pd.read_csv(path, sep=";", low_memory=False, float_precision="round_trip")
    raw = df.Y_G_Loss
    parsed = pd.to_numeric(raw.astype(str).str.replace(",", ".", regex=False), errors="raise")
    df["Y_G_Loss"] = parsed
    return df, {"raw_loss_dtype": str(raw.dtype),
                "decimal_comma_rows": int(raw.astype(str).str.contains(",").sum()),
                "loss_parse_missing": int(parsed.isna().sum())}


def _saved_churn(curve, u):
    # Evaluate stored polynomial coefficients independently. This is not wrapper
    # inference or a refit, and does not modify the deserialized interpolator.
    interp = curve.interp
    coeff = interp._c if hasattr(interp, "_c") else interp.c
    knots = interp._x if hasattr(interp, "_x") else interp.x
    polynomial = PPoly(coeff, knots, extrapolate=False)
    values = np.clip(polynomial(u), 0, 1)
    values = np.where(u < curve.x_min, curve.p_min, values)
    values = np.where(u > curve.x_max, np.clip(
        curve.p_max + curve.slope_p * (u - curve.x_max), 0, 1), values)
    return values


def _scores(y, p):
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    return {"rows": len(y), "observed_acceptance": float(np.mean(y)),
            "predicted_acceptance": float(np.mean(p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "log_loss": float(log_loss(y, p, labels=[0, 1]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT.parent / "results/calibration-inputs-eda")
    parser.add_argument("--model-source", type=Path, default=ROOT.parent / "model_processing")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Archive existing outputs with checksums before reusing {out}")
    source = args.model_source.resolve()
    sys.path.insert(0, str(source))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with CALIBRATION_SMOOTHED_ACCEPTANCE_PATH.open("rb") as handle:
            wrapper = pickle.load(handle)
        base_payload = _load_pickle(CALIBRATION_XGB_ARTIFACT_PATHS["acceptance"])
    base = _normalize_artifact(base_payload, probability_target="acceptance")
    wrapper._model.get_booster().set_param({"nthread": 1})
    base.model.get_booster().set_param({"nthread": 1})
    paths = {"train_test": DATASET_PATH, "calibration_file": CALIBRATION_DATASET_PATH,
             "previous_year": HELDOUT_PREV_YEAR_DATASET_PATH}
    frames, parse = {}, {}
    for label, path in paths.items():
        frames[label], parse[label] = _read(path)
        print(f"Read {label}: {frames[label].shape}", flush=True)
    previous, calibration = frames["previous_year"], frames["calibration_file"]
    train_ids = calibration.loc[calibration.split.eq("train"), "id"]
    cohorts = {"previous_year": previous, "train_test": frames["train_test"]}
    for label in ("train", "held_out", "unlabeled"):
        cohorts[f"calibration_{label}"] = calibration.loc[
            calibration.split.fillna("unlabeled").eq(label)]
    cohorts["calibration_eligible"] = calibration.loc[
        calibration.split.eq("held_out") & ~calibration.id.isin(train_ids)
        & calibration[list(USED_X_COLS) + ["U"]].notna().all(axis=1)]

    summary, dates, missing, distributions, categories, overlaps = [], [], [], [], [], []
    diagnostic_cols = ["U", "X_policy_premium", "Y_G_Loss", "X_age", "X_vehicle_age"]
    for label, df in cohorts.items():
        complete = df[list(USED_X_COLS) + ["U"]].notna().all(axis=1)
        summary.append({"cohort": label, "rows": len(df),
                        "complete_X_U": int(complete.sum()),
                        "acceptance_rate": float(1 - df.is_churn.mean()),
                        "mean_premium": float(df.X_policy_premium.mean()),
                        "mean_U": float(df.U.mean()), "mean_loss_field": float(df.Y_G_Loss.mean()),
                        "duplicate_id_excess": int(df.id.duplicated().sum()),
                        "duplicate_policy_start_excess": int(df.duplicated(["id", "start_date"]).sum()),
                        "cached_curve_rows": int(df.id.astype(str).isin(wrapper._curves).sum())})
        for col in df:
            missing.append({"cohort": label, "column": col, "dtype": str(df[col].dtype),
                            "missing": int(df[col].isna().sum()),
                            "blank_strings": int(df[col].astype(str).str.strip().eq("").sum())})
        for col in ["start_date", "end_date", "check_date"]:
            dt = pd.to_datetime(df[col], errors="coerce")
            for year, count in dt.dt.year.value_counts(dropna=False).sort_index().items():
                dates.append({"cohort": label, "column": col, "year": year, "rows": int(count),
                              "minimum": str(dt.min()), "maximum": str(dt.max()),
                              "unparsed": int((dt.isna() & df[col].notna()).sum())})
        for col in diagnostic_cols:
            distributions.append({"cohort": label, "column": col,
                                  **df[col].describe(percentiles=[.01, .25, .5, .75, .99]).to_dict()})
        for col in wrapper._prep["categorical_cols"]:
            for value, count in df[col].value_counts(dropna=False).items():
                categories.append({"cohort": label, "column": col,
                                   "value": str(value), "rows": int(count)})
    for label, df in cohorts.items():
        if label == "previous_year":
            continue
        overlaps.append({"cohort": label, "previous_year_shared_ids": int(previous.id.isin(df.id).sum()),
                         "previous_year_shared_records": int(pd.MultiIndex.from_frame(
                             previous[["id", "start_date"]]).isin(pd.MultiIndex.from_frame(
                                 df[["id", "start_date"]])).sum())})

    cached = calibration.loc[calibration.id.astype(str).isin(wrapper._curves)].copy()
    assert not cached.id.duplicated().any()
    assert len(cached) == len(wrapper._curves)
    try:
        wrapper.predict_proba(cached.head(1))
        wrapper_status = {"success": True}
    except Exception as exc:
        wrapper_status = {"success": False, "error_type": type(exc).__name__, "error": str(exc)}
    grid = np.linspace(0, .16, 161)
    query = cached.loc[cached.index.repeat(len(grid))].reset_index(drop=True)
    query["U"] = np.tile(grid, len(cached))
    raw_grid = wrapper._raw_predict_proba(query)[:, 0].reshape(len(cached), -1)
    smooth_grid = np.array([1 - _saved_churn(wrapper._curves[str(pid)], grid) for pid in cached.id])
    assert np.isfinite(smooth_grid).all()
    curve_table = pd.DataFrame({"id": np.repeat(cached.id.to_numpy(), len(grid)),
                               "U": np.tile(grid, len(cached)),
                               "embedded_raw_acceptance": raw_grid.ravel(),
                               "saved_coefficient_acceptance": smooth_grid.ravel()})
    curve_checks = [{"id": int(pid), "minimum_acceptance": float(y.min()),
                     "maximum_acceptance": float(y.max()),
                     "increasing_grid_steps": int((np.diff(y) > 1e-10).sum()),
                     "mean_abs_smoothing_change": float(np.abs(y - raw_grid[i]).mean())}
                    for i, (pid, y) in enumerate(zip(cached.id, smooth_grid))]
    metrics, comparisons = [], []
    predictions = []
    for label in ["previous_year", "calibration_eligible"]:
        df = cohorts[label]
        df = df.loc[df[list(USED_X_COLS) + ["U"]].notna().all(axis=1)]
        raw = wrapper._raw_predict_proba(df)[:, 0]
        supplied = base.model.predict_proba(base.model_frame(df))[:, 1]
        y = 1 - df.is_churn.to_numpy()
        for name, p in [("embedded_raw_xgb", raw), ("supplied_calibration_xgb", supplied)]:
            metrics.append({"cohort": label, "model": name, **_scores(y, p)})
        comparisons.append({"cohort": label, "rows": len(df),
                            "mean_abs_prediction_difference": float(np.abs(raw - supplied).mean()),
                            "max_abs_prediction_difference": float(np.abs(raw - supplied).max())})
        predictions.append(pd.DataFrame({"cohort": label, "id": df.id.to_numpy(),
                                          "start_date": df.start_date.to_numpy(), "U": df.U.to_numpy(),
                                          "observed_acceptance": y, "embedded_raw_xgb": raw,
                                          "supplied_calibration_xgb": supplied}))
    fallback_sample = previous.dropna(subset=wrapper.model_features).head(50)
    fallback_equal = np.array_equal(wrapper.predict_proba(fallback_sample),
                                    wrapper._raw_predict_proba(fallback_sample))
    source_paths = [Path(__file__), ROOT / "src/data/dataset_metadata.py",
                    ROOT / "src/data/loader.py", ROOT / "src/data/feature_processor.py",
                    source / "black_box_objective.py", source / "preprocessing.py",
                    source / "src/smoothing/curve_specifications.py",
                    source / "src/smoothing/churn_smoother.py"]
    input_paths = [*paths.values(), CALIBRATION_SMOOTHED_ACCEPTANCE_PATH,
                   *CALIBRATION_XGB_ARTIFACT_PATHS.values()]
    result = {
        "dataset_roles": {"train_test": "legacy training/test source",
                          "calibration_file": "held_out only, with eligibility and ID exclusions",
                          "previous_year": "reserved for fitting phi", "optimization": "undecided"},
        "parsing": parse, "cohorts": summary, "previous_year_overlap": overlaps,
        "previous_year_prediction_columns": [c for c in previous if any(
            term in c.lower() for term in ("pred", "proba", "oof"))],
        "previous_year_loss_semantics": "Observed versus predicted origin is not established by this file.",
        "previous_year_U_formula_max_error": float(np.nanmax(np.abs(
            previous.U - (previous.X_upcoming_premium / previous.X_policy_premium - 1)))),
        "model": {"class": type(wrapper).__module__ + "." + type(wrapper).__name__,
                  "smoother": wrapper._function_name, "max_pi_fit": wrapper._max_pi_fit,
                  "features": wrapper.model_features, "curves": len(wrapper._curves),
                  "wrapper_probability_columns": ["acceptance", "churn"],
                  "base_classifier_probability_columns": ["churn", "acceptance"],
                  "embedded_trees_equal_supplied": wrapper._model.get_booster().get_dump(
                      dump_format="json") == base.model.get_booster().get_dump(dump_format="json"),
                  "cached_wrapper_inference": wrapper_status,
                  "previous_year_50_row_fallback_equal": bool(fallback_equal),
                  "curve_evaluation": "Independent PPoly evaluation of saved coefficients; no refit or pickle modification",
                  "grid": {"min": 0, "max": .16, "points": len(grid)},
                  "curve_minimum_acceptance": float(smooth_grid.min()),
                  "curve_maximum_acceptance": float(smooth_grid.max()),
                  "increasing_grid_steps": int((np.diff(smooth_grid, axis=1) > 1e-10).sum()),
                  "load_warnings": sorted(set(str(w.message) for w in caught))},
        "prediction_metrics": metrics, "embedded_vs_supplied": comparisons,
        "method": "All rows for tables; deterministic fixed grids and first four covered records for figures; no random sampling, fitting, or optimization.",
        "provenance": {"inputs": {str(p.resolve()): _hash(p) for p in input_paths},
                       "sources": {str(p.resolve()): _hash(p) for p in source_paths},
                       "packages": {p: importlib.metadata.version(p) for p in
                                    ["numpy", "pandas", "scipy", "xgboost", "scikit-learn", "matplotlib"]}},
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("cohort_summary", summary), ("date_years", dates), ("schema_missingness", missing),
                       ("distributions", distributions), ("categorical_counts", categories),
                       ("previous_year_overlap", overlaps), ("curve_checks", curve_checks),
                       ("prediction_metrics", metrics), ("embedded_vs_supplied", comparisons)]:
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    curve_table.to_csv(out / "saved_curve_coordinates.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "logged_action_predictions.csv", index=False)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plt.rcParams.update({"figure.titlesize": 16, "axes.titlesize": 14, "axes.labelsize": 12,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, col, label in zip(axes.flat, diagnostic_cols[:4],
                              ["Logged price change U", "Policy premium", "Y_G_Loss (origin unverified)", "Age"]):
        for name, title in [("previous_year", "Previous year"), ("calibration_held_out", "Calibration held out")]:
            values = np.sort(cohorts[name][col].dropna().to_numpy())
            ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=title)
        ax.set(xlabel=label, ylabel="Cumulative proportion")
        ax.legend()
    fig.suptitle("Cohort distributions (full observed ranges)")
    fig.savefig(out / "cohort_distributions.pdf", format="pdf")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for i, ax in enumerate(axes.flat):
        ax.step(grid, raw_grid[i], where="post", label="Embedded raw XGBoost")
        ax.plot(grid, smooth_grid[i], label="Saved spline coefficients")
        ax.set(xlabel="Price change U", ylabel="Acceptance probability", title=f"Covered profile {i + 1}")
        ax.legend()
    fig.suptitle("Saved curves evaluated independently of wrapper inference")
    fig.savefig(out / "saved_smoothing_curves.pdf", format="pdf")
    plt.close(fig)
    (out / "artifact_checksums.json").write_text(json.dumps(
        {p.name: _hash(p) for p in sorted(out.iterdir()) if p.is_file()}, indent=2) + "\n")
    print(json.dumps({"output": str(out), "model": result["model"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
