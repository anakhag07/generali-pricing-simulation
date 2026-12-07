"""Cache the model_processing smoother for the pinned 20k/4,999 cohorts.

This prepares acceptance curves only. It neither fits phi nor optimizes a policy.
The original wrapper supplies prediction and curve classes; the repository's
existing full-cache format provides vectorized, version-independent inference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys
import time
from types import MethodType

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from data.full_monotone_spline_cache import (
    FULL_CACHE_FORMAT, FULL_CACHE_SCHEMA_VERSION, REPRESENTATION,
    ShardedMonotoneSplineCache, write_cache_shard,
)
from experiments.provenance import file_record, write_json_atomic
from scratch.generali_previous_year_mlp_optimization import compatible_wrapper_probabilities

ANCHORS = np.linspace(0., .16, 17)
PROBES = np.array([-.1, 0., .08, .10, .14, .16, .18, .20])


def checked(record):
    path = Path(record["path"])
    if file_record(path)["sha256"] != record["sha256"]:
        raise ValueError(f"Input changed: {path}")
    return path


def load_wrapper(path, processing_root):
    """Load the original wrapper with its NumPy-2 scalar extraction repaired.

    The saved wrapper is unpatched, so its pickle has no bound-method dependency.
    The portable cache is preferable for batched policy optimization.
    """
    sys.path.insert(0, str(processing_root))
    with Path(path).open("rb") as stream:
        wrapper = pickle.load(stream)
    wrapper.predict_proba = MethodType(compatible_wrapper_probabilities, wrapper)
    return wrapper


def anchor_predictions(wrapper, frame):
    # Same synthetic grid and U synchronization as wrapper.fit_smoother, with
    # preprocessing batched across profiles. Premium helper columns do not enter
    # the frozen model's feature list.
    expanded = frame.iloc[np.repeat(np.arange(len(frame)), len(ANCHORS))].copy()
    expanded["U"] = np.tile(ANCHORS, len(frame))
    return wrapper._raw_predict_proba(expanded)[:, 1].reshape(len(frame), -1)


def build(cohort, output, processing_root, chunk_size=512):
    if output.exists() and any(p.name != "launch" for p in output.iterdir()):
        raise FileExistsError(f"Refuse to overwrite cache: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    contract_path = cohort / "contract.json"
    parent = json.loads(contract_path.read_text())
    model_path = checked(parent["models"]["acceptance"])
    sys.path.insert(0, str(processing_root))
    from black_box_objective import SmoothedXGBoostWrapper
    from src.smoothing.curve_specifications import SELFFIT_CURVE_FUNCTIONS
    with model_path.open("rb") as stream:
        artifact = pickle.load(stream)
    model = artifact["model"]
    model.n_jobs = 1
    model.get_booster().set_param({"nthread": 1})
    native_hash = hashlib.sha256(model.get_booster().save_raw()).hexdigest()
    prep = artifact["preprocessor"]
    wrapper = SmoothedXGBoostWrapper(model, prep, u_col="U")
    fitter = SELFFIT_CURVE_FUNCTIONS["monotone_smoothing_spline"]
    columns = list(dict.fromkeys(["source_row_index", "id", "start_date", "split", "U", *prep["x_feature_cols"]]))
    opt = pd.read_csv(checked(parent["rows"]), usecols=columns, float_precision="round_trip")
    cal = pd.read_csv(checked(parent["calibration_rows"]), usecols=columns, float_precision="round_trip")
    assert len(opt) == 20000 and len(cal) == 4999
    assert opt.split.eq("train").all() and cal.split.eq("held_out").all()
    frame = pd.concat([opt.assign(role="optimization"), cal.assign(role="calibration")], ignore_index=True)
    frame = frame.sort_values("source_row_index").reset_index(drop=True)
    assert frame.id.astype(str).is_unique and frame.source_row_index.is_unique
    # Match the historical full-cache weighting recipe, estimated using only the
    # optimization training covariates. Calibration values do not set weights.
    weights = opt.U.round(2).value_counts(normalize=True).reindex(ANCHORS.round(2), fill_value=0.).to_numpy(float)
    np.save(output / "fit_weights.npy", weights, allow_pickle=False)
    frame.to_csv(output / "profiles.csv", index=False)
    rows = frame.source_row_index.to_numpy(np.int64)
    np.save(output / "eligible_row_indices.npy", rows, allow_pickle=False)

    # Verify the batched path against the unchanged wrapper's own fitter before
    # running the full cohort. The sample covers both populations deterministically.
    sample = pd.concat([opt.iloc[:32], cal.iloc[:32]], ignore_index=True)
    profiles = {str(r.id): sample.iloc[[i]].assign(accepted_premium=r.X_policy_premium)
                for i, r in sample.iterrows()}
    reference = SmoothedXGBoostWrapper(model, prep, u_col="U")
    tick = time.perf_counter()
    reference.fit_smoother(profiles, "monotone_smoothing_spline", 16, sigma=weights, n_jobs=1)
    wrapper_seconds = time.perf_counter() - tick
    assert reference.covered_policies() == set(profiles), "Wrapper silently dropped curves"
    sample_churn = anchor_predictions(wrapper, sample)
    tick = time.perf_counter()
    sample_curves = [fitter(ANCHORS, y, weights) for y in sample_churn]
    batch_seconds = time.perf_counter() - tick
    queries = np.unique(np.r_[np.linspace(-.15, .5, 1301), ANCHORS])
    max_wrapper_error = 0.
    for pid, curve in zip(sample.id.astype(str), sample_curves, strict=True):
        error = np.max(abs(curve(queries) - reference._curves[pid](queries)))
        max_wrapper_error = max(max_wrapper_error, float(error))
        np.testing.assert_allclose(curve(queries), reference._curves[pid](queries), atol=1e-13, rtol=0.)
    benchmark = dict(profiles=len(sample), wrapper_fit_seconds=wrapper_seconds,
                     batched_curve_fit_seconds=batch_seconds, max_wrapper_abs_error=max_wrapper_error,
                     projected_curve_fit_seconds=batch_seconds * len(frame) / len(sample))
    write_json_atomic(output / "benchmark.json", benchmark)
    print(json.dumps({"benchmark": benchmark}), flush=True)

    shards, fit_seconds, save_seconds = [], 0., 0.
    max_cache_error = 0.
    wrapper._function_name, wrapper._max_pi_fit = "monotone_smoothing_spline", 16
    all_curves = {}
    for start in range(0, len(frame), chunk_size):
        stop = min(start + chunk_size, len(frame))
        part = frame.iloc[start:stop]
        tick = time.perf_counter()
        churn = anchor_predictions(wrapper, part)
        curves = [fitter(ANCHORS, y, weights) for y in churn]
        duration = time.perf_counter() - tick
        fit_seconds += duration
        grid = curves[0].interp.x
        values = np.stack([c.interp(grid) for c in curves])
        derivatives = np.stack([c.interp.derivative()(grid) for c in curves])
        slopes = np.array([c.slope_p for c in curves])
        assert np.isfinite(slopes).all() and np.all(slopes >= -1e-12)
        for curve in curves:
            q = 1. - curve(queries)
            assert np.isfinite(q).all() and np.all((q >= 0.) & (q <= 1.))
            assert np.max(np.diff(q)) <= 1e-12
        tick = time.perf_counter()
        stamp = datetime.now(timezone.utc).isoformat()
        index = len(shards)
        metadata = write_cache_shard(output, shard_index=index, start_position=start,
            stop_position=stop, row_indices=rows[start:stop], customer_ids=part.id.astype(str),
            action_grid=grid, churn_values=values, churn_derivatives=derivatives,
            upper_slopes=slopes, storage_dtype="float64", fit_seconds=duration,
            started_at=stamp, finished_at=stamp)
        save_seconds += time.perf_counter() - tick
        shards.append({**metadata, "path": f"shards/shard_{index:05d}"})
        all_curves.update(zip(part.id.astype(str), curves, strict=True))
        print(f"Fitted and saved {stop}/{len(frame)}; fit {fit_seconds:.1f}s; write/validate {save_seconds:.1f}s", flush=True)
    assert len(all_curves) == len(frame)
    wrapper._curves = all_curves
    assert hashlib.sha256(model.get_booster().save_raw()).hexdigest() == native_hash
    tick = time.perf_counter()
    wrapper_path = output / "acceptance_model_xgb_calib_split_smoothed.pkl"
    wrapper.save(wrapper_path)
    wrapper_save_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    reloaded = load_wrapper(wrapper_path, processing_root)
    wrapper_load_seconds = time.perf_counter() - tick
    assert reloaded.covered_policies() == set(frame.id.astype(str))
    assert hashlib.sha256(reloaded._model.get_booster().save_raw()).hexdigest() == native_hash
    index_record = file_record(output / "eligible_row_indices.npy")
    index_record["path"] = "eligible_row_indices.npy"
    manifest = dict(schema_version=FULL_CACHE_SCHEMA_VERSION, format=FULL_CACHE_FORMAT,
        representation=REPRESENTATION, row_count=len(frame), shards=shards,
        eligible_row_indices=index_record, source_model=file_record(model_path),
        parent_contract=file_record(contract_path), profiles=file_record(output / "profiles.csv"),
        wrapper=file_record(wrapper_path), native_booster_sha256=native_hash,
        model_processing_root=str(processing_root),
        config=dict(anchor_u=ANCHORS.tolist(), dense_grid_size=500, storage_dtype="float64",
                    weighting="Rounded logged-U frequencies from the 20k optimization covariates only; zero weights floored to 1e-9",
                    weights=weights.tolist(), tail_semantics="constant below 0; clipped endpoint tangent above 0.16",
                    next_comparison_acceptance_floor=.88), validation={"status": "pending"})
    write_json_atomic(output / "manifest.json", manifest)
    cache = ShardedMonotoneSplineCache(output, verify_checksums=True)
    np.testing.assert_array_equal(cache.customer_ids(rows), frame.id.astype(str))
    # Validate serialized inference for every curve, including the extrapolation
    # range and logged actions; a missing row is an error, never raw fallback.
    for start in range(0, len(frame), chunk_size):
        part = frame.iloc[start:start+chunk_size]
        query_rows = part.source_row_index.to_numpy(np.int64)
        expected = np.stack([1.-all_curves[str(pid)](queries) for pid in part.id])
        actual = cache.acceptance(query_rows, queries)
        error = np.max(abs(actual-expected))
        max_cache_error = max(max_cache_error, float(error))
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0.)
        assert np.max(np.diff(actual, axis=1)) <= 1e-12
        logged = cache.acceptance(query_rows, part.U.to_numpy(float), pairwise=True)
        np.testing.assert_allclose(reloaded.predict_proba(part)[:, 0], logged, atol=1e-12, rtol=0.)
    diagnostics = []
    for role, part in (("optimization", opt), ("calibration", cal)):
        for action in ["logged", *PROBES]:
            query = part.copy()
            if action != "logged":
                query["U"] = action
            raw = wrapper._raw_predict_proba(query)[:, 0]
            smooth = cache.acceptance(query.source_row_index.to_numpy(np.int64), query.U.to_numpy(float), pairwise=True)
            diagnostics.append(dict(role=role, action=action, raw_acceptance=float(raw.mean()),
                                    smoothed_acceptance=float(smooth.mean()),
                                    mean_absolute_change=float(np.mean(abs(raw-smooth)))))
    pd.DataFrame(diagnostics).to_csv(output / "acceptance_diagnostics.csv", index=False)
    # Replay the already-solved naive policy only; do not select a policy on a grid.
    policy_path = cohort / "tasks/raw_xgb__none__naive/policy.npz"
    with np.load(policy_path, allow_pickle=False) as saved:
        actions = saved["actions"]
    replay = float(cache.acceptance(opt.source_row_index.to_numpy(np.int64), actions, pairwise=True).mean())
    sources = []
    for path, relative in [(Path(__file__), Path("scratch") / Path(__file__).name),
            (ROOT / "src/data/full_monotone_spline_cache.py", Path("src/data/full_monotone_spline_cache.py")),
            (ROOT / "scratch/generali_previous_year_mlp_optimization.py", Path("scratch/generali_previous_year_mlp_optimization.py")),
            *[(p, Path("model_processing") / p.relative_to(processing_root)) for p in
              [processing_root / "black_box_objective.py", processing_root / "src/smoothing/churn_smoother.py",
               processing_root / "src/smoothing/curve_specifications.py"]]]:
        destination = output / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        sources.append(dict(source=file_record(path), snapshot=file_record(destination)))
    manifest.update(sources=sources, timing=dict(fit_seconds=fit_seconds,
        shard_write_and_validate_seconds=save_seconds, wrapper_save_seconds=wrapper_save_seconds,
        wrapper_load_seconds=wrapper_load_seconds, total_seconds=time.perf_counter()-started),
        validation=dict(status="passed", monotonic_profiles=len(frame), missing_profiles=0,
            model_unchanged=True, wrapper_parity_profiles=len(sample), max_wrapper_abs_error=max_wrapper_error,
            serialized_parity_profiles=len(frame), max_cache_abs_error=max_cache_error,
            raw_naive_policy_replay_acceptance=replay, raw_naive_policy=file_record(policy_path)))
    write_json_atomic(output / "manifest.json", manifest)
    print(json.dumps({"status": "complete", "timing": manifest["timing"], "validation": manifest["validation"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processing-root", type=Path, required=True)
    args = parser.parse_args()
    build(args.cohort, args.output, args.processing_root)
