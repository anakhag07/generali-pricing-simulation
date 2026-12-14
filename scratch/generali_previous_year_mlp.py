"""Previous-year-only GPU representation comparison; see MATH section 7.20a."""

from __future__ import annotations

from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import pandas as pd

from data.dataset_metadata import USED_X_COLS
from data.loader import _load_pickle, _normalize_artifact
from experiments.envelopes.feature_wild import WildFeatureDesign, full_design_weights
from experiments.launch import LaunchPlan, run_launch_plan
from experiments.provenance import file_record, file_sha256, save_arrays_atomic, write_json_atomic
from experiments.seeds import derive_seed
from experiments.slurm import GPU_PROFILE
from optimization.solvers import run_first_order_minimize

ROOT = Path(__file__).resolve().parents[1]
CATEGORICAL = ("X_customer_segment", "X_distr_channel", "X_district", "X_fuel_type_vehicle",
               "X_gender", "X_installment", "X_vehicle_power", "X_vehicle_type", "X_vehicle_weight")
NUMERIC = tuple(c for c in USED_X_COLS if c not in CATEGORICAL) + ("U",)
HEADS = ("network", "ols", "wls")


def _read(path):
    return json.loads(Path(path).read_text())


def _checked(record):
    path = Path(record["path"])
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"Artifact changed: {path}")
    return path


def _arrays(path):
    with np.load(path, allow_pickle=False) as state:
        return dict(state)


def _task_name(widths, replicate):
    return "mlp-" + "-".join(map(str, widths)) + f"-seed-{replicate}"


def _tasks(config):
    return [(widths, seed) for widths in config["architectures"] for seed in config["replicates"]]


def fit_preprocessing(frame):
    """Fit raw numeric scaling and categorical dictionaries on neural-fit rows only."""
    numeric = frame[list(NUMERIC)].to_numpy(float)
    mean, scale = numeric.mean(axis=0), numeric.std(axis=0)
    if not np.isfinite(numeric).all():
        raise ValueError("Numeric inputs must be finite.")
    scale[scale == 0] = 1.
    return {"numeric": list(NUMERIC), "categorical": list(CATEGORICAL),
            "mean": mean.tolist(), "scale": scale.tolist(),
            "categories": {name: sorted(frame[name].astype(str).unique()) for name in CATEGORICAL},
            "unknown_category": "dedicated final indicator per field; source whitespace preserved"}


def transform(frame, preprocessing):
    """Transform new contexts/actions without learning from their values or labels."""
    parts = [(frame[preprocessing["numeric"]].to_numpy(float)-preprocessing["mean"])/preprocessing["scale"]]
    for name in preprocessing["categorical"]:
        levels = preprocessing["categories"][name]
        lookup = {value: index for index, value in enumerate(levels)}
        indices = frame[name].astype(str).map(lookup).fillna(len(levels)).to_numpy(int)
        parts.append(np.eye(len(levels)+1)[indices])
    result = np.column_stack(parts)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transformed inputs.")
    return result


def _partition(labels, seed, fraction):
    train, test = (np.flatnonzero(labels == name) for name in ("train", "test"))
    if len(train) + len(test) != len(labels) or not 0 < fraction < 1:
        raise ValueError("Require a complete train/test partition and internal validation fraction.")
    order = np.random.default_rng(seed).permutation(train)
    count = math.ceil(fraction*len(train))
    fit, validation = np.sort(order[count:]), np.sort(order[:count])
    if min(len(fit), len(validation), len(test)) == 0:
        raise ValueError("Every study partition must be nonempty.")
    return {"train": train, "test": test, "fit": fit, "validation": validation}


def _snapshot(output, config_path):
    paths = [*sorted((ROOT/"src").rglob("*.py")), Path(__file__),
             ROOT/"scratch/plot_generali_profit_residuals.py", ROOT/"MATH.md", config_path]
    records = []
    for path in dict.fromkeys(paths):
        destination = output/"sources"/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        records.append({"source": file_record(path), "snapshot": file_record(destination)})
    return records


def prepare(config, config_path, output):
    """Load only previous-year rows; evaluate fixed supplied models at logged actions."""
    if output.exists() and any(p.name != "launch" for p in output.iterdir()):
        raise FileExistsError(output)
    split_path = Path(config["split_manifest"])
    split = _read(split_path)
    source = Path(config["dataset"])
    if file_sha256(source) != split["source"]["sha256"]:
        raise ValueError("Source differs from the frozen previous-year split.")
    # Only the assignments are read. The old manifest's 2023 reference files are
    # not opened, and neither 2023 dataset participates in this study.
    assignments_path = _checked(split["artifacts"]["assignments.csv"])
    assignments = pd.read_csv(assignments_path)
    raw = pd.read_csv(source, sep=";", low_memory=False, float_precision="round_trip")
    raw["Y_G_Loss"] = pd.to_numeric(raw.Y_G_Loss.astype(str).str.replace(",", ".", regex=False), errors="raise")
    np.testing.assert_array_equal(assignments.source_row_index, np.arange(len(raw)))
    np.testing.assert_array_equal(assignments.id, raw.id)
    if raw.id.isna().any() or raw.id.duplicated().any():
        raise ValueError("Previous-year policy IDs must be unique and nonmissing.")
    required = [*USED_X_COLS, "U", "Y_G_Loss", "is_churn"]
    eligible = raw[required].notna().all(axis=1).to_numpy()
    frame = raw.loc[eligible].copy()
    if not np.isin(frame.is_churn, [0, 1]).all():
        raise ValueError("Churn must be binary.")
    labels = assignments.split.to_numpy()[eligible]
    validation_seed = derive_seed(config["seed_root"], "previous-year-mlp:internal-validation")
    partitions = _partition(labels, validation_seed, config["validation_fraction_of_train"])
    preprocessing = fit_preprocessing(frame.iloc[partitions["fit"]])
    X = transform(frame, preprocessing)
    models = {name: _normalize_artifact(_load_pickle(path), probability_target=(
        "acceptance" if name == "acceptance" else "none")) for name, path in config["models"].items()}
    for model in models.values():
        model.model.get_booster().set_param({"nthread": 4})
    probability = models["acceptance"].model.predict_proba(models["acceptance"].model_frame(frame))[:, 1].astype(float)
    predicted_loss = models["loss"].model.predict(models["loss"].model_frame(frame)).astype(float)
    revenue = (1+frame.U.to_numpy(float))*frame.X_policy_premium.to_numpy(float)
    observed = (1-frame.is_churn.to_numpy(float))*(revenue-frame.Y_G_Loss.to_numpy(float))
    predicted = probability*(revenue-predicted_loss)
    target = observed-predicted
    if not np.isfinite(np.column_stack((target, probability, predicted_loss))).all():
        raise ValueError("Nonfinite response or residual target.")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Acceptance must be a probability.")
    output.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output/"preprocessing.json", preprocessing)
    save_arrays_atomic(output/"prepared.npz", X=X, target=target, observed_profit=observed,
        predicted_profit=predicted, actions=frame.U.to_numpy(float), id=frame.id.to_numpy(),
        source_row_index=np.flatnonzero(eligible), is_churn=frame.is_churn.to_numpy(), **partitions)
    assignments.loc[~eligible].to_csv(output/"excluded_incomplete_rows.csv", index=False)
    membership = np.full(len(frame), "test", dtype="<U10")
    membership[partitions["fit"]] = "fit"
    membership[partitions["validation"]] = "validation"
    pd.DataFrame({"source_row_index": np.flatnonzero(eligible), "id": frame.id.to_numpy(),
                  "outer_split": labels, "training_role": membership}).to_csv(output/"rows.csv", index=False)
    contract = {"config": config, "source_revision": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "dataset": file_record(source), "split_manifest": file_record(split_path),
        "assignments": file_record(assignments_path), "models": {k: file_record(v) for k, v in config["models"].items()},
        "prepared": file_record(output/"prepared.npz"), "preprocessing": file_record(output/"preprocessing.json"),
        "rows": file_record(output/"rows.csv"), "excluded": file_record(output/"excluded_incomplete_rows.csv"),
        "counts": {**{k: len(v) for k, v in partitions.items()}, "raw": len(raw), "excluded": int((~eligible).sum())},
        "input_dimensions": X.shape[1], "validation_seed": validation_seed,
        "training_only_target_mean": float(target[partitions["fit"]].mean()),
        "training_only_target_scale": float(target[partitions["fit"]].std()),
        "sources": _snapshot(output, config_path),
        "data_separation": "Only previous-year rows. No 2023 calibration/training CSV read; frozen model artifacts evaluated, never fitted.",
        "interpretation": "Observed-profit residual at logged actions, using user-confirmed observed Y_G_Loss. Predictive comparison only, no bands, policy optimization or counterfactual coverage claim.",
        "test_use": "All settings/checkpoints fixed without test outcomes; architecture ranking on test is descriptive selection, not an untouched assessment of the selected winner."}
    if contract["training_only_target_scale"] <= 0:
        raise ValueError("Need nonconstant training targets.")
    write_json_atomic(output/"resolved_config.json", config)
    write_json_atomic(output/"contract.json", contract)
    print(json.dumps({"prepared": str(output), "counts": contract["counts"], "input_dimensions": X.shape[1]}), flush=True)


def initialize(dimension, widths, seed):
    """Glorot initialization with a dedicated named stream and zero biases."""
    rng = np.random.default_rng(seed)
    parts = []
    for left, right in zip([dimension, *widths], [*widths, 1]):
        radius = np.sqrt(6/(left+right))
        parts.extend((rng.uniform(-radius, radius, left*right), np.zeros(right)))
    return np.concatenate(parts)


def _layers(theta, dimension, widths):
    offset, layers = 0, []
    for left, right in zip([dimension, *widths], [*widths, 1]):
        count = left*right
        layers.append((theta[offset:offset+count].reshape(left, right), theta[offset+count:offset+count+right]))
        offset += count+right
    if offset != len(theta):
        raise ValueError("Network parameter count mismatch.")
    return layers


def frozen_features(theta, X, widths):
    """Exact NumPy tanh replay at arbitrary transformed context/action inputs."""
    layers = _layers(theta, X.shape[1], widths)
    h = X
    for weight, bias in layers[:-1]:
        h = np.tanh(h@weight+bias)
    return np.column_stack((np.ones(len(h)), h))


class GPULoss:
    """Full-batch JAX MSE/weight penalty behind the repository first-order solver."""

    def __init__(self, X, y, widths, weight_decay, *, require_gpu=True):
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)
        if require_gpu and not any(d.platform == "gpu" for d in jax.devices()):
            raise RuntimeError("This study requires a GPU; refuse silent CPU training.")
        self.devices = [str(d) for d in jax.devices()]
        self.X, self.y = jax.device_put(np.asarray(X, dtype=float)), jax.device_put(np.asarray(y, dtype=float))
        self.dimension, self.widths = X.shape[1], list(widths)
        def forward(theta, inputs):
            layers = _layers(theta, self.dimension, self.widths)
            h = inputs
            for weight, bias in layers[:-1]:
                h = jnp.tanh(h@weight+bias)
            return (h@layers[-1][0]+layers[-1][1])[:, 0]
        def loss(theta):
            prediction = forward(theta, self.X)
            penalty = sum(jnp.sum(w*w) for w, _ in _layers(theta, self.dimension, self.widths))
            return .5*jnp.mean((prediction-self.y)**2)+.5*weight_decay*penalty
        self.value_gradient = jax.jit(jax.value_and_grad(loss))
        self.predict = jax.jit(forward)
        self.last_theta, self.cached = None, None

    def _evaluate(self, theta):
        if self.last_theta is None or not np.array_equal(theta, self.last_theta):
            value, gradient = self.value_gradient(theta)
            self.cached = (float(value), np.asarray(gradient, dtype=float))
            if not np.isfinite(self.cached[0]) or not np.isfinite(self.cached[1]).all():
                raise FloatingPointError("Nonfinite GPU loss/gradient.")
            self.last_theta = np.array(theta, copy=True)
        return self.cached

    def value(self, theta, inputs):
        return self._evaluate(theta)[0]

    def grad(self, theta, inputs):
        return self._evaluate(theta)[1]


class _EarlyStop(Exception):
    pass


class _Deadline(Exception):
    pass


class _Checkpoint:
    """Choose accepted repository iterates using internal validation, never test."""

    def __init__(self, objective, X, y, settings, path):
        import jax
        self.objective, self.X, self.y = objective, jax.device_put(X), y
        self.settings, self.path = settings, path
        self.started, self.history = time.monotonic(), []
        self.best_theta, self.best_mse, self.best_step = None, float("inf"), 0
        self.reference_mse, self.stale = float("inf"), 0
        self.last_step = 0

    def log_step(self, method, step, action, value, gradient, **kwargs):
        self.last_step = step
        elapsed = time.monotonic()-self.started
        if step % self.settings["validation_interval"] == 0:
            theta = self.objective.last_theta.copy()
            mse = float(np.mean((np.asarray(self.objective.predict(theta, self.X))-self.y)**2))
            if not np.isfinite(mse):
                raise FloatingPointError("Nonfinite validation MSE.")
            self.history.append([step, value, mse, gradient, elapsed])
            if mse < self.best_mse:
                self.best_theta, self.best_mse, self.best_step = theta, mse, step
            if mse < self.reference_mse-self.settings["minimum_validation_improvement"]:
                self.reference_mse, self.stale = mse, 0
            else:
                self.stale += 1
            save_arrays_atomic(self.path, theta=self.best_theta, best_step=np.array(self.best_step),
                               history=np.array(self.history))
            print(f"step={step} objective={value:.6g} validation_mse={mse:.6g} elapsed={elapsed:.1f}s", flush=True)
            if self.stale >= self.settings["patience_checks"]:
                raise _EarlyStop("Internal-validation patience reached at an accepted repository iterate.")
        if elapsed >= self.settings["wall_seconds"]:
            raise _Deadline("Wall budget reached; checkpoint retained, task unfinished.")


def metrics(y, prediction):
    error = np.asarray(prediction)-np.asarray(y)
    variance = float(np.mean((y-np.mean(y))**2))
    return {"n": len(y), "mse": float(np.mean(error**2)), "rmse": float(np.sqrt(np.mean(error**2))),
            "mae": float(np.mean(abs(error))), "bias": float(error.mean()),
            "r2": float(1-np.mean(error**2)/variance) if variance > 0 else None}


def fit_heads(features, target, train, kappa):
    """Matched training-only OLS/full-design WLS readouts; no bootstrap or bands."""
    P = features[train]
    mean, scale = P.mean(axis=0), P.std(axis=0)
    mean[0], scale[0] = 0., 1.
    if np.any(scale <= 0):
        raise ValueError("Dead feature in frozen representation; no silent column deletion.")
    normalized = (features-mean)/scale
    P = normalized[train]
    weights, weighting = full_design_weights(P, kappa)
    heads, diagnostics = {}, {}
    for method, w in (("ols", np.ones(len(P))), ("wls", weights)):
        design = WildFeatureDesign(P, weights=w)
        heads[method] = design.fit(target[train])
        diagnostics[method] = {"condition_number": design.condition_number,
            "max_leverage": float(design.leverage.max()), "coefficients": P.shape[1], "head_fit_rows": len(P)}
        if method == "wls":
            diagnostics[method].update(weighting)
            if design.leverage.max() > weighting["weighted_leverage_bound"]+1e-10:
                raise AssertionError("Full-design leverage bound failed.")
    return normalized, heads, diagnostics, mean, scale


def _load(output, *, check_sources=True):
    contract = _read(output/"contract.json")
    if check_sources:
        for item in contract["sources"]:
            _checked(item["source"])
            _checked(item["snapshot"])
    return contract, _arrays(_checked(contract["prepared"]))


def train(output, widths, replicate, *, pilot=False, require_gpu=True):
    contract, data = _load(output)
    config, settings = contract["config"], dict(contract["config"]["training"])
    task = _task_name(widths, replicate)
    folder = output/("pilot" if pilot else "tasks")/task
    if (folder/"summary.json").exists():
        raise FileExistsError(f"Completed task is immutable: {folder}")
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Archive interrupted task before explicit restart: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    if pilot:
        settings.update(max_steps=config["pilot_steps"], validation_interval=5, patience_checks=100)
    seed = derive_seed(config["seed_root"], f"previous-year-mlp:initialization:{'-'.join(map(str,widths))}:{replicate}")
    mean, scale = contract["training_only_target_mean"], contract["training_only_target_scale"]
    fit, validation = data["fit"], data["validation"]
    objective = GPULoss(data["X"][fit], (data["target"][fit]-mean)/scale,
                        widths, settings["weight_decay"], require_gpu=require_gpu)
    theta0 = initialize(data["X"].shape[1], widths, seed)
    checkpoint = _Checkpoint(objective, data["X"][validation], (data["target"][validation]-mean)/scale,
                             settings, folder/"checkpoint.npz")
    started = time.monotonic()
    solver = {"success": False, "status": "unavailable"}
    try:
        last_theta, trace = run_first_order_minimize(theta0, data["X"][fit], objective,
            t_steps=settings["max_steps"], n_grad_samples=1, sigma=0., algorithm=settings["algorithm"],
            grad_norm_tol=settings["grad_norm_tol"], ftol=settings["ftol"], step_reporter=checkpoint)
        solver = {"success": bool(trace.optimizer_success), "status": int(trace.optimizer_status),
                  "message": str(trace.optimizer_message), "steps": int(trace.steps[-1])}
        # Assess a terminal accepted iterate even when it is between check intervals.
        objective.grad(last_theta, None)
        final_step = int(trace.steps[-1])
        if final_step % settings["validation_interval"]:
            checkpoint.settings = {**settings, "validation_interval": 1, "patience_checks": 10**9}
            checkpoint.log_step("first_order", final_step, None, objective.value(last_theta, None),
                                float(np.linalg.norm(objective.grad(last_theta, None))))
        del trace
    except _EarlyStop as exc:
        solver = {"success": False, "status": "validation_early_stop", "message": str(exc), "steps": checkpoint.last_step}
    except _Deadline as exc:
        write_json_atomic(folder/"interrupted.json", {"message": str(exc), "steps": checkpoint.last_step})
        raise
    theta = checkpoint.best_theta
    solver.update(entry_point="optimization.solvers.run_first_order_minimize", algorithm=settings["algorithm"],
                  selected_step=checkpoint.best_step, selected_validation_mse=checkpoint.best_mse*scale**2,
                  selected_training_gradient_norm=float(np.linalg.norm(objective.grad(theta, None))),
                  elapsed_seconds=time.monotonic()-started, devices=objective.devices)
    history = np.array(checkpoint.history)
    pd.DataFrame(history, columns=["step", "penalized_training_loss", "validation_mse_scaled", "training_gradient_norm", "seconds"]).to_csv(folder/"training_history.csv", index=False)
    if pilot:
        write_json_atomic(folder/"summary.json", {"task": task, "solver": solver, "parameters": len(theta0),
            "purpose": "GPU timing/finite-gradient check only; test labels never scored."})
        return {"task": task, "solver": solver}
    features = np.concatenate([frozen_features(theta, data["X"][i:i+8192], widths)
                               for i in range(0, len(data["X"]), 8192)])
    normalized, heads, geometry, feature_mean, feature_scale = fit_heads(features, data["target"], data["train"], config["kappa"])
    final_weight, final_bias = _layers(theta, data["X"].shape[1], widths)[-1]
    network_beta = np.r_[mean+scale*final_bias[0], scale*final_weight[:, 0]]
    predictions = {"network": features@network_beta,
                   **{name: normalized@beta for name, beta in heads.items()}}
    results = []
    for split in ("train", "test"):
        index = data[split]
        for head, prediction in predictions.items():
            results.append({"task": task, "architecture": "-".join(map(str, widths)), "replicate": replicate,
                            "head": head, "split": split, **metrics(data["target"][index], prediction[index])})
    pd.DataFrame(results).to_csv(folder/"metrics.csv", index=False)
    save_arrays_atomic(folder/"representation.npz", theta=theta, widths=np.array(widths),
        input_dimension=np.array(data["X"].shape[1]), feature_mean=feature_mean, feature_scale=feature_scale,
        beta_ols=heads["ols"], beta_wls=heads["wls"], beta_network=network_beta)
    test = data["test"]
    save_arrays_atomic(folder/"test_predictions.npz", source_row_index=data["source_row_index"][test],
                       **{head: value[test] for head, value in predictions.items()})
    # JAX training and NumPy deployment must describe exactly the same network.
    direct = mean+scale*np.asarray(objective.predict(theta, data["X"][test[:128]]))
    np.testing.assert_allclose(direct, predictions["network"][test[:128]], rtol=1e-10, atol=1e-8)
    summary = {"task": task, "architecture": widths, "replicate": replicate, "initialization_seed": seed,
        "parameters": len(theta), "solver": solver, "geometry": geometry,
        "contract": file_record(output/"contract.json"), "preprocessing": contract["preprocessing"],
        "artifacts": {name: file_record(folder/name) for name in
                      ("representation.npz", "test_predictions.npz", "metrics.csv", "training_history.csv", "checkpoint.npz")},
        "head_fitting": "OLS/WLS fit only on the previous-year outer training partition. These are predictive readouts, not independent inference/calibration bands.",
        "jax_numpy_replay_verified": True}
    write_json_atomic(folder/"summary.json", summary)
    print(json.dumps({"task": task, "test": [r for r in results if r["split"] == "test"], "solver": solver}), flush=True)
    return {"task": task, "summary": file_record(folder/"summary.json")}


def report(output):
    """Replay saved predictions into paired error comparisons; no model fitting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    contract, data = _load(output, check_sources=False)
    config = contract["config"]
    destination = output/"report"
    if destination.exists():
        raise FileExistsError(destination)
    tables, summaries, predictions = [], [], {}
    for widths, replicate in _tasks(config):
        name = _task_name(widths, replicate)
        summary = _read(output/"tasks"/name/"summary.json")
        if summary["contract"]["sha256"] != file_sha256(output/"contract.json"):
            raise ValueError("Mismatched prepared contract.")
        for record in summary["artifacts"].values():
            _checked(record)
        predictions[name] = _arrays(_checked(summary["artifacts"]["test_predictions.npz"]))
        np.testing.assert_array_equal(predictions[name]["source_row_index"], data["source_row_index"][data["test"]])
        tables.append(pd.read_csv(_checked(summary["artifacts"]["metrics.csv"])))
        summaries.append(summary)
    table = pd.concat(tables, ignore_index=True)
    # Audit metrics from saved test predictions independently of each task's CSV.
    y = data["target"][data["test"]]
    for row in table.loc[table.split.eq("test")].to_dict("records"):
        for key, value in metrics(y, predictions[row["task"]][row["head"]]).items():
            np.testing.assert_allclose(row[key], value, rtol=1e-11, atol=1e-9)
    aggregate = table.groupby(["architecture", "head", "split"], sort=False).agg(
        rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"), mae_mean=("mae", "mean"),
        bias_mean=("bias", "mean"), r2_mean=("r2", "mean"), runs=("replicate", "count")).reset_index()
    ranking = aggregate.loc[aggregate.split.eq("test") & aggregate["head"].eq("ols")].sort_values("rmse_mean")
    winner = ranking.iloc[0].architecture
    baseline = {"zero_correction": metrics(y, np.zeros_like(y)),
                "training_mean": metrics(y, np.full_like(y, data["target"][data["train"]].mean()))}
    paired = []
    baseline_architecture = "-".join(map(str, config["architectures"][0]))
    for architecture in ranking.architecture:
        mse_difference = []
        for replicate in config["replicates"]:
            current = predictions[f"mlp-{architecture}-seed-{replicate}"]["ols"]
            reference = predictions[f"mlp-{baseline_architecture}-seed-{replicate}"]["ols"]
            mse_difference.append((current-y)**2-(reference-y)**2)
        delta = np.mean(mse_difference, axis=0)
        paired.append({"architecture": architecture, "reference": baseline_architecture,
                       "mean_test_mse_difference": float(delta.mean()),
                       "descriptive_row_standard_error": float(delta.std(ddof=1)/np.sqrt(len(delta)))})
    destination.mkdir()
    table.to_csv(destination/"metrics_per_seed.csv", index=False)
    aggregate.to_csv(destination/"metrics_by_architecture.csv", index=False)
    pd.DataFrame(paired).to_csv(destination/"paired_test_mse_differences.csv", index=False)
    pd.DataFrame([{"baseline": k, **v} for k,v in baseline.items()]).to_csv(destination/"baseline_metrics.csv", index=False)
    settings = {"font.size": 10, "axes.titlesize": 14, "axes.labelsize": 12,
                "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                "figure.titlesize": 16, "font.weight": "normal", "axes.titleweight": "normal"}
    order = ["-".join(map(str, widths)) for widths in config["architectures"]]
    with plt.rc_context(settings):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for head in HEADS:
            group = aggregate.loc[aggregate.split.eq("test") & aggregate["head"].eq(head)].set_index("architecture").loc[order]
            axes[0].errorbar(order, group.rmse_mean, yerr=group.rmse_sd.fillna(0), marker="o", capsize=3, label=head.upper())
            axes[1].plot(order, group.mae_mean, marker="o", label=head.upper())
        axes[0].axhline(baseline["training_mean"]["rmse"], linestyle="--", color="0.5", label="Training mean")
        for axis, metric in zip(axes, ("RMSE", "MAE")):
            axis.set(xlabel="Hidden-layer widths", ylabel=f"Test residual {metric} (profit units)")
            axis.legend()
        fig.savefig(destination/"test_residual_errors_by_architecture.pdf", format="pdf")
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for axis, architecture in zip(axes.flat, order):
            for replicate in config["replicates"]:
                history = pd.read_csv(output/"tasks"/f"mlp-{architecture}-seed-{replicate}"/"training_history.csv")
                axis.plot(history.step, np.sqrt(history.validation_mse_scaled)*contract["training_only_target_scale"], label=f"Seed {replicate}")
            axis.set(title=architecture, xlabel="Repository optimizer iteration", ylabel="Validation residual RMSE")
            axis.legend()
        fig.savefig(destination/"internal_validation_learning_curves.pdf", format="pdf")
        plt.close(fig)
    outcome = {"best_mean_test_ols_rmse_architecture": winner, "ranking": ranking.to_dict("records"),
        "baselines": baseline, "counts": contract["counts"], "loss_provenance": config["loss_provenance"],
        "scope": contract["data_separation"], "test_selection_limit": contract["test_use"],
        "solver": [{"task": s["task"], **s["solver"]} for s in summaries],
        "comparisons": paired, "contract": file_record(output/"contract.json"),
        "artifacts": [file_record(p) for p in sorted(destination.iterdir())]}
    write_json_atomic(destination/"summary.json", outcome)
    lines = ["Previous-year MLP representation comparison", "", f"Best mean test OLS RMSE: {winner}",
             "", "Architecture | test RMSE mean | seed SD | MAE | R2"]
    lines += [f"{r.architecture} | {r.rmse_mean:.6f} | {r.rmse_sd:.6f} | {r.mae_mean:.6f} | {r.r2_mean:.6f}" for r in ranking.itertuples()]
    lines += ["", "All data: previous-year dataset only. No current calibration data, bands or policy optimization.",
              "OLS/WLS are training-only prediction heads. Error bars show initialization SD, not confidence intervals.",
              "The winner is selected on test performance; its reported error is not a fresh post-selection evaluation.",
              "Downstream optimization performance and transfer to the 2023 calibration population remain untested."]
    (destination/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps({"report": str(destination), "best_mean_test_ols_rmse_architecture": winner}), flush=True)


def run_previous_year_mlp(args, argv):
    """Extend the existing residual family with explicit previous-year-only stages."""
    config_path, output = args.previous_year_mlp.resolve(), args.output_dir.resolve()
    config, stage = _read(config_path), args.previous_year_mlp_stage
    if config["family"] != "glm-spline-profit-dispersion" or any(w[-1] != 16 for w in config["architectures"]):
        raise ValueError("Use the agreed family and sixteen-feature architecture comparison.")
    if stage == "report":
        report(output)
        return
    if stage != "prepare" and _read(output/"resolved_config.json") != config:
        raise ValueError("Configuration differs from the prepared contract.")
    resources = config["slurm"]
    profile = replace(GPU_PROFILE, partition=resources["partition"], gres=resources["gres"],
        cpus_per_task=resources["cpus_per_task"], memory=resources["mem"], time=resources["time_limit"],
        job_name="previous-year-mlp-"+stage)
    tasks = _tasks(config) if stage == "train" else [(config["architectures"][-1], config["replicates"][0])]
    def run_task(index, context):
        if stage == "prepare":
            prepare(config, config_path, output)
            return {"contract": file_record(output/"contract.json")}
        return train(output, *tasks[index], pilot=(stage == "pilot"))
    plan = LaunchPlan(name="previous-year-mlp-"+stage, task_count=len(tasks), requires_jax=True,
        run_task=run_task, collect=(lambda context: report(output)) if stage == "train" else None,
        runs_root=str(output/"launch"), default_launch="slurm", default_array=(stage == "train"), slurm_profile=profile)
    run_launch_plan(plan, args=args, argv=[str(ROOT/"scratch/plot_generali_profit_residuals.py"), *argv], cwd=ROOT)
