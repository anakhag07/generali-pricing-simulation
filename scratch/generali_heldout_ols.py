"""Supplied held-out revision of the Generali residual workflow (MATH §7.9a)."""

from __future__ import annotations

from dataclasses import replace
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.dataset_metadata import REQUIRED_DATASET_COLUMNS
from data.loader import _load_pickle, _normalize_artifact
from experiments.envelopes.plotting import _STYLE
from experiments.envelopes.wild import WildLinearDesign
from experiments.launch import LaunchPlan, run_launch_plan
from experiments.policy_utils import constant_softmax_theta, optimization_trace_summary
from experiments.provenance import (file_record, file_sha256, jsonable,
    save_arrays_atomic, write_json_atomic)
from experiments.seeds import derive_seed
from experiments.slurm import CPU_PROFILE
from objective.policy import SoftmaxPolicy
from objective.policy_preprocessing import PolicyFeaturePreprocessor
from optimization import Optimization, SteinDifferenceGradient
from scratch.generali_wild_policy import _FrozenFibers

ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return json.loads(Path(path).read_text())


def _checked(record):
    path = Path(record["path"])
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return path


def _seeds(config):
    return {name: derive_seed(config["seed_root"], f"heldout-ols:{name}")
            for name in ("bootstrap", "objective_gradient", "constraint_gradient")}


def _load_config(path):
    config = _read(path)
    if config["weighting"] != "none" or "tau" in config:
        raise ValueError("This revision implements ordinary OLS only, without tau.")
    if config["policy"] != {"kind": "softmax", "feature_order": "linear", "preprocessing": "no_pca"}:
        raise ValueError("Require the shared softmax-linear/no-PCA parameterization.")
    opt = config["optimizer"]
    if (opt["algorithm"], opt["estimator"], opt["perturbation_space"]) != (
            "trust-constr", "stein_difference", "theta"):
        raise ValueError("Require repository parameter-space Stein with trust-constr.")
    if not config["objectives"] or any(x not in ("nominal", "asymmetric_lower") for x in config["objectives"]):
        raise ValueError("Unknown objective selection.")
    boot = config["bootstrap"]
    if boot["order_statistic"] != int(np.ceil(boot["draws"]*(1-boot["delta"]))):
        raise ValueError("Bootstrap quantile rank disagrees with B and delta.")
    return config


def _select_rows(frame, expected_rows):
    if frame.duplicated(["id", "start_date"]).any():
        raise ValueError("Policy/start-date keys must be unique.")
    train_ids = frame.loc[frame.split.eq("train"), "id"]
    held = frame.split.eq("held_out")
    overlap = held & frame.id.isin(train_ids)
    eligible = held & ~overlap & frame[list(REQUIRED_DATASET_COLUMNS)].notna().all(axis=1)
    selected = frame.loc[eligible].copy()
    if len(selected) != expected_rows or overlap.sum() != 1:
        raise ValueError("Held-out row count or train-ID exclusion differs from approved cohort.")
    if not np.isin(selected.is_churn, [0, 1]).all():
        raise ValueError("Observed churn must be binary.")
    return selected, frame.loc[overlap, ["id", "start_date"]].copy()


class _PreparedResponses:
    """Cache supplied XGB model inputs and loss; evaluate exact trees at every query."""

    def __init__(self, acceptance, model_frame, premium, loss):
        self.artifact = acceptance
        self.matrix = np.array(model_frame, dtype=np.float32, order="C")
        self.columns = list(model_frame.columns)
        self.action_column = self.columns.index("U")
        self.premium, self.loss = np.asarray(premium), np.asarray(loss)
        self.calls = 0

    def evaluate(self, actions):
        a = np.broadcast_to(np.asarray(actions, dtype=float), self.premium.shape)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite action query.")
        self.matrix[:, self.action_column] = a
        p = np.asarray(self.artifact.model.predict_proba(self.matrix, validate_features=False)[:, 1], dtype=float)
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid supplied-model acceptance.")
        self.calls += 1
        return {"acceptance": p, "nominal": p*((1+a)*self.premium-self.loss)}


class _PolicyObjective:
    """Negative mean endpoint with an independently seeded repository Stein constraint."""

    def __init__(self, response, fibers, X, config, endpoint, constraint_rng):
        self.response, self.fibers, self.X = response, fibers, X
        self.endpoint = endpoint
        self.bounds = config["action_bounds"]
        self.policy = SoftmaxPolicy(action_low=self.bounds[0], action_high=self.bounds[1])
        self.acceptance_floor = config["acceptance_floor"]
        self._last_theta, self._last_parts = None, None
        opt = config["optimizer"]
        acceptance = SimpleNamespace(value=self.mean_acceptance)
        self.constraint_estimator = Optimization(acceptance, X, SteinDifferenceGradient(),
            t_steps=1, n_grad_samples=opt["n_grad_samples"], sigma=opt["sigma"],
            perturbation_space="theta", gradient_rng=constraint_rng)

    def parts(self, theta, X):
        if X is not self.X and not np.array_equal(X, self.X):
            raise ValueError("Require the unchanged full ordered held-out cohort.")
        if self._last_theta is None or not np.array_equal(theta, self._last_theta):
            actions = self.policy.value(theta, X)
            if np.any((actions < self.bounds[0]-1e-15) | (actions > self.bounds[1]+1e-15)):
                raise ValueError("Policy queries escaped the action bounds.")
            # Remove only a possible endpoint rounding ulp, never a perturbation.
            actions = np.clip(actions, *self.bounds)
            parts = self.response.evaluate(actions)
            band = self.fibers.evaluate(slice(None), actions)
            self._last_parts = {**parts, **band, "actions": actions,
                "asymmetric_lower": parts["nominal"]-band["radius_lower"],
                "upper": parts["nominal"]+band["radius_upper"]}
            self._last_theta = np.array(theta, copy=True)
        return self._last_parts

    def value(self, theta, X):
        return -float(np.mean(self.parts(theta, X)[self.endpoint]))

    def mean_acceptance(self, theta, X):
        return float(np.mean(self.parts(theta, X)["acceptance"]))

    def mean_acceptance_grad(self, theta, X):
        if X is not self.X and not np.array_equal(X, self.X):
            raise ValueError("Constraint requires the full ordered cohort.")
        estimator = self.constraint_estimator
        return estimator.gradient.theta_grad(estimator, np.asarray(theta), estimator._full_indices)

    def _step_metrics(self, theta, X):
        self.record_theta = np.array(theta, copy=True)
        return {"mean_acceptance": self.mean_acceptance(theta, X)}


def _models(config, records=None):
    paths = ({name: _checked(record) for name, record in records.items()} if records else
             {name: (ROOT / path).resolve() for name, path in config["models"].items()})
    bundles = {name: _normalize_artifact(_load_pickle(path)) for name, path in paths.items()}
    for bundle in bundles.values():
        bundle.model.n_jobs = 1
    if bundles["acceptance"].u_cols != ("U",) or bundles["loss"].u_cols:
        raise ValueError("Require action-dependent acceptance and action-independent loss.")
    return bundles, paths


def _snapshot(output):
    paths = [*sorted((ROOT / "src").rglob("*.py")), Path(__file__),
             ROOT / "scratch/generali_wild_policy.py", ROOT / "scratch/plot_generali_profit_residuals.py",
             ROOT / "MATH.md"]
    records = []
    for path in paths:
        relative = path.relative_to(ROOT)
        target = output / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        records.append({"source": file_record(path), "snapshot": file_record(target)})
    return records


def _prepare(config, config_path, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refuse to replace existing analysis: {output}")
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    dataset = (ROOT / config["dataset"]).resolve()
    raw = pd.read_csv(dataset, sep=";", low_memory=False, float_precision="round_trip")
    frame, excluded = _select_rows(raw, config["expected_rows"])
    row_indices = frame.index.to_numpy()
    frame.to_csv(output / "heldout_rows.csv", index_label="candidate_csv_row_index")
    excluded.to_csv(output / "excluded_train_overlap.csv", index_label="candidate_csv_row_index")
    del raw
    models, paths = _models(config)
    acceptance, loss_model = models["acceptance"], models["loss"]
    model_frame = acceptance.model_frame(frame)
    loss = np.asarray(loss_model.model.predict(loss_model.model_frame(frame)), dtype=float)
    premium, actions = frame.X_policy_premium.to_numpy(float), frame.U.to_numpy(float)
    response = _PreparedResponses(acceptance, model_frame, premium, loss)
    logged = response.evaluate(actions)
    direct = np.asarray(acceptance.model.predict_proba(model_frame)[:, 1], dtype=float)
    np.testing.assert_array_equal(logged["acceptance"], direct)
    floor = float(np.mean(direct))
    initial = response.evaluate(config["initial_action"])
    initial_acceptance = float(np.mean(initial["acceptance"]))
    np.testing.assert_allclose(floor, config["acceptance_floor"], rtol=0, atol=1e-14)
    np.testing.assert_allclose(initial_acceptance, config["expected_initial_acceptance"], rtol=0, atol=1e-14)
    outside = int(np.sum((actions < config["action_bounds"][0]) | (actions > config["action_bounds"][1])))
    if outside != config["expected_outside_logged_actions"]:
        raise ValueError("Logged-action outside count differs from approved cohort.")
    observed = (1-frame.is_churn.to_numpy(float))*((1+actions)*premium-frame.Y_G_Loss.to_numpy(float))
    residual = observed-logged["nominal"]
    numeric_names = list(acceptance.preprocessor.numeric_feature_names_)
    if len(numeric_names) != 10:
        raise ValueError("Require the supplied preprocessor's ten numerical context features.")
    z = model_frame[numeric_names].to_numpy(float)
    artifact_features = acceptance.preprocessor.transform(frame[list(acceptance.x_feature_cols)]).to_numpy(float)
    processor = PolicyFeaturePreprocessor(standardize=True, sphere=True, pca_dim=None)
    X = processor.fit_transform(artifact_features)
    design = WildLinearDesign(z, actions)
    rng = np.random.default_rng(_seeds(config)["bootstrap"])
    rng_before = rng.bit_generator.state
    signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(config["bootstrap"]["draws"], len(frame)))
    beta, errors = design.bootstrap_errors(residual, signs)
    statistics = design.statistics(errors, action_bounds=config["action_bounds"])
    rank = config["bootstrap"]["order_statistic"]
    critical = float(np.partition(statistics, rank-1)[rank-1])
    fitted_errors = residual-design.design@beta
    refit_errors = []
    for j in (0, len(signs)//2, len(signs)-1):
        refit = np.linalg.lstsq(design.design, design.design@beta+fitted_errors*signs[j], rcond=None)[0]
        refit_errors.append(float(np.max(np.abs(refit-beta-errors[j]))))
        np.testing.assert_allclose(refit-beta, errors[j], rtol=1e-10, atol=1e-10)
    fibers = _FrozenFibers(z, design._triangular, beta, critical)
    curves = []
    for action in np.linspace(*config["action_bounds"], config["action_grid_count"]):
        prediction, band = response.evaluate(action), fibers.evaluate(slice(None), action)
        curves.append([action, np.mean(prediction["nominal"]),
            np.mean(prediction["nominal"]-band["radius_lower"]),
            np.mean(prediction["nominal"]+band["radius_upper"]),
            np.mean(prediction["acceptance"]), np.mean(band["residual_fit"]), np.mean(band["width"])])
    state = processor.to_state()
    save_arrays_atomic(output / "calibration.npz", row_indices=row_indices, z=z, X=X,
        logged_actions=actions, premium=premium, loss=loss, observed=observed,
        logged_acceptance=direct, logged_nominal=logged["nominal"], residual=residual,
        beta=beta, fitted_errors=fitted_errors, orthogonal=design._orthogonal,
        triangular=design._triangular, covariance=design.covariance, leverage=design.leverage,
        multipliers=signs, bootstrap_errors=errors, bootstrap_statistics=statistics,
        critical=critical, model_inputs=model_frame.to_numpy(float), curves=np.asarray(curves),
        **{f"policy_{key}": value for key, value in state["arrays"].items()})
    write_json_atomic(output / "resolved_config.json", config)
    provenance = {"status": "prepared", "config": config, "config_input": file_record(config_path),
        "dataset": file_record(dataset), "models": {k: file_record(p) for k, p in paths.items()},
        "row_keys": ["id", "start_date"], "rows": file_record(output / "heldout_rows.csv"),
        "exclusion": file_record(output / "excluded_train_overlap.csv"),
        "calibration": file_record(output / "calibration.npz"),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)),
        "sources": _snapshot(output), "source_root": str(ROOT),
        "environment": {"python": platform.python_version(), **{p: importlib.metadata.version(p)
            for p in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost", "matplotlib")}},
        "seeds": _seeds(config), "bootstrap_rng_before": rng_before, "bootstrap_rng_after": rng.bit_generator.state,
        "residual_features": ["intercept", *numeric_names, "U"], "model_columns": list(model_frame.columns),
        "policy_preprocessor": state["metadata"], "policy_feature_columns": list(acceptance.preprocessor.output_feature_names_),
        "acceptance_floor": floor, "acceptance_floor_calculation": "float64 mean of supplied model at retained logged actions",
        "initial_acceptance": initial_acceptance, "initial_violation": max(0., floor-initial_acceptance),
        "logged_actions_outside_target": outside, "quantile_rank_one_based": rank, "critical": critical,
        "maximum_leverage": float(design.leverage.max()), "leverage_sum": float(design.leverage.sum()),
        "condition_number": float(np.linalg.cond(design._triangular)), "independent_refit_max_errors": refit_errors,
        "prepare_seconds": time.perf_counter()-start, "weighting": "none", "observed_design_trimmed_to_bounds": False,
        "interpretation": "Conditional on supplied frozen models; unresolved OOF discrepancy. No fresh validation cohort, counterfactual truth, empirical coverage, or global certificate."}
    write_json_atomic(output / "contract.json", provenance)
    shutil.copy2(ROOT / "docs/generali_heldout_ols.md", output / "EXPERIMENT.md")
    print(f"Prepared {len(frame)} rows, q={critical:.8g}, initial violation={floor-initial_acceptance:.8g}", flush=True)


def _load_state(output, config, *, numerical=False):
    contract = _read(output / "contract.json")
    if config != contract["config"]:
        raise ValueError("Configuration changed since calibration; preserve the original contract.")
    if numerical:
        for record in contract["sources"]:
            _checked(record["source"])
    for record in contract["sources"]:
        _checked(record["snapshot"])
    with np.load(_checked(contract["calibration"]), allow_pickle=False) as data:
        arrays = dict(data)
    _checked(contract["rows"])
    return contract, arrays


class _TraceWriter:
    def __init__(self, path, objective, objective_rng, constraint_rng):
        self.path, self.objective = path, objective
        self.objective_rng, self.constraint_rng = objective_rng, constraint_rng
        self.start = time.perf_counter()

    def log_step(self, method, step, mean_u, value, gradient_norm, **metrics):
        entry = {"step": step, "theta": self.objective.record_theta, "objective": value,
            "mean_action": mean_u, "gradient_norm": gradient_norm, **metrics,
            "constraint_violation": max(0., self.objective.acceptance_floor-metrics["mean_acceptance"]),
            "elapsed_seconds": time.perf_counter()-self.start,
            "objective_rng": self.objective_rng.bit_generator.state,
            "constraint_rng": self.constraint_rng.bit_generator.state}
        with self.path.open("a") as stream:
            stream.write(json.dumps(jsonable(entry), allow_nan=False)+"\n")
            stream.flush()
        if step % 10 == 0 or step <= 5:
            print(f"{method}: step={step}, profit={-value:.6f}, acceptance={metrics['mean_acceptance']:.9f}", flush=True)


def _optimize(config, output, endpoint, pilot):
    contract, state = _load_state(output, config, numerical=True)
    destination = output / ("pilot" if pilot else "policies") / endpoint
    summary_path = destination / "summary.json"
    if summary_path.exists():
        result = _read(summary_path)
        if result["status"] == "complete":
            _checked(result["artifact"])
            return result
        raise RuntimeError(f"Interrupted or live run at {destination}; archive explicitly before a solver restart.")
    destination.mkdir(parents=True, exist_ok=False)
    models, _ = _models(config, contract["models"])
    response = _PreparedResponses(models["acceptance"],
        pd.DataFrame(state["model_inputs"], columns=contract["model_columns"]), state["premium"], state["loss"])
    fibers = _FrozenFibers(state["z"], state["triangular"], state["beta"], state["critical"])
    objective_rng = np.random.default_rng(contract["seeds"]["objective_gradient"])
    constraint_rng = np.random.default_rng(contract["seeds"]["constraint_gradient"])
    rng_before = {"objective": objective_rng.bit_generator.state, "constraint": constraint_rng.bit_generator.state}
    objective = _PolicyObjective(response, fibers, state["X"], config, endpoint, constraint_rng)
    theta0 = constant_softmax_theta(objective.policy, state["X"].shape[1], config["initial_action"])
    opt = config["optimizer"]
    steps = config["pilot_steps"] if pilot else opt["max_steps"]
    progress = _TraceWriter(destination / "trace.jsonl", objective, objective_rng, constraint_rng)
    optimizer = Optimization(objective, state["X"], SteinDifferenceGradient(), algorithm=opt["algorithm"],
        t_steps=steps, n_grad_samples=opt["n_grad_samples"], sigma=opt["sigma"], perturbation_space="theta",
        grad_norm_tol=opt["grad_norm_tol"], initial_constr_penalty=opt["initial_constr_penalty"],
        gradient_rng=objective_rng, step_reporter=progress, method_label=endpoint)
    started = time.perf_counter()
    base = {"status": "running", "endpoint": endpoint, "pilot": pilot, "budget": steps,
        "pid": os.getpid(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "restarts": [],
        "contract": file_record(output / "contract.json"), "rng_before": rng_before,
        "optimizer_entry": "optimization.Optimization.solve / SteinDifferenceGradient / trust-constr"}
    write_json_atomic(summary_path, base)
    try:
        theta, trace = optimizer.solve(theta0)
        parts = objective.parts(theta, state["X"])
        # Independent uncached inference using saved preprocessing and raw rows.
        raw = pd.read_csv(_checked(contract["rows"]), float_precision="round_trip")
        raw["U"] = parts["actions"]
        independent = np.asarray(models["acceptance"].model.predict_proba(
            models["acceptance"].model_frame(raw))[:, 1], dtype=float)
        np.testing.assert_array_equal(parts["acceptance"], independent)
        acceptance = float(np.mean(independent))
        metrics = {"policy": endpoint, "mean_action": float(np.mean(parts["actions"])),
            "action_std": float(np.std(parts["actions"])), "mean_nominal": float(np.mean(parts["nominal"])),
            "mean_lower": float(np.mean(parts["asymmetric_lower"])), "mean_upper": float(np.mean(parts["upper"])),
            "mean_acceptance": acceptance, "constraint_violation": max(0., config["acceptance_floor"]-acceptance),
            "feasible": acceptance >= config["acceptance_floor"]}
        save_arrays_atomic(destination / "policy.npz", theta=theta, theta0=theta0,
            actions=parts["actions"], acceptance=independent, nominal=parts["nominal"],
            lower=parts["asymmetric_lower"], upper=parts["upper"], row_indices=state["row_indices"],
            theta_trace=np.asarray(trace.theta_values), objective_trace=trace.objective_values,
            gradient_norm_trace=trace.theta_grad_norms, acceptance_trace=trace.mean_acceptance_values)
        result = {**base, "status": "complete", "solver": optimization_trace_summary(trace), "metrics": metrics,
            "artifact": file_record(destination / "policy.npz"), "trace": file_record(destination / "trace.jsonl"),
            "runtime_seconds": time.perf_counter()-started, "max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "model_query_calls": response.calls, "rng_after": {"objective": objective_rng.bit_generator.state,
                "constraint": constraint_rng.bit_generator.state}}
        write_json_atomic(summary_path, result)
        print(f"{endpoint}: {result['solver']}; independently feasible={metrics['feasible']}", flush=True)
        return result
    except BaseException as error:
        write_json_atomic(summary_path, {**base, "status": "interrupted", "exception": repr(error),
            "runtime_seconds": time.perf_counter()-started, "trace": file_record(destination / "trace.jsonl")
            if (destination / "trace.jsonl").exists() else None})
        raise


def _report(config, output):
    contract, state = _load_state(output, config)
    policies, summaries = {}, []
    for endpoint in config["objectives"]:
        summary = _read(output / "policies" / endpoint / "summary.json")
        if summary["status"] != "complete":
            raise ValueError("Reporting requires completed solver outcomes, including failures/iteration limits.")
        _checked(summary["contract"])
        _checked(summary["trace"])
        with np.load(_checked(summary["artifact"]), allow_pickle=False) as data:
            policies[endpoint] = dict(data)
        np.testing.assert_array_equal(policies[endpoint]["row_indices"], state["row_indices"])
        summaries.append(summary)
    curves = pd.DataFrame(state["curves"], columns=["action", "nominal", "lower", "upper",
        "mean_acceptance", "mean_residual_fit", "mean_half_width"])
    curves.to_csv(output / "context_averaged_envelopes.csv", index=False)
    metrics = pd.DataFrame([s["metrics"] | {"solver_success": s["solver"]["success"],
        "solver_message": s["solver"]["message"], "steps": s["solver"]["steps"]} for s in summaries])
    metrics.to_csv(output / "paired_policy_metrics.csv", index=False)
    action_frame = pd.DataFrame({"candidate_csv_row_index": state["row_indices"],
        "logged_action": state["logged_actions"], **{k: p["actions"] for k, p in policies.items()}})
    action_frame.to_csv(output / "policy_actions.csv", index=False)
    labels = {"nominal": "Nominal policy", "asymmetric_lower": "Asymmetric lower policy"}
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(constrained_layout=True)
        for key, label in (("nominal", "Nominal"), ("lower", "Asymmetric lower"), ("upper", "Asymmetric upper")):
            ax.plot(curves.action, curves[key], label=label)
        ax.set(xlabel="Common queried action", ylabel="Mean predicted profit", title="Held-out context-averaged envelopes")
        ax.legend()
        fig.savefig(output / "context_averaged_envelopes.pdf", format="pdf")
        plt.close(fig)
        fig, ax = plt.subplots(constrained_layout=True)
        bins = np.linspace(*config["action_bounds"], 31)
        histogram = []
        for endpoint, policy in policies.items():
            counts, _ = np.histogram(policy["actions"], bins=bins)
            if counts.sum() != len(state["X"]):
                raise ValueError("Histogram omitted policy actions.")
            ax.stairs(counts, bins, label=labels[endpoint])
            histogram.extend({"policy": endpoint, "left": bins[j], "right": bins[j+1], "count": int(count)}
                             for j, count in enumerate(counts))
        ax.set(xlabel="Personalized policy action", ylabel="Held-out contexts", title="Paired policy action distributions")
        ax.legend()
        fig.savefig(output / "policy_action_distributions.pdf", format="pdf")
        plt.close(fig)
        pd.DataFrame(histogram).to_csv(output / "policy_action_histograms.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        x = np.arange(len(metrics))
        axes[0].bar(x-.2, metrics.mean_nominal, width=.4, label="Nominal profit")
        axes[0].bar(x+.2, metrics.mean_lower, width=.4, label="Lower profit")
        axes[0].set(ylabel="Mean predicted profit", xlabel="Optimized objective", title="Paired endpoint metrics")
        axes[0].legend()
        axes[1].bar(x, 100*metrics.mean_acceptance)
        axes[1].axhline(100*config["acceptance_floor"], linestyle="--", label="Acceptance floor")
        axes[1].set(ylabel="Mean predicted acceptance (%)", xlabel="Optimized objective", title="Independent feasibility check")
        axes[1].legend()
        for ax in axes:
            ax.set_xticks(x, ["Nominal", "Asymmetric lower"][:len(metrics)])
        fig.savefig(output / "paired_policy_metrics.pdf", format="pdf")
        plt.close(fig)
    write_json_atomic(output / "summary.json", {"status": "complete", "contract": file_record(output / "contract.json"),
        "policies": summaries, "report_operation": "saved-array replay only; no fit, model evaluation or optimization",
        "report_source": file_record(Path(__file__)), "interpretation": contract["interpretation"]})
    outputs = {p.name: file_record(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "report_checksums.json"}
    write_json_atomic(output / "report_checksums.json", outputs)


def run_heldout_study(args, argv):
    """Run the explicit held-out stage through the existing diagnostic launcher."""
    config_path, output = args.heldout_ols.resolve(), args.output_dir.resolve()
    config = _load_config(config_path)
    stage = args.heldout_stage
    if stage == "report":
        _report(config, output)
        return
    if stage == "prepare":
        _prepare(config, config_path, output)
        return
    objectives = config["objectives"]
    pilot = stage == "pilot"
    def task(index, context):
        return _optimize(config, output, objectives[index], pilot)
    def collect(context):
        if pilot:
            records = [_read(output / "pilot" / e / "summary.json") for e in objectives]
            estimates = {r["endpoint"]: r["runtime_seconds"] *
                config["optimizer"]["max_steps"]/config["pilot_steps"] for r in records}
            hours = max(1, int(np.ceil((2*max(estimates.values())+600)/3600)))
            memory_gib = max(2, int(np.ceil(2*max(r["max_rss_kib"] for r in records)/1024**2)))
            write_json_atomic(output / "pilot_resource_estimate.json", {"pilots": records,
                "production_seconds_estimate": estimates,
                "recommended_resources": {"time_limit": f"{hours:02d}:00:00", "cpus_per_task": 1, "mem": f"{memory_gib}G"},
                "note": "Linear five-iteration extrapolation; 2x runtime/RSS allowance plus 600 seconds. Solver costs vary."})
        else:
            _report(config, output)
    resources = config["slurm"] if pilot else _read(output / "pilot_resource_estimate.json")["recommended_resources"]
    profile = replace(CPU_PROFILE, cpus_per_task=resources["cpus_per_task"],
        memory=resources["mem"], time=resources["time_limit"], job_name="heldout-ols-stein")
    plan = LaunchPlan(name=f"heldout-ols-{stage}", task_count=len(objectives), requires_jax=False,
        run_task=task, collect=collect, runs_root=str(output / "launch"), default_launch="local", slurm_profile=profile)
    run_launch_plan(plan, args=args,
        argv=[str(ROOT / "scratch/plot_generali_profit_residuals.py"), *argv], cwd=ROOT)
