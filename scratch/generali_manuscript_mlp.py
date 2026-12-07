"""Matched held-out MLP calibration and training-covariate policy study (MATH §7.24a)."""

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
from scipy.linalg import solve_triangular

from experiments.envelopes.feature_wild import WildFeatureDesign, feature_band_components, full_design_weights
from experiments.launch import LaunchPlan, run_launch_plan
from experiments.policy_utils import constant_softmax_theta, optimization_trace_summary
from experiments.provenance import file_record, save_arrays_atomic, write_json_atomic
from experiments.slurm import CPU_PROFILE
from objective.policy_preprocessing import PolicyFeaturePreprocessor
from optimization import Optimization, SteinDifferenceGradient
from reporting.real_data import resolve_real_data_model
from scratch import generali_naive_optimization as naive
from scratch.generali_heldout_ols import _checked, _models, _read
from scratch.generali_residual_basis_study import _Basis

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ols", "wls-kappa-1.5")


class _FrozenMLPBand:
    def __init__(self, contexts, basis, beta, triangular, critical):
        self.basis, self.beta, self.critical = basis, beta, float(critical)
        w1, b1, self.w2, self.b2 = basis.weights
        z = (contexts-basis.input_mean[:-1])/basis.input_scale[:-1]
        self.context = z@w1[:-1]+b1
        self.action = w1[-1]/basis.input_scale[-1]
        self.action_mean = basis.input_mean[-1]
        self.inverse_r = solve_triangular(triangular, np.eye(len(beta)))

    def features(self, actions):
        a = np.broadcast_to(np.asarray(actions), (len(self.context),))
        h1 = np.tanh(self.context+(a-self.action_mean)[:, None]*self.action)
        phi = np.column_stack((np.ones(len(a)), np.tanh(h1@self.w2+self.b2)))
        return (phi-self.basis.feature_mean)/self.basis.feature_scale

    def components(self, actions):
        phi = self.features(actions)
        fitted = phi@self.beta
        width = self.critical*np.linalg.norm(phi@self.inverse_r, axis=1)
        return {"residual_fit": fitted, "width": width,
                "radius_lower": np.maximum(0., width-fitted),
                "radius_upper": np.maximum(0., width+fitted)}


class _LowerObjective(naive._NaiveObjective):
    def __init__(self, response, band, X, config, floor, constraint_rng):
        self.band = band
        super().__init__(response, X, config, floor, constraint_rng)
        # Acceptance has no residual-band component; avoid evaluating the MLP here.
        self.constraint_estimator.objective._value_batch = lambda x, a: self.response.evaluate(a)["acceptance"]

    def _query(self, X, actions):
        parts = super()._query(X, actions)
        band = self.band.components(actions)
        return {**parts, **band, "lower": parts["nominal"]-band["radius_lower"],
                "upper": parts["nominal"]+band["radius_upper"]}

    def _value_batch(self, X, actions):
        return -self._query(X, actions)["lower"]

    def value(self, theta, X):
        return -float(self.parts(theta, X)["lower"].mean())


def _state(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def _prepare(config, config_path, output):
    if output.exists() and any(p.name != "launch" for p in output.iterdir()):
        raise FileExistsError(f"Refuse to replace existing experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    base = Path(config["baseline"])
    train_contract = _read(base/"training-covariates/contract.json")
    held_contract = _read(base/"contract.json")
    assert train_contract["dataset"]["sha256"] == held_contract["dataset"]["sha256"]
    assert all(train_contract["models"][k]["sha256"] == held_contract["models"][k]["sha256"] for k in train_contract["models"])
    # Reuse the exact prepared model responses; no training outcomes are loaded.
    train_rows = pd.read_csv(_checked(train_contract["rows"]), float_precision="round_trip")
    assert not {"is_churn", "Y_G_Loss", "oof_residual", "oof_acceptance_proba"}.intersection(train_rows)
    indices = np.sort(np.random.default_rng(config["cohort_seed"]).choice(
        len(train_rows), config["optimization_rows"], replace=False))
    rows = train_rows.iloc[indices].copy()
    reserved = pd.read_csv(_checked(train_contract["reserved_calibration_ids"]))
    assert rows.split.eq("train").all() and not rows.id.isin(reserved.id).any()
    rows.to_csv(output/"optimization_covariates.csv", index=False)
    held = pd.read_csv(_checked(held_contract["rows"]), float_precision="round_trip")
    assert len(held) == 4999 and held.split.eq("held_out").all()
    models, paths = _models({}, held_contract["models"])
    for artifact in models.values():
        artifact.model.get_booster().set_param({"nthread": 2})
    acceptance = models["acceptance"]
    processor = PolicyFeaturePreprocessor(standardize=True, sphere=True, pca_dim=None)
    X = processor.fit_transform(acceptance.preprocessor.transform(rows[list(acceptance.x_feature_cols)]).to_numpy(float))
    glm = resolve_real_data_model("glm")
    upstream = glm.acceptance_artifact
    names = list(upstream.preprocessor.numeric_feature_names_)
    with np.load(config["historical_fit"]) as old:
        np.testing.assert_array_equal(old["feature_names"][1:-1], ["z:"+s for s in names])
        draw_seeds = old["bootstrap_draw_seeds"][:config["bootstrap"]["count"]].copy()
    contexts = upstream.preprocessor.transform(rows[list(upstream.x_feature_cols)])[names].to_numpy(float)
    calibration_contexts = upstream.preprocessor.transform(held[list(upstream.x_feature_cols)])[names].to_numpy(float)
    mlp_record = file_record(config["mlp"])
    assert mlp_record["sha256"] == "07ab7c21b511f377f7bc839d309df2b852b19a3652763414a47b01a79900bae7"
    basis = _Basis.restore(_state(config["mlp"]))
    held_state = _state(_checked(held_contract["prepared"]))
    np.testing.assert_array_equal(held.source_row_index, held_state["row_indices"])
    inputs = np.column_stack((calibration_contexts, held_state["historical_actions"]))
    phi = basis.evaluate(inputs)
    residual = held_state["observed_profit"]-held_state["historical_profit"]
    signs = np.stack([2*np.random.default_rng(int(seed)).integers(0, 2, size=len(held), dtype=np.int8)-1 for seed in draw_seeds])
    weights, weighting = full_design_weights(phi, config["kappa"])
    calibration_diagnostics = {}
    for method, w in zip(METHODS, (np.ones(len(held)), weights)):
        folder = output/method
        folder.mkdir()
        design = WildFeatureDesign(phi, weights=w)
        beta = design.fit(residual)
        fitted_errors = residual-phi@beta
        errors, statistics = design.bootstrap_errors(fitted_errors, signs)
        critical = float(np.partition(statistics, math.ceil(len(signs)*(1-config["bootstrap"]["delta"]))-1)[
            math.ceil(len(signs)*(1-config["bootstrap"]["delta"]))-1])
        # Independent weighted least-squares refits check the actual wild outcomes.
        for b in (0, 17, len(signs)-1):
            ystar = phi@beta+fitted_errors*signs[b]
            refit = np.linalg.lstsq(np.sqrt(w)[:, None]*phi, np.sqrt(w)*ystar, rcond=None)[0]
            np.testing.assert_allclose(refit-beta, errors[b], rtol=1e-8, atol=1e-8)
        diag = {"n": len(held), "p": phi.shape[1], "critical": critical,
                "condition_number": design.condition_number, "max_weighted_leverage": float(design.leverage.max()),
                "residual_mean": float(residual.mean()), "postfit_rmse": float(np.sqrt(np.mean(fitted_errors**2))),
                "independent_refits_verified": [0, 17, len(signs)-1]}
        if method != "ols":
            diag.update(weighting)
            assert design.leverage.max() <= weighting["weighted_leverage_bound"]+1e-12
        calibration_diagnostics[method] = diag
        save_arrays_atomic(folder/"band.npz", **basis.state(), beta=beta, triangular=design.triangular,
            critical=np.array(critical), statistics=statistics, bootstrap_errors=errors, draw_seeds=draw_seeds,
            weights=w, leverage=design.leverage, residuals=fitted_errors)
    save_arrays_atomic(output/"calibration.npz", row_indices=held_state["row_indices"],
        inputs=inputs, features=phi, residual_target=residual, full_leverage=WildFeatureDesign(phi).leverage)
    with np.load(_checked(train_contract["prepared"])) as saved:
        np.testing.assert_array_equal(rows.source_row_index, saved["row_indices"][indices])
        keys = ("premium", "loss", "historical_actions", "historical_profit", "historical_acceptance", "model_inputs")
        state = {key: saved[key][indices] for key in keys}
        state["action_thresholds"] = saved["action_thresholds"]
    table = np.load(_checked(train_contract["acceptance_cache"]), mmap_mode="r")[:, indices]
    np.save(output/"acceptance_intervals.npy", table)
    response = naive._CachedTreeResponses(state["action_thresholds"], table, state["premium"], state["loss"])
    reference = float(np.median(state["historical_actions"]))
    derivative = (response.evaluate(reference+.01)["acceptance"]-response.evaluate(reference-.01)["acceptance"])/.02
    groups, representatives = naive._sensitivity_groups(derivative)
    save_arrays_atomic(output/"prepared.npz", **state, X=X, contexts=contexts,
        row_indices=rows.source_row_index.to_numpy(), parent_positions=indices, groups=groups,
        representatives=representatives, derivative=derivative, grid=np.linspace(-.1, .2, 301),
        **{f"policy_{k}": v for k, v in processor.to_state()["arrays"].items()})
    sources = naive._snapshot(output)
    for name in (Path(__file__).name, "generali_residual_basis_study.py"):
        source = ROOT/"scratch"/name
        dest = output/"sources/scratch"/name
        shutil.copy2(source, dest)
        sources.append({"source": file_record(source), "snapshot": file_record(dest)})
    contract = {"config": config, "config_input": file_record(config_path), "models": {k:file_record(p) for k,p in paths.items()},
        "dataset": train_contract["dataset"], "parents": [file_record(base/"contract.json"), file_record(base/"training-covariates/contract.json")],
        "mlp": mlp_record, "upstream_transform": glm.provenance()["acceptance_artifact"],
        "historical_bootstrap_seeds": file_record(config["historical_fit"]),
        "calibration_rows": 4999, "optimization_rows": len(rows), "training_targets_loaded": [],
        "representation_separation_audit": "Not performed, as explicitly requested; November 2 feature map reused unchanged.",
        "policy_preprocessor": processor.to_state()["metadata"], "model_columns": train_contract["model_columns"],
        "residual_input_columns": names+["U"], "acceptance_floor": float(state["historical_acceptance"].mean()),
        "initial_acceptance": float(response.evaluate(config["initial_action"])["acceptance"].mean()),
        "sensitivity_reference_action": reference, "sensitivity_step": .01,
        "seeds": train_contract["seeds"], "calibration_diagnostics": calibration_diagnostics,
        "sources": sources, "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "prepared": file_record(output/"prepared.npz"), "acceptance_cache": file_record(output/"acceptance_intervals.npy"),
        "calibration": file_record(output/"calibration.npz"), "rows": file_record(output/"optimization_covariates.csv"),
        "bands": {method: file_record(output/method/"band.npz") for method in METHODS},
        "preparation_seconds": time.perf_counter()-started,
        "interpretation": "Frozen-feature coefficient-ellipsoid wild bootstrap, not exact action-supremum calibration. Full-design fixed WLS weights. Asymmetric endpoints transferred per customer before averaging. Conditional model adequacy and true coverage unknown."}
    write_json_atomic(output/"resolved_config.json", config)
    write_json_atomic(output/"contract.json", contract)
    print(json.dumps({"preparation_seconds": contract["preparation_seconds"], "floor": contract["acceptance_floor"], "calibration": calibration_diagnostics}), flush=True)


def _load(output, method, *, numerical=False):
    contract = _read(output/"contract.json")
    if numerical:
        for item in contract["sources"]:
            _checked(item["source"])
            _checked(item["snapshot"])
    state = _state(_checked(contract["prepared"]))
    band_state = _state(_checked(contract["bands"][method]))
    basis = _Basis.restore(band_state)
    band = _FrozenMLPBand(state["contexts"], basis, band_state["beta"], band_state["triangular"], band_state["critical"])
    response = naive._CachedTreeResponses(state["action_thresholds"],
        np.load(_checked(contract["acceptance_cache"]), mmap_mode="r"), state["premium"], state["loss"])
    rngs = {k: np.random.default_rng(v) for k,v in contract["seeds"].items()}
    objective = _LowerObjective(response, band, state["X"], contract["config"], contract["acceptance_floor"], rngs["constraint_gradient"])
    return contract, state, band_state, objective, rngs


def _optimizer(objective, state, config, rngs, reporter=None, steps=None):
    opt = config["optimizer"]
    return Optimization(objective, state["X"], SteinDifferenceGradient(), algorithm=opt["algorithm"],
        t_steps=opt["max_steps"] if steps is None else steps, n_grad_samples=opt["n_grad_samples"],
        sigma=opt["sigma"], perturbation_space="u", grad_norm_tol=opt["grad_norm_tol"],
        initial_constr_penalty=opt["initial_constr_penalty"], gradient_rng=rngs["objective_gradient"], step_reporter=reporter)


def _pilot(output, method):
    contract, state, band_state, obj, rngs = _load(output, method, numerical=True)
    destination = output/method/"pilot"
    destination.mkdir()
    actions = np.random.default_rng(726).uniform(-.13, .23, len(state["X"]))
    phi = obj.band.basis.evaluate(np.column_stack((state["contexts"], actions)))
    np.testing.assert_allclose(obj.band.features(actions), phi, rtol=1e-12, atol=1e-12)
    direct = feature_band_components(phi, band_state["beta"], band_state["triangular"], band_state["critical"])
    for key, value in direct.items():
        np.testing.assert_allclose(obj.band.components(actions)[key], value, rtol=1e-10, atol=1e-9)
    theta0 = constant_softmax_theta(obj.policy, state["X"].shape[1], contract["config"]["initial_action"])
    progress = naive._Progress(destination, obj, rngs)
    optimizer = _optimizer(obj, state, contract["config"], rngs, progress, steps=5)
    optimizer._minimize_fn = naive._observe_minimizer(optimizer._minimize_fn, destination)
    theta, trace = optimizer.solve(theta0)
    write_json_atomic(destination/"summary.json", {"seconds": time.perf_counter()-progress.started,
        "solver": optimization_trace_summary(trace), "exact_mlp_formula_checked": True,
        "role": "Timing pilot only; full solves restart both random streams and theta0."})
    print(method, _read(destination/"summary.json"), flush=True)


def _optimize(output, method):
    contract, state, band_state, objective, rngs = _load(output, method, numerical=True)
    config = contract["config"]
    destination = output/method/"optimization"
    destination.mkdir()
    theta0 = constant_softmax_theta(objective.policy, state["X"].shape[1], config["initial_action"])
    progress = naive._Progress(destination, objective, rngs)
    optimizer = _optimizer(objective, state, config, rngs, progress)
    optimizer._minimize_fn = naive._observe_minimizer(optimizer._minimize_fn, destination)
    base = {"status": "running", "contract": file_record(output/"contract.json"),
            "method": method, "pid": os.getpid(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "optimizer_entry": "optimization.Optimization.solve / SteinDifferenceGradient"}
    write_json_atomic(destination/"summary.json", base)
    theta, trace = optimizer.solve(theta0)
    parts = objective.parts(theta, state["X"])
    models, _ = _models({}, contract["models"])
    models["acceptance"].model.get_booster().set_param({"nthread": 2})
    check = pd.DataFrame(state["model_inputs"], columns=contract["model_columns"])
    check["U"] = parts["actions"]
    native = models["acceptance"].model.predict_proba(check)[:, 1].astype(float)
    np.testing.assert_array_equal(native, parts["acceptance"])
    direct = feature_band_components(objective.band.basis.evaluate(np.column_stack((state["contexts"], parts["actions"]))),
        band_state["beta"], band_state["triangular"], band_state["critical"])
    for key, value in direct.items():
        np.testing.assert_allclose(parts[key], value, rtol=1e-10, atol=1e-9)
    save_arrays_atomic(destination/"policy.npz", theta=theta, theta0=theta0, **parts,
        row_indices=state["row_indices"], theta_trace=np.array(trace.theta_values),
        objective_trace=trace.objective_values, gradient_norm_trace=trace.theta_grad_norms,
        acceptance_trace=trace.mean_acceptance_values)
    gain = parts["nominal"]-state["historical_profit"]
    summary = {**base, "status": "complete", "solver": optimization_trace_summary(trace),
        "n": len(gain), "mean_profit": float(parts["nominal"].mean()), "mean_lower": float(parts["lower"].mean()),
        "historical_mean_profit": float(state["historical_profit"].mean()),
        "gain_per_customer": float(gain.mean()), "gain_total": float(gain.sum()),
        "mean_acceptance": float(native.mean()), "acceptance_floor": contract["acceptance_floor"],
        "feasible": bool(native.mean() >= contract["acceptance_floor"]),
        "seconds": time.perf_counter()-progress.started, "artifact": file_record(destination/"policy.npz"),
        "independent_native_and_band_replay": "passed", "rng_after": {k:r.bit_generator.state for k,r in rngs.items()}}
    write_json_atomic(destination/"summary.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("rng_after", "contract")}), flush=True)


def _evaluate(output):
    for method in METHODS:
        contract, state, band_state, objective, _ = _load(output, method)
        masks = [np.ones(len(state["X"]), dtype=bool), *[state["groups"] == i for i in range(3)]]
        curves = {key: [] for key in ("nominal", "lower", "upper", "acceptance")}
        for action in state["grid"]:
            parts = objective._query(state["X"], action)
            for key in curves:
                curves[key].append([parts[key][mask].mean() for mask in masks])
        path = output/method/"mean_curves.npz"
        if path.exists():
            raise FileExistsError(path)
        save_arrays_atomic(path, grid=state["grid"], **{k:np.array(v) for k,v in curves.items()})
    write_json_atomic(output/"evaluation_provenance.json", {"contract": file_record(output/"contract.json"),
        "outputs": [file_record(output/m/"mean_curves.npz") for m in METHODS],
        "new_optimization": False, "aggregation": "Transfer each customer's endpoints, then average over all 20000."})


def run_manuscript_mlp(args, argv):
    """Use the existing residual-study launcher for explicit MLP study stages."""
    config_path, output = args.manuscript_mlp.resolve(), args.output_dir.resolve()
    config = _read(config_path)
    if config.get("revision") == "phi128-matched-spline":
        from scratch.generali_phi128_optimization import run
        return run(args, argv, config, config_path, output)
    if config.get("revision") == "previous-year-mlp-acceptance":
        from scratch.generali_previous_year_mlp_optimization import run
        return run(args, argv, config, config_path, output)
    stage = args.manuscript_mlp_stage
    if stage == "report":
        from scratch.plot_generali_manuscript_mlp import report
        report(output)
        return
    if stage in ("prepare", "evaluate"):
        if stage == "prepare":
            _prepare(config, config_path, output)
        else:
            _evaluate(output)
        return
    if _read(output/"resolved_config.json") != config:
        raise ValueError("Configuration changed since preparation.")
    resources = config["slurm"]
    profile = replace(CPU_PROFILE, partition=resources["partition"], cpus_per_task=resources["cpus_per_task"],
        memory=resources["mem"], time=resources["time_limit"], job_name="generali-mlp-ols-wls")
    action = _pilot if stage == "pilot" else _optimize
    plan = LaunchPlan(name="generali-mlp-"+stage, task_count=2, requires_jax=False,
        run_task=lambda index, context: action(output, METHODS[index]),
        runs_root=str(output/"launch"), default_launch="local", default_array=True, slurm_profile=profile)
    run_launch_plan(plan, args=args, argv=[str(ROOT/"scratch/plot_generali_profit_residuals.py"), *argv], cwd=ROOT)
