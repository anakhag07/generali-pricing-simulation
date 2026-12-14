"""Previous-year frozen phi × supplied acceptance comparison (MATH §7.24c).

An explicit revision of the manuscript MLP workflow, using its optimizer,
cohort and bootstrap construction. No representation is fitted here.
"""
from dataclasses import replace
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import time
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
from scipy.interpolate import PPoly
from scipy.linalg import solve_triangular

from experiments.envelopes.feature_wild import WildFeatureDesign, feature_band_components, full_design_weights
from experiments.launch import LaunchPlan, run_launch_plan
from experiments.policy_utils import constant_softmax_theta, optimization_trace_summary
from experiments.provenance import file_record, save_arrays_atomic, write_json_atomic
from experiments.slurm import GPU_PROFILE
from scratch import generali_manuscript_mlp as manuscript
from scratch import generali_naive_optimization as naive
from scratch import generali_previous_year_mlp as previous
from scratch.generali_heldout_ols import _PreparedResponses, _checked, _models, _read

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("raw_xgb", "supplied_smoothed")
METHODS = manuscript.METHODS
COMPONENTS = ("residual_fit", "width", "radius_lower", "radius_upper")


def tasks(config):
    """Stable paired array order: each artifact's naive baseline then 24 fits."""
    result = []
    for variant in VARIANTS:
        result.append(dict(variant=variant, phi="none", method="naive"))
        for widths in config["architectures"]:
            for seed in config["replicates"]:
                phi = previous._task_name(widths, seed)
                result.extend(dict(variant=variant, phi=phi, method=m) for m in METHODS)
    return result


def task_name(task):
    return "__".join(task[k] for k in ("variant", "phi", "method"))


def curve_churn(curve, actions):
    """Independent Horner replay of saved coefficients and original tail rules."""
    a = np.asarray(actions, dtype=float)
    x, c = np.asarray(curve["x"]), np.asarray(curve["c"])
    j = np.clip(np.searchsorted(x, a, side="right")-1, 0, len(x)-2)
    dx = a-x[j]
    p = np.zeros_like(a)
    for coefficient in c:
        p = p*dx+coefficient[j]
    p = np.clip(p, 0., 1.)
    p = np.where(a < curve["x_min"], curve["p_min"], p)
    p = np.where(a > curve["x_max"], np.clip(
        curve["p_max"]+curve["slope_p"]*(a-curve["x_max"]), 0., 1.), p)
    return p


def repair_wrapper(path, processing_root):
    """Restore SciPy ABI in memory; never refit or mutate the supplied pickle."""
    sys.path.insert(0, str(processing_root))
    with Path(path).open("rb") as stream:
        wrapper = pickle.load(stream)
    wrapper._model.n_jobs = 4
    wrapper._model.get_booster().set_param({"nthread": 4})
    curves = {}
    for pid, curve in wrapper._curves.items():
        old = curve.interp
        c = np.asarray(old._c if hasattr(old, "_c") else old.c).copy()
        x = np.asarray(old._x if hasattr(old, "_x") else old.x).copy()
        curve.interp = PPoly(c, x, extrapolate=False)
        saved = {key: float(getattr(curve, key)) for key in ("x_min", "p_min", "x_max", "p_max", "slope_p")}
        saved.update(c=c.tolist(), x=x.tolist())
        query = np.r_[x, np.linspace(x[0]-1, x[-1]+1, 1001)]
        np.testing.assert_allclose(curve(query), curve_churn(saved, query), rtol=1e-13, atol=1e-14)
        np.testing.assert_array_equal(curve.interp.c, c)
        curves[str(pid)] = saved
    # NumPy 2 also rejects the original float(one_element_array) conversion.
    # Preserve the original dispatch and probability ordering, extracting the
    # single curve result explicitly instead of modifying any curve values.
    wrapper.predict_proba = MethodType(compatible_wrapper_probabilities, wrapper)
    return wrapper, curves


def compatible_wrapper_probabilities(wrapper, frame):
    """Original wrapper dispatch with explicit scalar extraction for NumPy 2."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("SmoothedXGBoostWrapper requires a DataFrame input.")
    if not wrapper._curves:
        return wrapper._raw_predict_proba(frame)
    frame = frame.reset_index(drop=True)
    has_id = "id" in frame.columns
    accept, raw_indices = np.empty(len(frame)), []
    for i, row in frame.iterrows():
        pid = str(row["id"]) if has_id else None
        if pid and pid in wrapper._curves:
            u = float(row[wrapper._u_col])
            churn = np.clip(wrapper._curves[pid](np.array([u])), 0., 1.).item()
            accept[i] = 1.-churn
        else:
            raw_indices.append(i)
    if raw_indices:
        accept[raw_indices] = wrapper._raw_predict_proba(frame.iloc[raw_indices])[:, 0]
    return np.column_stack((accept, 1.-accept))


class SuppliedResponses(naive._CachedTreeResponses):
    """Original wrapper semantics: saved curves for matched IDs, trees otherwise."""
    def __init__(self, thresholds, probabilities, premium, loss, ids, curves):
        super().__init__(thresholds, probabilities, premium, loss)
        self.curves = [(i, curves[str(pid)]) for i, pid in enumerate(ids) if str(pid) in curves]

    def evaluate(self, actions):
        parts = super().evaluate(actions)
        a = np.broadcast_to(np.asarray(actions, dtype=float), self.premium.shape)
        q = parts["acceptance"]
        for i, curve in self.curves:
            q[i] = 1.-curve_churn(curve, a[i])
        return {"acceptance": q, "nominal": q*((1+a)*self.premium-self.loss)}


class FrozenBand:
    """Cache action-free first-layer terms; evaluate arbitrary depths in float64."""
    def __init__(self, inputs, representation, preprocessing, band, *, gpu=False):
        index = preprocessing["numeric"].index("U")
        self.index = index
        self.mean, self.scale = preprocessing["mean"][index], preprocessing["scale"][index]
        layers = previous._layers(representation["theta"], inputs.shape[1], representation["widths"].tolist())[:-1]
        first, bias = layers[0]
        # The encoded action is among numeric columns, before all one-hot columns.
        context_inputs = inputs.copy()
        context_inputs[:, index] = 0.
        context = context_inputs@first+bias
        action = first[index]/self.scale
        self.n = len(inputs)
        mean, scale = representation["feature_mean"], representation["feature_scale"]
        beta = band["beta"]
        inverse = solve_triangular(band["triangular"], np.eye(len(beta)))
        critical = float(band["critical"])
        xp = np
        if gpu:
            import jax
            import jax.numpy as jnp
            jax.config.update("jax_enable_x64", True)
            if not any(d.platform == "gpu" for d in jax.devices()):
                raise RuntimeError("Production frozen-feature evaluation requires a GPU allocation.")
            xp = jnp
        context, action, mean, scale, beta, inverse = map(xp.asarray, (context, action, mean, scale, beta, inverse))
        remaining = [(xp.asarray(w), xp.asarray(b)) for w, b in layers[1:]]

        def features(a):
            h = xp.tanh(context+(a-self.mean)[:, None]*action)
            for w, b in remaining:
                h = xp.tanh(h@w+b)
            return (xp.concatenate((xp.ones((self.n, 1)), h), axis=1)-mean)/scale

        def components(a):
            phi = features(a)
            fitted = phi@beta
            width = critical*xp.linalg.norm(phi@inverse, axis=1)
            return xp.stack((fitted, width, xp.maximum(0., width-fitted), xp.maximum(0., width+fitted)))
        self._features = jax.jit(features) if gpu else features
        self._components = jax.jit(components) if gpu else components

    def features(self, actions):
        return np.asarray(self._features(np.broadcast_to(actions, (self.n,))))

    def components(self, actions):
        return dict(zip(COMPONENTS, np.asarray(self._components(np.broadcast_to(actions, (self.n,))))))


def fit_band(phi, target, weights, signs, delta):
    design = WildFeatureDesign(phi, weights=weights)
    beta = design.fit(target)
    residuals = target-phi@beta
    errors, statistics = design.bootstrap_errors(residuals, signs)
    rank = math.ceil((1-delta)*len(signs))-1
    critical = np.partition(statistics, rank)[rank]
    for b in sorted(set((0, min(17, len(signs)-1), len(signs)-1))):
        ystar = phi@beta+residuals*signs[b]
        refit = np.linalg.lstsq(np.sqrt(weights)[:, None]*phi, np.sqrt(weights)*ystar, rcond=None)[0]
        np.testing.assert_allclose(refit-beta, errors[b], rtol=1e-8, atol=1e-8)
    return dict(beta=beta, triangular=design.triangular, critical=np.array(critical),
                residuals=residuals, statistics=statistics, bootstrap_errors=errors,
                weights=weights, leverage=design.leverage,
                condition_number=np.array(design.condition_number))


def _model_frame(artifact, frame):
    transformed = artifact.preprocessor.transform(frame[list(artifact.x_feature_cols)]).reset_index(drop=True)
    transformed["U"] = frame.U.to_numpy(float)
    return transformed


def prepare(config, config_path, output):
    if output.exists() and any(p.name != "launch" for p in output.iterdir()):
        raise FileExistsError(f"Refuse to replace prepared experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    parent = _read(Path(config["cohort"])/"contract.json")
    held_parent = _read(Path(config["baseline"])/"contract.json")
    phi_root = Path(config["phi_root"])
    phi_parent = _read(phi_root/"contract.json")
    rows = pd.read_csv(_checked(parent["rows"]), float_precision="round_trip")
    held = pd.read_csv(_checked(held_parent["rows"]), float_precision="round_trip")
    assert len(rows) == 20000 and rows.split.eq("train").all()
    assert len(held) == 4999 and held.split.eq("held_out").all()
    assert not set(rows.id).intersection(held.id)
    assert not {"is_churn", "Y_G_Loss", "oof_residual", "oof_acceptance_proba"}.intersection(rows)
    phi_ids = pd.read_csv(_checked(phi_parent["rows"]), usecols=["id"]).id
    assert not rows.id.isin(phi_ids).any() and not held.id.isin(phi_ids).any()
    state = manuscript._state(_checked(parent["prepared"]))
    held_state = manuscript._state(_checked(held_parent["prepared"]))
    np.testing.assert_array_equal(rows.source_row_index, state["row_indices"])
    np.testing.assert_array_equal(held.source_row_index, held_state["row_indices"])
    for key in ("acceptance", "loss"):
        assert parent["models"][key]["sha256"] == held_parent["models"][key]["sha256"] == phi_parent["models"][key]["sha256"]
    models, _ = _models({}, parent["models"])
    for model in models.values():
        model.model.get_booster().set_param({"nthread": 4})
    wrapper_path = Path(config["wrapper"])
    assert file_record(wrapper_path)["sha256"] == config["wrapper_sha256"]
    wrapper, curves = repair_wrapper(wrapper_path, config["processing_root"])
    write_json_atomic(output/"supplied_curves.json", curves)
    embedded = SimpleNamespace(model=wrapper._model, preprocessor=wrapper._prep["preprocessor"],
                               x_feature_cols=wrapper._prep["x_feature_cols"])
    cache_info, calibration_targets = {}, {}
    responses = {}
    for variant, artifact in zip(VARIANTS, (models["acceptance"], embedded)):
        folder = output/"responses"/variant
        folder.mkdir(parents=True)
        model_frame = _model_frame(artifact, rows)
        # sklearn prediction respects the saved early-stopping iteration. The
        # wrapper's 200-tree booster predicts with its first 198 trees.
        iteration_range = artifact.model._get_iteration_range((0, 0))
        native = _PreparedResponses(artifact, model_frame, state["premium"], state["loss"])
        import xgboost as xgb
        direct_native = artifact.model.get_booster().predict(xgb.DMatrix(
            model_frame.to_numpy(np.float32), feature_names=list(model_frame.columns)),
            iteration_range=iteration_range)
        np.testing.assert_array_equal(direct_native, native.evaluate(rows.U.to_numpy(float))["acceptance"])
        if variant == "raw_xgb":
            thresholds = state["action_thresholds"]
            shutil.copy2(_checked(parent["acceptance_cache"]), folder/"intervals.npy")
            table = np.load(folder/"intervals.npy", mmap_mode="r")
        else:
            thresholds, table = naive._build_action_cache(native, folder/"intervals.npy")
        selected_curves = curves if variant == "supplied_smoothed" else {}
        response = SuppliedResponses(thresholds, table, state["premium"], state["loss"], rows.id, selected_curves)
        # Exact interval cache validation, including native float32 boundary neighbors.
        for action in (state["historical_actions"], -.13, .08, .23,
                       np.resize(thresholds, len(rows)),
                       np.nextafter(np.resize(thresholds, len(rows)), np.float32(-np.inf))):
            raw = native.evaluate(action)["acceptance"]
            for i, curve in response.curves:
                raw[i] = 1.-curve_churn(curve, np.broadcast_to(action, (len(rows),))[i])
            np.testing.assert_array_equal(response.evaluate(action)["acceptance"], raw)
        if variant == "supplied_smoothed":
            for action in (state["historical_actions"], -.13, .23):
                query = rows.copy(); query["U"] = action
                np.testing.assert_allclose(wrapper.predict_proba(query)[:, 0], response.evaluate(action)["acceptance"], rtol=0., atol=1e-14)
            calibrated_q = wrapper.predict_proba(held)[:, 0]
        else:
            calibrated_q = artifact.model.predict_proba(_model_frame(artifact, held))[:, 1].astype(float)
            np.testing.assert_array_equal(calibrated_q, held_state["historical_acceptance"])
        historical = response.evaluate(state["historical_actions"])
        calibrated_nominal = calibrated_q*((1+held_state["historical_actions"])*held_state["premium"]-held_state["loss"])
        calibration_targets[variant] = held_state["observed_profit"]-calibrated_nominal
        save_arrays_atomic(folder/"state.npz", thresholds=thresholds, model_inputs=model_frame.to_numpy(float),
            historical_profit=historical["nominal"], historical_acceptance=historical["acceptance"],
            calibration_acceptance=calibrated_q, calibration_nominal=calibrated_nominal,
            calibration_target=calibration_targets[variant])
        artifact.model.get_booster().save_model(folder/"native.json")
        cache_info[variant] = {"state": file_record(folder/"state.npz"), "table": file_record(folder/"intervals.npy"),
            "native": file_record(folder/"native.json"), "model_columns": list(model_frame.columns),
            "iteration_range": list(iteration_range),
            "cached_optimization_rows": len(response.curves), "cached_calibration_rows": int(held.id.astype(str).isin(selected_curves).sum()),
            "native_and_wrapper_parity": "passed", "initial_acceptance": float(response.evaluate(.08)["acceptance"].mean())}
        responses[variant] = response
    preprocessing = _read(_checked(phi_parent["preprocessing"]))
    encoded, held_encoded = previous.transform(rows, preprocessing), previous.transform(held, preprocessing)
    save_arrays_atomic(output/"phi_inputs.npz", optimization=encoded, calibration=held_encoded)
    save_arrays_atomic(output/"prepared.npz", **{k: state[k] for k in ("X", "premium", "loss", "historical_actions", "row_indices", "groups", "representatives")},
                       ids=rows.id.astype(str).to_numpy(dtype=str))
    shutil.copy2(_checked(parent["rows"]), output/"optimization_covariates.csv")
    shutil.copy2(_checked(phi_parent["preprocessing"]), output/"preprocessing.json")
    draw_seeds = manuscript._state(_checked(parent["bands"]["ols"]))["draw_seeds"]
    assert len(draw_seeds) == config["bootstrap"]["count"]
    signs = np.stack([2*np.random.default_rng(int(s)).integers(0, 2, size=len(held), dtype=np.int8)-1 for s in draw_seeds])
    representation_records, band_records, diagnostics = {}, {}, []
    for name in dict.fromkeys(t["phi"] for t in tasks(config) if t["phi"] != "none"):
        summary = _read(phi_root/"tasks"/name/"summary.json")
        source = _checked(summary["artifacts"]["representation.npz"])
        _checked(summary["preprocessing"])
        assert summary["preprocessing"]["sha256"] == phi_parent["preprocessing"]["sha256"]
        destination = output/"representations"/name
        destination.mkdir(parents=True)
        shutil.copy2(source, destination/"representation.npz")
        rep = manuscript._state(source)
        phi = (previous.frozen_features(rep["theta"], held_encoded, rep["widths"].tolist())-rep["feature_mean"])/rep["feature_scale"]
        w, weighting = full_design_weights(phi, config["kappa"])
        save_arrays_atomic(destination/"calibration_features.npz", features=phi, draw_seeds=draw_seeds)
        representation_records[name] = {"artifact": file_record(destination/"representation.npz"),
            "source": file_record(source), "training_summary": file_record(phi_root/"tasks"/name/"summary.json"),
            "features": file_record(destination/"calibration_features.npz")}
        for variant in VARIANTS:
            for method, weights in zip(METHODS, (np.ones(len(held)), w)):
                task = dict(variant=variant, phi=name, method=method)
                key = task_name(task)
                folder = output/"bands"/key; folder.mkdir(parents=True)
                band = fit_band(phi, calibration_targets[variant], weights, signs, config["bootstrap"]["delta"])
                if method != "ols":
                    assert band["leverage"].max() <= weighting["weighted_leverage_bound"]+1e-12
                save_arrays_atomic(folder/"band.npz", **band)
                band_records[key] = file_record(folder/"band.npz")
                diagnostics.append({**task, "critical": float(band["critical"]),
                    "condition_number": float(band["condition_number"]), "max_leverage": float(band["leverage"].max()),
                    "postfit_rmse": float(np.sqrt(np.mean(band["residuals"]**2))), "postfit_mae": float(np.mean(abs(band["residuals"]))),
                    **({} if method == "ols" else weighting)})
        print("Calibrated", name, flush=True)
    pd.DataFrame(diagnostics).to_csv(output/"calibration_diagnostics.csv", index=False)
    sources = naive._snapshot(output)
    additional = [Path(__file__), ROOT/"scratch/generali_manuscript_mlp.py", ROOT/"scratch/generali_previous_year_mlp.py",
                  ROOT/"scratch/generali_residual_basis_study.py", ROOT/"scratch/plot_generali_previous_year_mlp_optimization.py", config_path]
    for path in additional:
        destination = output/"sources"/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, destination)
        sources.append({"source": file_record(path), "snapshot": file_record(destination)})
    # Preserve the external code used to deserialize the supplied wrapper as well.
    for path in sorted(Path(config["processing_root"]).rglob("*.py")):
        if any(p.startswith(".") or p in ("__pycache__", "venv") for p in path.relative_to(config["processing_root"]).parts):
            continue
        destination = output/"sources/model_processing"/path.relative_to(config["processing_root"])
        destination.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, destination)
        sources.append({"source": file_record(path), "snapshot": file_record(destination)})
    contract = {"config": config, "config_input": file_record(config_path), "tasks": tasks(config),
        "parents": [file_record(Path(config[k])/"contract.json") for k in ("cohort", "baseline", "phi_root")],
        "models": {**parent["models"], "supplied_wrapper": file_record(wrapper_path)},
        "prepared": file_record(output/"prepared.npz"), "phi_inputs": file_record(output/"phi_inputs.npz"),
        "preprocessing": file_record(output/"preprocessing.json"), "curves": file_record(output/"supplied_curves.json"),
        "rows": file_record(output/"optimization_covariates.csv"), "calibration_rows": held_parent["rows"],
        "responses": cache_info, "representations": representation_records, "bands": band_records,
        "acceptance_floor": parent["acceptance_floor"], "seeds": parent["seeds"], "sources": sources,
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "environment": {p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandas", "xgboost", "jax", "jaxlib")},
        "preparation_seconds": time.perf_counter()-started, "training_targets_loaded": [],
        "separation": "Previous-year phi IDs, calibration IDs and optimization IDs are disjoint; fixed phi transform; no retraining.",
        "wrapper_repair": "Exact original polynomial coefficients and tails restored in memory; NumPy scalar extraction via item(); all 200 curves independently replayed. No smoothing refit; original fallback preserved.",
        "interpretation": "Two supplied artifacts as-is. Coefficient-ellipsoid wild bootstrap; full-design WLS fixed across draws; customer-level asymmetric transfer. Real-data simultaneous coverage and counterfactual regret unknown."}
    write_json_atomic(output/"resolved_config.json", config)
    write_json_atomic(output/"contract.json", contract)
    print(json.dumps({"prepared": str(output), "tasks": len(tasks(config)), "seconds": contract["preparation_seconds"]}), flush=True)


def response_for(output, contract, state, variant):
    record = contract["responses"][variant]
    saved = manuscript._state(_checked(record["state"]))
    curves = _read(_checked(contract["curves"])) if variant == "supplied_smoothed" else {}
    response = SuppliedResponses(saved["thresholds"], np.load(_checked(record["table"]), mmap_mode="r"),
        state["premium"], state["loss"], state["ids"], curves)
    return response, saved


def load(output, task, *, gpu=True):
    contract = _read(output/"contract.json")
    for record in contract["sources"]:
        _checked(record["source"]); _checked(record["snapshot"])
    state = manuscript._state(_checked(contract["prepared"]))
    response, response_state = response_for(output, contract, state, task["variant"])
    rngs = {k: np.random.default_rng(v) for k, v in contract["seeds"].items()}
    band_state, rep, inputs = None, None, None
    if task["method"] == "naive":
        objective = naive._NaiveObjective(response, state["X"], contract["config"], contract["acceptance_floor"], rngs["constraint_gradient"])
    else:
        band_state = manuscript._state(_checked(contract["bands"][task_name(task)]))
        rep = manuscript._state(_checked(contract["representations"][task["phi"]]["artifact"]))
        inputs = manuscript._state(_checked(contract["phi_inputs"]))["optimization"]
        band = FrozenBand(inputs, rep, _read(_checked(contract["preprocessing"])), band_state, gpu=gpu)
        objective = manuscript._LowerObjective(response, band, state["X"], contract["config"], contract["acceptance_floor"], rngs["constraint_gradient"])
    return contract, state, response_state, objective, rngs, band_state, rep, inputs


def verify_band(objective, inputs, rep, band_state, preprocessing, actions):
    encoded = inputs.copy()
    index = preprocessing["numeric"].index("U")
    encoded[:, index] = (actions-preprocessing["mean"][index])/preprocessing["scale"][index]
    phi = (previous.frozen_features(rep["theta"], encoded, rep["widths"].tolist())-rep["feature_mean"])/rep["feature_scale"]
    np.testing.assert_allclose(objective.band.features(actions), phi, rtol=1e-10, atol=1e-11)
    direct = feature_band_components(phi, band_state["beta"], band_state["triangular"], band_state["critical"])
    for k, v in direct.items():
        np.testing.assert_allclose(objective.band.components(actions)[k], v, rtol=1e-9, atol=1e-7)


def optimize(output, task, *, pilot=False):
    contract, state, response_state, objective, rngs, band_state, rep, inputs = load(output, task)
    destination = output/("pilots" if pilot else "tasks")/task_name(task)
    destination.mkdir(parents=True, exist_ok=False)
    config = contract["config"]
    if band_state is not None:
        # Deterministic probes, with no additional random stream or clipping.
        verify_band(objective, inputs, rep, band_state, _read(_checked(contract["preprocessing"])),
                    np.linspace(-.13, .23, len(state["X"])))
    theta0 = constant_softmax_theta(objective.policy, state["X"].shape[1], config["initial_action"])
    objective.parts(theta0, state["X"])  # Warm JIT before timing.
    progress = naive._Progress(destination, objective, rngs)
    optimizer = manuscript._optimizer(objective, state, config, rngs, progress, steps=5 if pilot else None)
    optimizer._minimize_fn = naive._observe_minimizer(optimizer._minimize_fn, destination)
    base = {**task, "status": "running", "contract": file_record(output/"contract.json"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "optimizer_entry": "optimization.Optimization.solve / SteinDifferenceGradient", "pilot": pilot}
    write_json_atomic(destination/"summary.json", base)
    theta, trace = optimizer.solve(theta0)
    parts = objective.parts(theta, state["X"])
    import xgboost as xgb
    record = contract["responses"][task["variant"]]
    model = xgb.Booster(); model.load_model(_checked(record["native"])); model.set_param({"nthread": 4})
    native_inputs = response_state["model_inputs"].copy()
    native_inputs[:, record["model_columns"].index("U")] = parts["actions"]
    native = model.predict(xgb.DMatrix(native_inputs.astype(np.float32), feature_names=record["model_columns"]),
                           iteration_range=tuple(record["iteration_range"])).astype(float)
    for i, curve in objective.response.curves:
        native[i] = 1.-curve_churn(curve, parts["actions"][i])
    np.testing.assert_array_equal(native, parts["acceptance"])
    if band_state is not None:
        verify_band(objective, inputs, rep, band_state, _read(_checked(contract["preprocessing"])), parts["actions"])
    save_arrays_atomic(destination/"policy.npz", theta=theta, theta0=theta0, **parts, row_indices=state["row_indices"],
        theta_trace=np.asarray(trace.theta_values), objective_trace=trace.objective_values,
        gradient_norm_trace=trace.theta_grad_norms, acceptance_trace=trace.mean_acceptance_values)
    gain = parts["nominal"]-response_state["historical_profit"]
    summary = {**base, "status": "complete", "solver": optimization_trace_summary(trace),
        "seconds": time.perf_counter()-progress.started, "n": len(gain),
        "mean_profit": float(parts["nominal"].mean()), "gain_per_customer": float(gain.mean()),
        "mean_acceptance": float(native.mean()), "acceptance_floor": contract["acceptance_floor"],
        "feasible": bool(native.mean() >= contract["acceptance_floor"]),
        "artifact": file_record(destination/"policy.npz"), "independent_native_and_band_replay": "passed",
        "rng_after": {k: r.bit_generator.state for k, r in rngs.items()}}
    write_json_atomic(destination/"summary.json", summary)
    return summary


def pilot(output):
    contract = _read(output/"contract.json")
    # Verify every GPU feature implementation before the full array can run.
    for name in contract["representations"]:
        task = dict(variant="raw_xgb", phi=name, method="ols")
        c, state, _, obj, _, band, rep, inputs = load(output, task)
        verify_band(obj, inputs, rep, band, _read(_checked(c["preprocessing"])), np.linspace(-.13, .23, len(state["X"])))
    selected = [t for t in contract["tasks"] if t["phi"] == "mlp-256-256-128-16-seed-0" and t["method"] == "wls-kappa-1.5"]
    summaries = [optimize(output, t, pilot=True) for t in selected]
    max_seconds = max(s["seconds"] for s in summaries)
    if max_seconds*contract["config"]["optimizer"]["max_steps"]/5 > contract["config"]["pilot_runtime_limit_seconds"]:
        raise RuntimeError("Pilot exceeds reserved per-task runtime; bulk array remains gated.")
    write_json_atomic(output/"pilot_passed.json", {"contract": file_record(output/"contract.json"),
        "all_12_gpu_feature_checks": "passed", "five_step_solves": summaries,
        "restart": "Production restarts theta and both paired RNG streams.", "status": "passed"})


def run(args, argv, config, config_path, output):
    stage = args.manuscript_mlp_stage
    if stage == "prepare":
        return prepare(config, config_path, output)
    if _read(output/"resolved_config.json") != config:
        raise ValueError("Configuration differs from prepared contract.")
    if stage in ("report", "evaluate"):
        from scratch.plot_generali_previous_year_mlp_optimization import report
        return report(output)
    if stage == "pilot":
        return pilot(output)
    gate = _read(output/"pilot_passed.json")
    _checked(gate["contract"])
    if gate["status"] != "passed":
        raise ValueError("Pilot gate has not passed.")
    resources = config["slurm"]
    profile = replace(GPU_PROFILE, partition=resources["partition"], cpus_per_task=resources["cpus_per_task"],
                      memory=resources["mem"], time=resources["time_limit"], job_name="previous-year-phi-optimization")
    plan = LaunchPlan(name="previous-year-phi-optimization", task_count=len(tasks(config)), requires_jax=True,
        run_task=lambda i, context: optimize(output, tasks(config)[i]), runs_root=str(output/"launch"),
        default_launch="local", default_array=True, slurm_profile=profile)
    run_launch_plan(plan, args=args, argv=[str(ROOT/"scratch/plot_generali_profit_residuals.py"), *argv], cwd=ROOT)
