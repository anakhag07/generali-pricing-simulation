"""Calibration-XGB manuscript revision of the Generali diagnostic family (MATH §6)."""

from __future__ import annotations

from dataclasses import replace
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from data.dataset_metadata import REQUIRED_DATASET_COLUMNS
from experiments.launch import LaunchPlan, run_launch_plan
from experiments.policy_utils import constant_softmax_theta, optimization_trace_summary
from experiments.provenance import file_record, jsonable, save_arrays_atomic, write_json_atomic
from experiments.seeds import derive_seed
from experiments.slurm import CPU_PROFILE
from objective.policy import SoftmaxPolicy
from objective.policy_preprocessing import PolicyFeaturePreprocessor
from optimization import Optimization, SteinDifferenceGradient
from scratch.generali_heldout_ols import _PreparedResponses, _checked, _models, _read

ROOT = Path(__file__).resolve().parents[1]
# Original conference slideshow, PDF pages 27--28 (not the later band deck).
OPTIMIZED_COLOR = "#86002d"
HISTORICAL_COLOR = "#737373"
STYLE = {"font.size": 10, "axes.titlesize": 14, "axes.labelsize": 12,
         "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
         "figure.titlesize": 16, "font.weight": "normal", "axes.titleweight": "normal"}


def _select_cohort(raw, config):
    if raw.duplicated(["id", "start_date"]).any():
        raise ValueError("Policy/start-date keys must be unique.")
    held = raw.split.eq("held_out")
    overlap = held & raw.id.isin(raw.loc[raw.split.eq("train"), "id"])
    mask = held & raw[list(REQUIRED_DATASET_COLUMNS)].notna().all(axis=1)
    if config["exclude_training_ids"]:
        mask &= ~overlap
    frame = raw.loc[mask].copy()
    if len(frame) != config["expected_rows"] or not frame.split.eq("held_out").all():
        raise ValueError("Unexpected held-out cohort; training and unlabeled rows are forbidden.")
    if not np.isin(frame.is_churn, [0, 1]).all():
        raise ValueError("Observed churn must be binary.")
    return frame, raw.loc[overlap, ["id", "start_date"]].copy()


def _sensitivity_groups(derivative):
    ordered = np.argsort(np.abs(derivative), kind="stable")
    groups = np.empty(len(derivative), dtype=int)
    representatives = []
    for label, indices in enumerate(np.array_split(ordered, 3)):
        groups[indices] = label
        representatives.append(indices[len(indices)//2])
    return groups, np.array(representatives)


def _select_training_covariates(raw, feature_columns, expected_rows):
    if any(name in raw for name in ("is_churn", "Y_G_Loss", "oof_residual", "oof_acceptance_proba")):
        raise ValueError("Training-covariate input must not load observed targets or OOF outcomes.")
    if raw.duplicated(["id", "start_date"]).any():
        raise ValueError("Policy/start-date keys must be unique.")
    reserved = raw.loc[raw.split.eq("held_out"), ["id", "start_date"]].copy()
    train = raw.split.eq("train")
    overlap = train & raw.id.isin(reserved.id)
    mask = train & ~overlap & raw[[*feature_columns, "U"]].notna().all(axis=1)
    frame = raw.loc[mask].copy()
    if len(frame) != expected_rows or not frame.split.eq("train").all():
        raise ValueError("Unexpected training-covariate cohort.")
    return frame, reserved, raw.loc[overlap, ["id", "start_date"]].copy()


def _action_thresholds(model):
    # Read the native float32 split values, not a plotting or approximation grid.
    native = json.loads(model.get_booster().save_raw(raw_format="json"))
    learner = native["learner"]
    if learner["objective"]["name"] != "binary:logistic" or learner["gradient_booster"]["name"] != "gbtree":
        raise ValueError("Exact action cache requires the supplied binary logistic gbtree model.")
    column = learner["feature_names"].index("U")
    thresholds = []
    for tree in learner["gradient_booster"]["model"]["trees"]:
        thresholds.extend(value for value,index,left in zip(tree["split_conditions"],tree["split_indices"],tree["left_children"])
                          if index == column and left != -1)
    return np.unique(np.asarray(thresholds, dtype=np.float32))


class _CachedTreeResponses:
    """Exact XGB acceptance by native action-split interval; profit stays linear in price."""

    def __init__(self, thresholds, probabilities, premium, loss):
        self.thresholds, self.probabilities = thresholds, probabilities
        self.premium, self.loss = np.asarray(premium), np.asarray(loss)
        self.rows = np.arange(len(premium))
        self.calls = 0
        if probabilities.shape != (len(thresholds)+1, len(premium)):
            raise ValueError("Action cache dimensions do not match the fixed cohort.")

    def evaluate(self, actions):
        a = np.broadcast_to(np.asarray(actions, dtype=float), self.premium.shape)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite action query.")
        # XGB consumes float32 inputs and branches left only for u < threshold.
        intervals = np.searchsorted(self.thresholds, a.astype(np.float32), side="right")
        q = np.asarray(self.probabilities[intervals, self.rows], dtype=float)
        self.calls += 1
        return {"acceptance":q, "nominal":q*((1+a)*self.premium-self.loss)}


def _build_action_cache(response, destination):
    thresholds = _action_thresholds(response.artifact.model)
    queries = np.r_[np.nextafter(thresholds[0], np.float32(-np.inf)), thresholds] if len(thresholds) else np.array([0.],dtype=np.float32)
    table = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32,
                                    shape=(len(queries),len(response.premium)))
    for index, action in enumerate(queries):
        table[index] = response.evaluate(float(action))["acceptance"]
        if index % 25 == 0:
            table.flush()
            print(f"Cached exact tree interval {index+1}/{len(queries)}", flush=True)
    table.flush()
    return thresholds, table


def _prepare_training(config, config_path, output):
    if output.exists() and any(p.name != "launch" for p in output.iterdir()):
        raise FileExistsError(f"Refuse to replace existing experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    models, paths = _models(config)
    for artifact in models.values():
        # Legacy pickles lack newer sklearn constructor attributes; configure
        # native prediction threads without calling sklearn get_params().
        artifact.model.n_jobs = config["slurm"]["cpus_per_task"]
        artifact.model.get_booster().set_param({"nthread": artifact.model.n_jobs})
    acceptance = models["acceptance"]
    features = list(dict.fromkeys([*acceptance.x_feature_cols,*models["loss"].x_feature_cols]))
    columns = ["id", "start_date", "split", "U", *features]
    dataset = ROOT/config["dataset"]
    raw = pd.read_csv(dataset, sep=";", usecols=columns, low_memory=False, float_precision="round_trip")
    split_counts = raw.split.fillna("unlabeled").value_counts().to_dict()
    frame, reserved, excluded = _select_training_covariates(raw, features, config["expected_rows"])
    del raw
    frame.to_csv(output/"training_covariates.csv",index_label="source_row_index")
    reserved.to_csv(output/"reserved_calibration_ids.csv",index_label="source_row_index")
    excluded.to_csv(output/"excluded_training_ids.csv",index_label="source_row_index")
    model_frame = acceptance.model_frame(frame)
    premium = frame.X_policy_premium.to_numpy(float)
    loss = models["loss"].model.predict(models["loss"].model_frame(frame)).astype(float)
    native = _PreparedResponses(acceptance, model_frame, premium, loss)
    thresholds, table = _build_action_cache(native, output/"acceptance_intervals.npy")
    response = _CachedTreeResponses(thresholds,table,premium,loss)
    historical_actions = frame.U.to_numpy(float)
    checks = []
    validation_rng = np.random.default_rng(20261202)
    for name, actions in (("historical",historical_actions),("initial",config["initial_action"]),
            ("random_inside_and_outside",validation_rng.uniform(-.3,.5,len(frame))),
            ("at_native_splits",np.resize(thresholds,len(frame))),
            ("below_native_splits",np.resize(np.nextafter(thresholds,np.float32(-np.inf)),len(frame))),
            ("above_native_splits",np.resize(np.nextafter(thresholds,np.float32(np.inf)),len(frame)))):
        a, b = native.evaluate(actions), response.evaluate(actions)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        checks.append(name)
    historical = response.evaluate(historical_actions)
    processor = PolicyFeaturePreprocessor(standardize=True, sphere=True, pca_dim=None)
    transformed = acceptance.preprocessor.transform(frame[list(acceptance.x_feature_cols)]).to_numpy(float)
    X = processor.fit_transform(transformed)
    reference = float(np.median(historical_actions))
    h = config["elasticity"]["difference_step"]
    derivative = (response.evaluate(reference+h)["acceptance"]-response.evaluate(reference-h)["acceptance"])/(2*h)
    groups, representatives = _sensitivity_groups(derivative)
    masks = [np.ones(len(frame),dtype=bool),*[groups==i for i in range(3)]]
    grid = np.linspace(*config["action_bounds"],config["action_grid_count"])
    mean_profit, mean_acceptance = [], []
    for action in grid:
        parts = response.evaluate(action)
        mean_profit.append([parts["nominal"][mask].mean() for mask in masks])
        mean_acceptance.append([parts["acceptance"][mask].mean() for mask in masks])
    state = processor.to_state()
    save_arrays_atomic(output/"prepared.npz",row_indices=frame.index.to_numpy(),X=X,
        model_inputs=model_frame.to_numpy(float),premium=premium,loss=loss,
        historical_actions=historical_actions,historical_profit=historical["nominal"],
        historical_acceptance=historical["acceptance"],grid=grid,
        mean_profit_curves=np.array(mean_profit),mean_acceptance_curves=np.array(mean_acceptance),
        derivative=derivative,groups=groups,representatives=representatives,action_thresholds=thresholds,
        **{f"policy_{key}":value for key,value in state["arrays"].items()})
    seeds = {name:derive_seed(config["seed_root"],f"manuscript-naive:{name}")
             for name in ("objective_gradient","constraint_gradient")}
    started = time.perf_counter()
    objective = _NaiveObjective(response,X,config,float(historical["acceptance"].mean()),np.random.default_rng(seeds["constraint_gradient"]))
    theta0 = constant_softmax_theta(objective.policy,X.shape[1],config["initial_action"])
    opt = config["optimizer"]
    benchmark = Optimization(objective,X,SteinDifferenceGradient(),t_steps=1,
        n_grad_samples=opt["n_grad_samples"],sigma=opt["sigma"],perturbation_space="u",
        gradient_rng=np.random.default_rng(seeds["objective_gradient"]))
    gradient = benchmark.gradient.theta_grad(benchmark,theta0,benchmark._full_indices)
    benchmark_seconds = time.perf_counter()-started
    contract = {"config":config,"config_input":file_record(config_path),"dataset":file_record(dataset),
        "models":{k:file_record(p) for k,p in paths.items()},"rows":file_record(output/"training_covariates.csv"),
        "prepared":file_record(output/"prepared.npz"),"acceptance_cache":file_record(output/"acceptance_intervals.npy"),
        "selected_rows":len(frame),"training_rows_selected":len(frame),"heldout_rows_selected":0,"unlabeled_rows_selected":0,
        "reserved_calibration_ids":file_record(output/"reserved_calibration_ids.csv"),"reserved_calibration_rows":len(reserved),
        "excluded_training_rows":len(excluded),"split_counts":split_counts,"loaded_columns":columns,"observed_targets_loaded":[],
        "acceptance_floor":float(historical["acceptance"].mean()),
        "initial_acceptance":float(response.evaluate(config["initial_action"])["acceptance"].mean()),
        "policy_preprocessor":state["metadata"],"policy_feature_columns":list(acceptance.preprocessor.output_feature_names_),
        "model_columns":list(model_frame.columns),"sensitivity_reference_action":reference,
        "logged_actions_outside_bounds":int(np.sum((historical_actions<grid[0])|(historical_actions>grid[-1]))),
        "cache_validation":{"native_action_splits":len(thresholds),"intervals":len(thresholds)+1,
            "full_cohort_exact_equality_checks":checks,"benchmark_objective_gradient_seconds":benchmark_seconds,
            "benchmark_gradient_norm":float(np.linalg.norm(gradient)),"benchmark_rng":"Separate instances; optimizer streams start fresh"},
        "seeds":seeds,"sources":_snapshot(output),"source_root":str(ROOT),
        "source_revision":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "environment":{p:importlib.metadata.version(p) for p in ("numpy","scipy","pandas","matplotlib","xgboost","scikit-learn")},
        "interpretation":"Training covariates and logged prices only. Supplied models fixed; no targets or calibration features used. Policy feature whitening fitted on training cohort. Logged prices define cohort-specific predicted acceptance floor. Same-cohort model evaluation; cohort size is not isolated from cohort composition, floor, or numerical conditioning."}
    write_json_atomic(output/"resolved_config.json",config)
    write_json_atomic(output/"contract.json",contract)
    for name,sigma in zip(_pilot_variants(config),config["sigmas"]):
        folder=output/name;folder.mkdir()
        variant=json.loads(json.dumps(config));variant["optimizer"]["sigma"]=sigma
        write_json_atomic(folder/"resolved_config.json",variant)
        write_json_atomic(folder/"contract.json",{**contract,"config":variant,"parent_contract":file_record(output/"contract.json")})
    print(json.dumps({"rows":len(frame),"acceptance_floor":contract["acceptance_floor"],
        "cache_validation":contract["cache_validation"]}),flush=True)


class _NaiveObjective:
    """Negative mean predicted profit, with native action-space Stein Jacobians."""

    def __init__(self, response, X, config, floor, constraint_rng):
        self.response, self.X = response, X
        self.policy = SoftmaxPolicy(action_low=config["action_bounds"][0],
                                    action_high=config["action_bounds"][1])
        self.acceptance_floor = floor
        self._theta, self._parts = None, None
        opt = config["optimizer"]
        acceptance = SimpleNamespace(policy=self.policy, value=self.mean_acceptance,
            _value_batch=lambda x, u: self._query(x, u)["acceptance"])
        self.constraint_estimator = Optimization(acceptance, X, SteinDifferenceGradient(),
            t_steps=1, n_grad_samples=opt["n_grad_samples"], sigma=opt["sigma"],
            perturbation_space=opt["perturbation_space"], gradient_rng=constraint_rng)

    def _query(self, X, actions):
        if X is not self.X and not np.array_equal(X, self.X):
            raise ValueError("Require the full ordered optimization cohort.")
        # Exact trees, including Gaussian probes outside the policy interval.
        return self.response.evaluate(actions)

    def _value_batch(self, X, actions):
        return -self._query(X, actions)["nominal"]

    def parts(self, theta, X):
        if self._theta is None or not np.array_equal(theta, self._theta):
            actions = self.policy.value(theta, X)
            low, high = self.policy.action_low, self.policy.action_high
            if np.any((actions < low-1e-15) | (actions > high+1e-15)):
                raise ValueError("Policy actions escaped their bounds.")
            # Remove endpoint roundoff only; Gaussian gradient probes stay unclipped.
            actions = np.clip(actions, low, high)
            self._parts = {**self._query(X, actions), "actions": actions}
            self._theta = np.array(theta, copy=True)
        elif X is not self.X and not np.array_equal(X, self.X):
            raise ValueError("Require the full ordered optimization cohort.")
        return self._parts

    def value(self, theta, X):
        return -float(self.parts(theta, X)["nominal"].mean())

    def mean_acceptance(self, theta, X):
        return float(self.parts(theta, X)["acceptance"].mean())

    def mean_acceptance_grad(self, theta, X):
        if X is not self.X and not np.array_equal(X, self.X):
            raise ValueError("Require the full ordered optimization cohort.")
        estimator = self.constraint_estimator
        return estimator.gradient.theta_grad(estimator, np.asarray(theta), estimator._full_indices)

    def _step_metrics(self, theta, X):
        self.record_theta = np.array(theta, copy=True)
        return {"mean_acceptance": self.mean_acceptance(theta, X)}


def _snapshot(output):
    paths = [*sorted((ROOT/"src").rglob("*.py")), ROOT/"MATH.md",
             *[ROOT/"scratch"/name for name in ("generali_naive_optimization.py",
                "generali_heldout_ols.py", "generali_wild_policy.py", "plot_generali_profit_residuals.py")]]
    records = []
    for path in paths:
        destination = output/"sources"/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        records.append({"source": file_record(path), "snapshot": file_record(destination)})
    return records


def _prepare(config, config_path, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refuse to replace existing experiment: {output}")
    output.mkdir(parents=True, exist_ok=True)
    dataset = ROOT/config["dataset"]
    raw = pd.read_csv(dataset, sep=";", low_memory=False, float_precision="round_trip")
    frame, overlap = _select_cohort(raw, config)
    split_counts = raw.split.fillna("unlabeled").value_counts().to_dict()
    del raw
    frame.to_csv(output/"heldout_rows.csv", index_label="source_row_index")
    overlap.to_csv(output/"cross_split_policy_ids.csv", index_label="source_row_index")
    models, paths = _models(config)
    acceptance = models["acceptance"]
    model_frame = acceptance.model_frame(frame)
    premium = frame.X_policy_premium.to_numpy(float)
    loss = np.asarray(models["loss"].model.predict(models["loss"].model_frame(frame)), dtype=float)
    response = _PreparedResponses(acceptance, model_frame, premium, loss)
    historical_actions = frame.U.to_numpy(float)
    historical = response.evaluate(historical_actions)
    direct = acceptance.model.predict_proba(model_frame)[:, 1].astype(float)
    np.testing.assert_array_equal(historical["acceptance"], direct)
    observed_acceptance = 1-frame.is_churn.to_numpy(float)
    observed = observed_acceptance*((1+historical_actions)*premium-frame.Y_G_Loss.to_numpy(float))
    premium_error = float(np.max(np.abs((1+historical_actions)*premium-frame.X_upcoming_premium)))
    artifact_features = acceptance.preprocessor.transform(frame[list(acceptance.x_feature_cols)]).to_numpy(float)
    processor = PolicyFeaturePreprocessor(standardize=True, sphere=True, pca_dim=None)
    X = processor.fit_transform(artifact_features)
    reference = float(np.median(historical_actions))
    h = config["elasticity"]["difference_step"]
    derivative = (response.evaluate(reference+h)["acceptance"]-response.evaluate(reference-h)["acceptance"])/(2*h)
    groups, representatives = _sensitivity_groups(derivative)
    grid = np.linspace(*config["action_bounds"], config["action_grid_count"])
    # Store every individual curve; reports do not evaluate or refit models.
    profit, probability = [], []
    for j, action in enumerate(grid):
        parts = response.evaluate(action)
        profit.append(parts["nominal"])
        probability.append(parts["acceptance"])
        if j % 100 == 0:
            print(f"Prepared exact model curves: {j+1}/{len(grid)}", flush=True)
    state = processor.to_state()
    save_arrays_atomic(output/"prepared.npz", row_indices=frame.index.to_numpy(), X=X,
        model_inputs=model_frame.to_numpy(float), premium=premium, loss=loss,
        historical_actions=historical_actions, historical_profit=historical["nominal"],
        historical_acceptance=direct, observed_profit=observed, observed_acceptance=observed_acceptance,
        grid=grid, profit_curves=np.array(profit), acceptance_curves=np.array(probability),
        derivative=derivative, groups=groups, representatives=representatives,
        **{f"policy_{key}": value for key, value in state["arrays"].items()})
    write_json_atomic(output/"resolved_config.json", config)
    floor = float(direct.mean()) if config["acceptance_constraint"] == "historical_model_mean" else None
    contract = {"config": config, "config_input": file_record(config_path),
        "dataset": file_record(dataset), "models": {k: file_record(p) for k,p in paths.items()},
        "rows": file_record(output/"heldout_rows.csv"), "prepared": file_record(output/"prepared.npz"),
        "split_counts": split_counts, "selected_rows": len(frame), "cross_split_ids": len(overlap),
        "training_rows_selected": 0, "unlabeled_rows_selected": 0,
        "acceptance_floor": floor, "initial_acceptance": float(response.evaluate(config["initial_action"])["acceptance"].mean()),
        "logged_actions_outside_bounds": int(np.sum((historical_actions < grid[0]) | (historical_actions > grid[-1]))),
        "historical_premium_identity_max_error": premium_error,
        "sensitivity_reference_action": reference, "policy_preprocessor": state["metadata"],
        "policy_feature_columns": list(acceptance.preprocessor.output_feature_names_),
        "model_columns": list(model_frame.columns),
        "seeds": {name: derive_seed(config["seed_root"], f"manuscript-naive:{name}")
                  for name in ("objective_gradient", "constraint_gradient")},
        "sources": _snapshot(output), "source_root": str(ROOT),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "environment": {p: importlib.metadata.version(p) for p in
            ("numpy", "scipy", "pandas", "matplotlib", "xgboost", "scikit-learn")},
        "interpretation": "Supplied fixed models; held_out label verified, original training lineage remains unverified. Policy fitted and evaluated on same cohort. Historical observations are not counterfactuals. No bands or global optimum certificate."}
    write_json_atomic(output/"contract.json", contract)
    print(f"Prepared {len(frame)} held-out contexts; acceptance floor={floor}", flush=True)


def _load_state(output, config, *, numerical=False):
    contract = _read(output/"contract.json")
    if contract["config"] != config:
        raise ValueError("Configuration differs from immutable prepared contract.")
    _checked(contract["rows"])
    for record in contract["sources"]:
        _checked(record["snapshot"])
        if numerical:
            _checked(record["source"])
    with np.load(_checked(contract["prepared"]), allow_pickle=False) as saved:
        return contract, dict(saved)


class _Progress:
    def __init__(self, output, objective, rngs):
        self.output, self.objective, self.rngs = output, objective, rngs
        self.started = time.perf_counter()

    def log_step(self, method, step, mean_u, value, gradient_norm, **metrics):
        entry = {"step": step, "theta": self.objective.record_theta,
                 "mean_action": mean_u, "objective": value, "gradient_norm": gradient_norm,
                 "seconds": time.perf_counter()-self.started, **metrics,
                 "rngs": {k:r.bit_generator.state for k,r in self.rngs.items()}}
        with (self.output/"trace.jsonl").open("a") as stream:
            stream.write(json.dumps(jsonable(entry), allow_nan=False)+"\n")
        if step <= 5 or step % 10 == 0:
            print(f"Stein step {step}: profit={-value:.6f}, acceptance={metrics['mean_acceptance']:.9f}", flush=True)


def _optimize(config, output):
    contract, state = _load_state(output, config, numerical=True)
    destination = output/"optimization"
    if destination.exists():
        raise FileExistsError("A run already exists; archive interrupted work before restarting.")
    destination.mkdir()
    models, _ = _models(config, contract["models"])
    if "acceptance_cache" in contract:
        response = _CachedTreeResponses(state["action_thresholds"],
            np.load(_checked(contract["acceptance_cache"]),mmap_mode="r"),state["premium"],state["loss"])
    else:
        response = _PreparedResponses(models["acceptance"], pd.DataFrame(state["model_inputs"],
            columns=contract["model_columns"]), state["premium"], state["loss"])
    rngs = {k:np.random.default_rng(v) for k,v in contract["seeds"].items()}
    objective = _NaiveObjective(response, state["X"], config, contract["acceptance_floor"], rngs["constraint_gradient"])
    theta0 = constant_softmax_theta(objective.policy, state["X"].shape[1], config["initial_action"])
    opt = config["optimizer"]
    progress = _Progress(destination, objective, rngs)
    optimizer = Optimization(objective, state["X"], SteinDifferenceGradient(),
        algorithm=opt["algorithm"], t_steps=opt["max_steps"], n_grad_samples=opt["n_grad_samples"],
        sigma=opt["sigma"], perturbation_space=opt["perturbation_space"],
        grad_norm_tol=opt["grad_norm_tol"], initial_constr_penalty=opt["initial_constr_penalty"],
        gradient_rng=rngs["objective_gradient"], step_reporter=progress)
    if config.get("record_solver_state", False):
        optimizer._minimize_fn = _observe_minimizer(optimizer._minimize_fn, destination)
    base = {"status": "running", "pid": os.getpid(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "contract": file_record(output/"contract.json"),
            "optimizer_entry": "optimization.Optimization.solve / SteinDifferenceGradient",
            "rng_before": {k:r.bit_generator.state for k,r in rngs.items()}}
    write_json_atomic(destination/"summary.json", base)
    theta, trace = optimizer.solve(theta0)
    parts = objective.parts(theta, state["X"])
    # Independently replay the saved artifact API, bypassing the prepared evaluator.
    check = pd.DataFrame(state["model_inputs"], columns=contract["model_columns"])
    check["U"] = parts["actions"]
    independent = models["acceptance"].model.predict_proba(check)[:,1].astype(float)
    np.testing.assert_array_equal(independent, parts["acceptance"])
    np.testing.assert_allclose(parts["nominal"], independent*((1+parts["actions"])*state["premium"]-state["loss"]), atol=0, rtol=0)
    assert np.all(parts["actions"] >= config["action_bounds"][0]) and np.all(parts["actions"] <= config["action_bounds"][1])
    save_arrays_atomic(destination/"policy.npz", theta=theta, theta0=theta0, **parts,
        row_indices=state["row_indices"], theta_trace=np.array(trace.theta_values),
        objective_trace=trace.objective_values, gradient_norm_trace=trace.theta_grad_norms,
        acceptance_trace=trace.mean_acceptance_values)
    floor = contract["acceptance_floor"]
    result = {**base, "status": "complete", "solver": optimization_trace_summary(trace),
        "mean_profit": float(parts["nominal"].mean()), "mean_acceptance": float(independent.mean()),
        "feasible": floor is None or independent.mean() >= floor,
        "exact_constraint_violation": 0. if floor is None else max(0., floor-independent.mean()),
        "mean_action": float(parts["actions"].mean()), "seconds": time.perf_counter()-progress.started,
        "model_query_calls": response.calls, "artifact": file_record(destination/"policy.npz"),
        "response_evaluator":"exact native tree-interval cache" if "acceptance_cache" in contract else "native XGB predict_proba",
        "trace": file_record(destination/"trace.jsonl"),
        "rng_after": {k:r.bit_generator.state for k,r in rngs.items()}}
    write_json_atomic(destination/"summary.json", result)
    print(json.dumps(jsonable(result["solver"])), flush=True)
    return result


def _observe_minimizer(minimize, destination):
    # Observe the repository's configured solver; preserve all callbacks and RNG use.
    fields = ("nit", "fun", "optimality", "constr_violation", "tr_radius",
              "constr_penalty", "barrier_parameter", "barrier_tolerance", "nfev", "njev")

    def observed(fun, **kwargs):
        callback = kwargs["callback"]
        write_json_atomic(destination/"solver_options.json", {
            "explicit_options": kwargs["options"],
            "inherited_scipy_defaults": {"xtol": 1e-8, "barrier_tol": 1e-8},
            "observation": "Callback state only; no additional model or gradient queries."})

        def record(theta, state=None):
            entry = {name: getattr(state, name, None) for name in fields}
            with (destination/"solver_trace.jsonl").open("a") as stream:
                stream.write(json.dumps(jsonable(entry), allow_nan=False)+"\n")
            return callback(theta, state)

        kwargs["callback"] = record
        result = minimize(fun, **kwargs)
        write_json_atomic(destination/"solver_final.json", {
            **{name: getattr(result, name, None) for name in fields},
            "status": result.status, "success": result.success, "message": result.message})
        return result

    return observed


def _pilot_variants(config):
    return [f"sigma-{sigma:g}" for sigma in config["sigmas"]]


def _prepare_pilot(config, config_path, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refuse to replace existing pilot: {output}")
    parent = Path(config["baseline"]).resolve()
    original = _read(parent/"contract.json")
    _load_state(parent, original["config"])
    summary = _read(parent/"optimization/summary.json")
    if summary["status"] != "complete":
        raise ValueError("Pilot baseline must be a completed saved repository run.")
    _checked(summary["artifact"])
    _checked(summary["trace"])
    if len(set(config["sigmas"])) != len(config["sigmas"]) or any(s <= 0 for s in config["sigmas"]):
        raise ValueError("Require distinct positive perturbation scales.")
    output.mkdir(parents=True, exist_ok=True)
    sources = _snapshot(output)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    parent_record = file_record(parent/"contract.json")
    for name, sigma in zip(_pilot_variants(config), config["sigmas"]):
        variant = output/name
        variant.mkdir()
        resolved = json.loads(json.dumps(original["config"]))
        resolved["revision"] = f"manuscript-stein-pilot-{name}"
        resolved["optimizer"].update(sigma=sigma, max_steps=config["max_steps"])
        resolved["record_solver_state"] = True
        contract = {**original, "config": resolved, "config_input": file_record(config_path),
            "parent_contract": parent_record, "sources": sources, "source_root": str(ROOT),
            "source_revision": revision,
            "pilot_changes": "Only sigma and iteration cap change numerically; callback observes solver state. Exact original prepared cohort, features, models, floor, initialization and RNG streams reused."}
        write_json_atomic(variant/"resolved_config.json", resolved)
        write_json_atomic(variant/"contract.json", contract)
    write_json_atomic(output/"resolved_config.json", config)
    write_json_atomic(output/"contract.json", {"config": config, "sources": sources,
        "parent_contract": parent_record, "baseline_summary": file_record(parent/"optimization/summary.json"),
        "source_revision": revision,
        "pairing": "Same RNG streams by gradient-call sequence; adaptive solver paths can consume draws at different iterations."})
    print(f"Prepared {len(config['sigmas'])} pilot runs using the exact saved cohort.", flush=True)


def _report_pilot(config, output):
    contract = _read(output/"contract.json")
    if contract["config"] != config:
        raise ValueError("Pilot manifest differs from its immutable contract.")
    training = config.get("cohort") == "training_covariates"
    cases = [(name, output/name) for name in _pilot_variants(config)]
    if not training:
        _checked(contract["parent_contract"])
        baseline = Path(config["baseline"])
        _checked(contract["baseline_summary"])
        cases.insert(0,("Baseline",baseline))
    rows, inputs = [], [file_record(output/"contract.json")]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        for index, (name, folder) in enumerate(cases):
            run_contract = _read(folder/"contract.json")
            summary_path = folder/"optimization/summary.json"
            summary = _read(summary_path)
            if summary["status"] != "complete":
                raise ValueError(f"Incomplete pilot run: {folder}")
            _checked(summary["artifact"])
            trace_path = _checked(summary["trace"])
            # Python's JSON parser preserves the saved 128-bit RNG state integers.
            trace = pd.DataFrame([json.loads(line) for line in trace_path.read_text().splitlines()])
            sigma = run_contract["config"]["optimizer"]["sigma"]
            solver = summary["solver"]
            label = f"σ = {sigma:g}" + (" (baseline)" if index == 0 and not training else "")
            color = f"C{index}"
            floor = run_contract["acceptance_floor"]
            axes[0,0].plot(trace.step, -trace.objective, label=label, color=color)
            axes[0,1].plot(trace.step, 100*(trace.mean_acceptance-floor), color=color)
            row = {"sigma": sigma, "max_steps":run_contract["config"]["optimizer"]["max_steps"],
                **{key:summary[key] for key in ("mean_profit", "mean_acceptance", "feasible", "exact_constraint_violation", "seconds")},
                **solver, "acceptance_slack":summary["mean_acceptance"]-floor}
            inputs.extend([file_record(folder/"contract.json"), file_record(summary_path), summary["artifact"], summary["trace"]])
            if index or training:
                diagnostic = folder/"optimization/solver_trace.jsonl"
                final = _read(folder/"optimization/solver_final.json")
                diagnostics = pd.read_json(diagnostic, lines=True)
                axes[1,0].semilogy(diagnostics.nit, diagnostics.tr_radius, color=color)
                axes[1,1].semilogy(diagnostics.nit, diagnostics.optimality, color=color)
                row.update(final_tr_radius=final["tr_radius"], final_barrier_parameter=final["barrier_parameter"])
                inputs.extend(file_record(p) for p in (diagnostic, folder/"optimization/solver_final.json", folder/"optimization/solver_options.json"))
            else:
                axes[1,1].plot(solver["steps"], solver["optimality"], "o", color=color)
            with np.load(summary["artifact"]["path"]) as saved:
                row["fraction_actions_at_least_019"] = float(np.mean(saved["actions"] >= .19))
            rows.append(row)
        axes[0,0].set(ylabel="Mean predicted profit (€)", title="Predicted profit")
        axes[0,0].legend()
        axes[0,1].axhline(0, color="gray", linestyle="--")
        axes[0,1].set(ylabel="Acceptance above floor (percentage points)", title="Constraint feasibility")
        axes[1,0].axhline(1e-8, color="gray", linestyle="--", label="xtol = 10⁻⁸")
        axes[1,0].set(ylabel="Trust-region radius", title="Step-size termination")
        axes[1,0].legend()
        axes[1,1].axhline(1e-6, color="gray", linestyle="--", label="gtol = 10⁻⁶")
        axes[1,1].set(ylabel="Lagrangian gradient infinity norm", title="Constrained optimality")
        axes[1,1].legend()
        for ax in axes.flat:
            ax.set_xlabel("Solver iteration")
        figure = output/"stein_perturbation_convergence.pdf"
        fig.savefig(figure, format="pdf")
        plt.close(fig)
    table = output/"comparison.csv"
    pd.DataFrame(rows).to_csv(table, index=False)
    write_json_atomic(output/"summary.json", {"runs": rows,
        "interpretation": "Single seed comparison, same optimization cohort used to fit and evaluate. xtol is trust-region contraction, not gradient convergence. Historical held-out baseline, when included, has only final optimality and no radius history. No global optimality claim."})
    write_json_atomic(output/"report_provenance.json", {"inputs": inputs,
        "report_source":file_record(Path(__file__)),
        "outputs":[file_record(p) for p in (figure, table, output/"summary.json")]})
    print(pd.DataFrame(rows)[["sigma", "steps", "message", "mean_profit", "feasible", "optimality"]].to_string(index=False), flush=True)


def _report_pilot_distributions(config, output, *, by_elasticity=False):
    from itertools import combinations
    from scipy.stats import wasserstein_distance

    pilot = _read(output/"contract.json")
    if pilot["config"] != config:
        raise ValueError("Pilot configuration differs from its saved contract.")
    training = config.get("cohort") == "training_covariates"
    baseline = output if training else Path(config["baseline"])
    parent = pilot if training else _read(_checked(pilot["parent_contract"]))
    _, state = _load_state(baseline, parent["config"])
    destination = output/("elasticity-distributions" if by_elasticity else "policy-distributions")
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Archive the existing distribution report before replacing it.")
    destination.mkdir(exist_ok=True)
    edges = np.linspace(*parent["config"]["action_bounds"],
        round(np.diff(parent["config"]["action_bounds"])[0]/parent["config"]["histogram_bin_width"])+1)
    masks = ([(name, state["groups"] == i) for i,name in enumerate(("Low", "Medium", "High"))]
             if by_elasticity else [(None, np.ones(len(state["row_indices"]), dtype=bool))])
    cases, inputs, statistics, histograms = [], [file_record(output/"contract.json"), parent["prepared"]], [], []
    folders = [output/name for name in _pilot_variants(config)]
    for folder in folders if training else [baseline,*folders]:
        summary_path = folder/"optimization/summary.json"
        summary = _read(summary_path)
        contract = _read(_checked(summary["contract"]))
        if summary["status"] != "complete" or contract["prepared"] != parent["prepared"]:
            raise ValueError("Require completed runs on the identical saved cohort.")
        with np.load(_checked(summary["artifact"]), allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["row_indices"], state["row_indices"])
            actions = saved["actions"].copy()
        sigma = contract["config"]["optimizer"]["sigma"]
        label = f"σ = {sigma:g}" + (" (baseline)" if folder == baseline else "")
        cases.append((sigma, label, actions))
        for group, mask in masks:
            group_field = {"elasticity_group":group} if group else {}
            selected = actions[mask]
            quantiles = np.quantile(selected, [.05, .5, .95])
            statistics.append({**group_field,"sigma":sigma, "contexts":len(selected), "mean":float(selected.mean()),
                "std":float(selected.std()), "minimum":float(selected.min()), "p05":quantiles[0],
                "median":quantiles[1], "p95":quantiles[2], "maximum":float(selected.max()),
                "fraction_at_least_019":float(np.mean(selected >= .19))})
            histograms.extend({**group_field,"sigma":sigma, "bin_left":left, "bin_right":right,
                "optimized_density":density, "historical_density":historical}
                for left,right,density,historical in zip(edges[:-1],edges[1:],
                    _density(selected,edges),_density(state["historical_actions"][mask],edges)))
        inputs.extend([file_record(summary_path), summary["contract"], summary["artifact"]])
    figures = []
    with plt.rc_context(STYLE):
        for overlay in (False, True):
            fig, axes = plt.subplots(len(masks), len(cases), figsize=(14 if training else 18,11.5 if by_elasticity else 4.5),
                                     sharex=True, sharey=True, squeeze=False, constrained_layout=True)
            for row, (group, mask) in zip(axes, masks):
                for ax, (_, label, actions) in zip(row, cases):
                    _action_histogram(ax, edges, actions[mask], state["historical_actions"][mask] if overlay else None)
                    title = f"{group} elasticity (n = {mask.sum():,})\n{label}" if group else label
                    _axis(ax, "Density", title)
                    ax.set_xlim(edges[0],edges[-1])
                    ax.legend()
            prefix = "elasticity_policy_distributions" if by_elasticity else "policy_distributions"
            path = destination/f"{prefix}{'_vs_historical' if overlay else ''}.pdf"
            fig.savefig(path, format="pdf")
            plt.close(fig)
            figures.append(path)
    comparisons = []
    for (sigma_a, _, a), (sigma_b, _, b) in combinations(cases, 2):
        for group, mask in masks:
            x, y = a[mask], b[mask]
            counts_a = np.histogram(x,edges)[0]/len(x)
            counts_b = np.histogram(y,edges)[0]/len(y)
            comparisons.append({**({"elasticity_group":group} if group else {}),"sigma_a":sigma_a, "sigma_b":sigma_b,
                "histogram_total_variation":float(.5*np.abs(counts_a-counts_b).sum()),
                "wasserstein_distance_percentage_points":float(100*wasserstein_distance(x,y)),
                "paired_mean_absolute_difference_percentage_points":float(100*np.mean(np.abs(x-y))),
                "paired_correlation":float(np.corrcoef(x,y)[0,1])})
    for name, rows in (("distribution_statistics",statistics),("histogram_coordinates",histograms),
                       ("distribution_comparisons",comparisons)):
        pd.DataFrame(rows).to_csv(destination/f"{name}.csv", index=False)
    shutil.copy2(Path(__file__), destination/"generali_naive_optimization.py")
    write_json_atomic(destination/"provenance.json", {"inputs":inputs,
        "report_source":file_record(destination/"generali_naive_optimization.py"),
        "outputs":[file_record(p) for p in [*figures,*sorted(destination.glob("*.csv"))]],
        "histogram_bin_width":parent["config"]["histogram_bin_width"],
        "elasticity_grouping":({"source":"Exact baseline prepared.npz groups; fixed across all policies",
            "definition":"Tertiles of absolute finite-difference acceptance sensitivity at the median logged action",
            "reference_action":parent["sensitivity_reference_action"],
            "difference_step":parent["config"]["elasticity"]["difference_step"],
            "group_counts":{group:int(mask.sum()) for group,mask in masks}} if by_elasticity else None),
        "interpretation":f"Exact saved repository policies; no fitting or optimization. Same {len(state['row_indices'])} selected contexts, one-percentage-point bins, shared axes. Historical tails retained in density denominator. Histogram total variation depends on binning; Wasserstein distance compares marginal distributions; paired differences compare the same customers."})
    print(pd.DataFrame(statistics).to_string(index=False), flush=True)
    print(pd.DataFrame(comparisons).to_string(index=False), flush=True)


def _report_training(config, output):
    _report_pilot(config,output)
    _report_pilot_distributions(config,output)
    _report_pilot_distributions(config,output,by_elasticity=True)
    contract,state=_load_state(output,config)
    cases=[]
    for name in _pilot_variants(config):
        summary=_read(output/name/"optimization/summary.json")
        with np.load(_checked(summary["artifact"])) as saved:
            cases.append((_read(output/name/"resolved_config.json")["optimizer"]["sigma"],dict(saved)))
    figures=output/"figures";figures.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        for grouped in (False,True):
            masks=([(name,state["groups"]==i,i+1) for i,name in enumerate(("Low","Medium","High"))]
                   if grouped else [("All",np.ones(len(state["X"]),dtype=bool),0)])
            fig,axes=plt.subplots(len(masks),len(cases),figsize=(14,11 if grouped else 4.5),
                                  squeeze=False,sharex=True,constrained_layout=True)
            for row,(group,mask,column) in zip(axes,masks):
                for ax,(sigma,saved) in zip(row,cases):
                    ax.plot(state["grid"],state["mean_profit_curves"][:,column],label="Common-price prediction")
                    ax.axhline(saved["nominal"][mask].mean(),color=OPTIMIZED_COLOR,linestyle="--",label="Optimized policy mean")
                    ax.axhline(state["historical_profit"][mask].mean(),color=HISTORICAL_COLOR,linestyle=":",label="Historical policy mean")
                    _axis(ax,"Mean predicted profit (€)",f"{group+' elasticity · ' if grouped else ''}σ = {sigma:g}")
                    ax.legend()
            path=figures/("elasticity_mean_profit_vs_historical.pdf" if grouped else "context_average_vs_historical.pdf")
            fig.savefig(path,format="pdf");plt.close(fig)
    source=output/"reporting_source";source.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__),source/Path(__file__).name)
    write_json_atomic(output/"training_report_provenance.json",{
        "contract":file_record(output/"contract.json"),"prepared":contract["prepared"],
        "report_source":file_record(source/Path(__file__).name),
        "outputs":[file_record(p) for p in sorted(figures.glob("*.pdf"))],
        "interpretation":"Model-based training-cohort comparisons. No observed outcomes or calibration rows evaluated. Common-price curves render predictions, never select optima."})


def _density(values, edges):
    return np.histogram(values, edges)[0]/(len(values)*np.diff(edges))


def _axis(ax, ylabel, title=None):
    ax.set(xlabel="Price change", ylabel=ylabel)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if title:
        ax.set_title(title)


def _action_histogram(ax, edges, optimized, historical=None):
    if historical is not None:
        ax.bar(edges[:-1], _density(historical, edges), width=np.diff(edges), align="edge",
               color=HISTORICAL_COLOR, alpha=.55, edgecolor="white", linewidth=.4, label="Historical")
    ax.bar(edges[:-1], _density(optimized, edges), width=np.diff(edges), align="edge",
           color=OPTIMIZED_COLOR, alpha=.68 if historical is not None else .75,
           edgecolor="white", linewidth=.4, label="Optimized")


def _report(config, output):
    contract, state = _load_state(output, config)
    result = _read(output/"optimization/summary.json")
    if result["status"] != "complete":
        raise ValueError("Optimization is incomplete.")
    with np.load(_checked(result["artifact"]), allow_pickle=False) as saved:
        policy = dict(saved)
    np.testing.assert_array_equal(state["row_indices"], policy["row_indices"])
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    grid, groups = state["grid"], state["groups"]
    bounds = config["action_bounds"]
    edges = np.linspace(*bounds, round((bounds[1]-bounds[0])/config["histogram_bin_width"])+1)
    masks = {"All":np.ones(len(groups), dtype=bool), **{name:groups==i for i,name in enumerate(("Low", "Medium", "High"))}}
    metrics, curve_rows, density_rows = [], [], []
    for group, mask in masks.items():
        for name, actions, profit, acceptance in (
            ("Optimized", policy["actions"], policy["nominal"], policy["acceptance"]),
            ("Historical model", state["historical_actions"], state["historical_profit"], state["historical_acceptance"]),
            ("Historical observed", state["historical_actions"], state["observed_profit"], state["observed_acceptance"])):
            metrics.append({"group":group, "policy":name, "n":int(mask.sum()),
                "mean_action":float(actions[mask].mean()), "mean_profit":float(profit[mask].mean()),
                "mean_acceptance":float(acceptance[mask].mean()),
                "actions_outside_display":int(np.sum((actions[mask]<bounds[0]) | (actions[mask]>bounds[1])))})
        for j,u in enumerate(grid):
            curve_rows.append({"group":group, "action":u, "mean_profit":state["profit_curves"][j,mask].mean(),
                               "mean_acceptance":state["acceptance_curves"][j,mask].mean()})
        for name, actions in (("Optimized",policy["actions"]), ("Historical",state["historical_actions"])):
            density = _density(actions[mask], edges)
            for j,value in enumerate(density):
                density_rows.append({"group":group,"policy":name,"left":edges[j],"right":edges[j+1],"density":value})
    pd.DataFrame(metrics).to_csv(output/"policy_metrics.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(output/"context_average_curves.csv", index=False)
    pd.DataFrame(density_rows).to_csv(output/"action_histograms.csv", index=False)
    pd.DataFrame({"source_row_index":state["row_indices"], "sensitivity":state["derivative"],
                  "elasticity_group":np.array(["Low","Medium","High"])[groups],
                  "historical_action":state["historical_actions"], "optimized_action":policy["actions"],
                  "historical_model_profit":state["historical_profit"], "historical_observed_profit":state["observed_profit"],
                  "optimized_model_profit":policy["nominal"]}).to_csv(output/"customer_results.csv",index=False)
    with plt.rc_context(STYLE):
        for historical in (False, True):
            suffix = "vs_historical" if historical else "optimized"
            for grouped in (False, True):
                selected = list(masks.items())[1:] if grouped else [("All", masks["All"])]
                if grouped:
                    fig, axes = plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
                    panels = list(zip(axes[0], axes[1]))
                else:
                    fig, axes = plt.subplots(1,2,figsize=(14,4.5),constrained_layout=True)
                    panels = [tuple(axes)]
                for col,(name,mask) in enumerate(selected):
                    ax, hist = panels[col]
                    ax.plot(grid, state["profit_curves"][:,mask].mean(axis=1), label="Common-price prediction")
                    ax.axhline(policy["nominal"][mask].mean(), color=OPTIMIZED_COLOR, linestyle="--", label="Optimized policy mean")
                    _action_histogram(hist,edges,policy["actions"][mask],
                        state["historical_actions"][mask] if historical else None)
                    if historical:
                        ax.axhline(state["historical_profit"][mask].mean(),color=HISTORICAL_COLOR,linestyle=":",label="Historical policy mean (model)")
                        ax.axhline(state["observed_profit"][mask].mean(),color=HISTORICAL_COLOR,linestyle="-.",label="Historical mean (observed)")
                    title = f"{name} elasticity" if grouped else "Context-averaged profit"
                    _axis(ax,"Mean predicted profit (€)",title)
                    if historical:
                        ax.set_ylabel("Mean profit (€)")
                    _axis(hist,"Density",f"Price changes (n = {mask.sum():,})")
                    for panel in (ax,hist):
                        panel.set_xlim(bounds)
                        panel.legend()
                filename = f"{'elasticity_groups' if grouped else 'context_average'}_{suffix}.pdf"
                fig.savefig(figures/filename,format="pdf")
                plt.close(fig)
            # Preserve the earlier median-sensitivity individual-customer view.
            fig, axes = plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True)
            for ax,name,i in zip(axes,("Low","Medium","High"),state["representatives"]):
                # Raw-tree jumps may fall between display grid points. Include the
                # exact saved queries at both prices; sorting only draws the curve.
                display_actions = np.r_[grid, policy["actions"][i], state["historical_actions"][i]]
                display_profit = np.r_[state["profit_curves"][:,i], policy["nominal"][i], state["historical_profit"][i]]
                order = np.argsort(display_actions, kind="stable")
                ax.plot(display_actions[order],display_profit[order],label="Predicted profit")
                ax.scatter(policy["actions"][i],policy["nominal"][i],color=OPTIMIZED_COLOR,label="Optimized price",zorder=5)
                if historical:
                    ax.scatter(state["historical_actions"][i],state["historical_profit"][i],facecolors="none",edgecolors=HISTORICAL_COLOR,marker="s",label="Historical price (model)",zorder=4)
                    ax.scatter(state["historical_actions"][i],state["observed_profit"][i],color=HISTORICAL_COLOR,marker="D",label="Historical observation",zorder=3)
                _axis(ax,"Profit (€)",f"{name} elasticity")
                ax.set_xlim(bounds)
                ax.legend()
            fig.savefig(figures/f"representative_customers_{suffix}.pdf",format="pdf")
            plt.close(fig)
        # Actual logged-action sanity check: full cohort, no clipped actions.
        bins = np.unique(np.quantile(state["historical_actions"],np.linspace(0,1,11)))
        indices = np.clip(np.searchsorted(bins,state["historical_actions"],side="right")-1,0,len(bins)-2)
        sanity = []
        for j in range(len(bins)-1):
            mask = indices==j
            if mask.any():
                sanity.append({"n":int(mask.sum()),"mean_action":state["historical_actions"][mask].mean(),
                    **{k:state[k][mask].mean() for k in ("historical_profit","observed_profit","historical_acceptance","observed_acceptance")}})
        sanity = pd.DataFrame(sanity)
        sanity.to_csv(output/"historical_sanity_check.csv",index=False)
        fig, axes = plt.subplots(1,2,figsize=(14,4.5),constrained_layout=True)
        for ax,kind,ylabel in zip(axes,("profit","acceptance"),("Mean profit (€)","Mean acceptance")):
            for prefix,label in (("historical","Model at logged prices"),("observed","Observed at logged prices")):
                ax.plot(sanity.mean_action,sanity[f"{prefix}_{kind}"],marker="o",label=label,
                        color=HISTORICAL_COLOR if prefix=="observed" else "C0")
            _axis(ax,ylabel,"Historical profit" if kind=="profit" else "Historical acceptance")
            ax.set_xlabel("Mean logged price change in bin")
            ax.legend()
        fig.savefig(figures/"historical_policy_sanity_check.pdf",format="pdf")
        plt.close(fig)
    write_json_atomic(output/"summary.json", {"selected_rows":len(groups),"optimizer":result,
        "metrics":metrics,"sensitivity_reference_action":contract["sensitivity_reference_action"],
        "sensitivity_step":config["elasticity"]["difference_step"],
        "representative_source_rows":state["row_indices"][state["representatives"]],
        "positive_sensitivity_rows":int(np.sum(state["derivative"]>0)),
        "new_optimization_in_report":False,"new_model_evaluation_in_report":False})
    write_json_atomic(output/"report_provenance.json", {"contract":file_record(output/"contract.json"),
        "policy":result["artifact"],"report_source":file_record(Path(__file__)),
        "presentation":{"reference":"Generali_MIT_Conference_Slides (9) (1).pdf, PDF pages 27--28",
            "optimized_color":OPTIMIZED_COLOR,"historical_color":HISTORICAL_COLOR,
            "histogram_alpha":{"historical":.55,"optimized_overlay":.68,"optimized_only":.75},
            "layout":"Landscape; context-average profit and action histogram side by side"},
        "outputs":[file_record(p) for p in [*sorted(figures.glob("*.pdf")),*sorted(output.glob("*.csv")),output/"summary.json"]]})
    print(f"Saved seven vector PDFs to {figures}",flush=True)


def run_naive_study(args, argv):
    """Prepare, optimize, or replay the manuscript revision through the shared launcher."""
    config_path, output = args.naive_optimization.resolve(), args.output_dir.resolve()
    config = _read(config_path)
    if config.get("cohort") == "training_covariates":
        if args.naive_stage == "report":
            _report_training(config,output)
            return
        if args.naive_stage not in ("prepare","optimize"):
            raise ValueError("Training-covariate setup uses prepare, optimize, or report stages.")
        resources=config["slurm"]
        prepare=args.naive_stage == "prepare"
        profile=replace(CPU_PROFILE,cpus_per_task=resources["cpus_per_task"],memory=resources["mem"],
                        time=resources.get("prepare_time_limit",resources["time_limit"]) if prepare else resources["time_limit"],
                        partition=resources.get("partition",CPU_PROFILE.partition),job_name="manuscript-traincov")
        names=_pilot_variants(config)
        plan=LaunchPlan(name="manuscript-traincov",task_count=1 if prepare else len(names),requires_jax=False,
            run_task=(lambda index,context:_prepare_training(config,config_path,output)) if prepare else
                (lambda index,context:_optimize(_read(output/names[index]/"resolved_config.json"),output/names[index])),
            collect=None if prepare else (lambda context:_report_training(config,output)),
            runs_root=str(output/"launch"),
            default_launch="local",default_array=not prepare,slurm_profile=profile)
        run_launch_plan(plan,args=args,argv=[str(ROOT/"scratch/plot_generali_profit_residuals.py"),*argv],cwd=ROOT)
        return
    if args.naive_stage in ("prepare-pilot", "pilot", "report-pilot", "policy-distributions", "elasticity-distributions"):
        if args.naive_stage == "prepare-pilot":
            _prepare_pilot(config, config_path, output)
        elif args.naive_stage == "report-pilot":
            _report_pilot(config, output)
        elif args.naive_stage == "policy-distributions":
            _report_pilot_distributions(config, output)
        elif args.naive_stage == "elasticity-distributions":
            _report_pilot_distributions(config, output, by_elasticity=True)
        else:
            if _read(output/"resolved_config.json") != config:
                raise ValueError("Pilot configuration changed after preparation.")
            names = _pilot_variants(config)
            resources = config["slurm"]
            profile = replace(CPU_PROFILE, cpus_per_task=resources["cpus_per_task"],
                memory=resources["mem"], time=resources["time_limit"], job_name="manuscript-stein-pilot")
            plan = LaunchPlan(name="manuscript-stein-pilot", task_count=len(names), requires_jax=False,
                run_task=lambda index, context:_optimize(_read(output/names[index]/"resolved_config.json"), output/names[index]),
                collect=lambda context:_report_pilot(config, output), runs_root=str(output/"launch"),
                default_launch="local", default_array=True, slurm_profile=profile)
            run_launch_plan(plan, args=args, argv=[str(ROOT/"scratch/plot_generali_profit_residuals.py"), *argv], cwd=ROOT)
        return
    if config["acceptance_constraint"] not in ("historical_model_mean", "none"):
        raise ValueError("Unknown acceptance constraint.")
    if config["optimizer"]["perturbation_space"] != "u" or config["optimizer"]["estimator"] != "stein_difference":
        raise ValueError("Manuscript revision requires native action-space Stein difference.")
    if args.naive_stage == "report":
        _report(config,output)
        return
    if args.naive_stage == "prepare":
        _prepare(config,config_path,output)
        return
    resources = config["slurm"]
    profile = replace(CPU_PROFILE,cpus_per_task=resources["cpus_per_task"],memory=resources["mem"],
                      time=resources["time_limit"],job_name="manuscript-naive")
    plan = LaunchPlan(name="manuscript-naive",task_count=1,requires_jax=False,
        run_task=lambda index,context:_optimize(config,output),collect=lambda context:_report(config,output),
        runs_root=str(output/"launch"),default_launch="local",slurm_profile=profile)
    run_launch_plan(plan,args=args,argv=[str(ROOT/"scratch/plot_generali_profit_residuals.py"),*argv],cwd=ROOT)
