"""Frozen-phi direct-action comparisons with the matched calibration spline cache."""
from dataclasses import replace
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import diags, csr_matrix

from data.full_monotone_spline_cache import ShardedMonotoneSplineCache, _evaluate_mmap_pairwise
from experiments.envelopes.feature_wild import full_design_weights
from experiments.launch import LaunchPlan, run_launch_plan
from experiments.policy_utils import optimization_trace_summary
from experiments.provenance import file_record, save_arrays_atomic, write_json_atomic
from experiments.slurm import GPU_PROFILE
from optimization import Optimization, FirstOrderGradient, SteinDifferenceGradient
from scratch import generali_manuscript_mlp as manuscript
from scratch import generali_naive_optimization as naive
from scratch import generali_previous_year_mlp_optimization as previous
from scratch.generali_heldout_ols import _checked, _read

ROOT = Path(__file__).resolve().parents[1]
METHODS = manuscript.METHODS


def tasks(config):
    if config.get("include_corrected_naive", False):
        raise ValueError("The user excluded phi-corrected naive optimization")
    if "phis" in config:
        result = []
        for estimator in config["estimators"]:
            result.append(dict(name=estimator+"__naive", objective="nominal", head=None,
                               phi=None, estimator=estimator))
            for phi in config["phis"]:
                for method in METHODS:
                    result.append(dict(name=f"{estimator}__{phi}__{method}", objective="lower",
                                       head=method, phi=phi, estimator=estimator))
        return result
    result = [dict(name="naive", objective="nominal", head=None)]
    for method in METHODS:
        result.append(dict(name="lower-"+method, objective="lower", head=method))
    return result


class SplineResponses:
    """In-memory replay of the existing Hermite cache, with original tail rules."""
    def __init__(self, arrays, premium, loss):
        self.grid, self.values = arrays["grid"], arrays["values"]
        self.derivatives, self.slopes = arrays["derivatives"], arrays["slopes"]
        self.premium, self.loss = np.asarray(premium), np.asarray(loss)
        self.positions = np.arange(len(self.premium))

    def evaluate(self, actions):
        actions = np.broadcast_to(np.asarray(actions, dtype=float), self.premium.shape)
        if not np.isfinite(actions).all():
            raise ValueError("Nonfinite price actions")
        churn, _ = _evaluate_mmap_pairwise(self.grid, self.values, self.derivatives,
                                           self.slopes, self.positions, actions)
        q = 1.-churn
        return {"acceptance": q, "nominal": q*((1.+actions)*self.premium-self.loss)}

    def evaluate_many(self, actions):
        a = np.asarray(actions, dtype=float)
        rows = np.broadcast_to(self.positions, a.shape)
        churn, _ = _evaluate_mmap_pairwise(self.grid, self.values, self.derivatives,
                                          self.slopes, rows, a)
        q = 1.-churn
        return {"acceptance":q, "nominal":q*((1.+a)*self.premium-self.loss)}

    def action_derivatives(self, actions):
        a = np.asarray(actions, dtype=float)
        churn, dchurn = _evaluate_mmap_pairwise(self.grid, self.values, self.derivatives,
                                               self.slopes, self.positions, a)
        j = np.clip(np.searchsorted(self.grid, a, side="right")-1, 0, len(self.grid)-2)
        h = self.grid[j+1]-self.grid[j]; t = (a-self.grid[j])/h; r = self.positions
        y0, y1 = self.values[r,j], self.values[r,j+1]
        d0, d1 = self.derivatives[r,j], self.derivatives[r,j+1]
        second = ((12*t-6)*y0+(-12*t+6)*y1)/h**2+((6*t-4)*d0+(6*t-2)*d1)/h
        second = np.where((a >= self.grid[0]) & (a <= self.grid[-1]) & (churn > 0) & (churn < 1), second, 0.)
        q, dq, ddq = 1.-churn, -dchurn, -second
        margin = (1.+a)*self.premium-self.loss
        return dq, ddq, dq*margin+q*self.premium, ddq*margin+2*dq*self.premium


class DirectActions:
    """Identity mapping: one decision per row, no context-to-price policy fit."""
    def value(self, actions, X):
        a = np.asarray(actions, dtype=float)
        if a.shape != (len(X),):
            raise ValueError("Require one price action per customer")
        return a

    def weighted_grad(self, actions, X, weights):
        self.value(actions, X)
        return np.asarray(weights, dtype=float)


class DirectActionObjective:
    def __init__(self, response, band, X, floor, *, exact_derivatives=True):
        self.response, self.band, self.X = response, band, X
        self.acceptance_floor, self.policy = floor, DirectActions()
        self._actions = self._parts = None
        self.n = len(X)
        if band is not None and exact_derivatives:
            import jax
            import jax.numpy as jnp
            # Each row's feature map depends only on its own action. Therefore
            # grad(sum(grad(sum(r)))) is the Hessian diagonal, never an N×N array.
            penalty = lambda a: jnp.sum(band._components(a)[2])
            derivative = jax.grad(penalty)
            second = jax.grad(lambda a: jnp.sum(derivative(a)))
            self._band_derivatives = jax.jit(lambda a: (derivative(a), second(a)))

    def parts(self, actions, X):
        if X is not self.X and not np.array_equal(X, self.X):
            raise ValueError("Require the full ordered cohort")
        a = self.policy.value(actions, X)
        if self._actions is None or not np.array_equal(a, self._actions):
            parts = self.response.evaluate(a)
            if self.band is not None:
                b = self.band.components(a)
                parts = {**parts, **b, "lower":parts["nominal"]-b["radius_lower"],
                         "upper":parts["nominal"]+b["radius_upper"]}
            self._actions, self._parts = a.copy(), {**parts, "actions":a.copy()}
        return self._parts

    def value(self, actions, X):
        return -float(self.parts(actions, X)["lower" if self.band is not None else "nominal"].mean())

    def grad(self, actions, X):
        self.parts(actions, X)
        _, _, first, _ = self.response.action_derivatives(actions)
        if self.band is not None:
            first = first-np.asarray(self._band_derivatives(actions)[0])
        return -first/self.n

    def hess(self, actions):
        _, _, _, second = self.response.action_derivatives(actions)
        if self.band is not None:
            second = second-np.asarray(self._band_derivatives(actions)[1])
        return diags(-second/self.n, format="csr")

    def mean_acceptance(self, actions, X):
        return float(self.parts(actions, X)["acceptance"].mean())

    def mean_acceptance_grad(self, actions, X):
        self.parts(actions, X)
        return self.response.action_derivatives(actions)[0]/self.n

    def acceptance_hess(self, actions, multiplier):
        return diags(float(multiplier[0])*self.response.action_derivatives(actions)[1]/self.n, format="csr")

    def _step_metrics(self, actions, X):
        self.record_theta = np.asarray(actions).copy()
        return {"mean_acceptance":self.mean_acceptance(actions, X)}


class SteinDirectObjective(DirectActionObjective):
    """Value-only action queries; independent objective and constraint streams."""
    def __init__(self, response, band, X, floor, settings, constraint_rng):
        super().__init__(response, band, X, floor, exact_derivatives=False)
        if band is not None:
            import jax
            # Evaluate probes sequentially on device, avoiding an m*N*width tensor.
            self._penalties_many = jax.jit(lambda a: jax.lax.map(lambda row: band._components(row)[2], a))
        acceptance = SimpleNamespace(policy=self.policy, value=self.mean_acceptance,
            _value_batch_many=lambda x,a: self.response.evaluate_many(a)["acceptance"])
        self.constraint_estimator = Optimization(acceptance, X, SteinDifferenceGradient(),
            t_steps=1, n_grad_samples=settings["n_grad_samples"], sigma=settings["sigma"],
            perturbation_space="u", gradient_rng=constraint_rng)

    def _value_batch_many(self, X, actions):
        value = -self.response.evaluate_many(actions)["nominal"]
        if self.band is not None:
            value += np.asarray(self._penalties_many(actions))
        return value

    def mean_acceptance_grad(self, actions, X):
        estimator = self.constraint_estimator
        return estimator.gradient.theta_grad(estimator, actions, estimator._full_indices)

    def hess(self, actions):
        # A zero curvature model keeps trust-constr sparse without derivative access.
        return csr_matrix((self.n,self.n))

    def acceptance_hess(self, actions, multiplier):
        return csr_matrix((self.n,self.n))


class Progress:
    """Save scalar progress; Optimization retains the exact action iterates."""
    def __init__(self, output, objective, rngs):
        self.output, self.objective, self.rngs = output, objective, rngs
        self.started = time.perf_counter()

    def log_step(self, method, step, mean_u, value, gradient_norm, **metrics):
        entry = dict(step=step, mean_action=mean_u, objective=value, gradient_norm=gradient_norm,
                     seconds=time.perf_counter()-self.started, **metrics)
        with (self.output/"trace.jsonl").open("a") as stream:
            stream.write(json.dumps(entry)+"\n")
        if step <= 5 or step % 25 == 0:
            print(f"{method} step {step}: objective={-value:.6f}, acceptance={metrics['mean_acceptance']:.9f}", flush=True)


def ordered_cache(cache, rows, ids):
    """Load only selected profile curves once, in exact optimization row order."""
    rows = np.asarray(rows, dtype=np.int64)
    np.testing.assert_array_equal(cache.customer_ids(rows), np.asarray(ids, dtype=str))
    positions = np.searchsorted(cache.eligible_row_indices, rows)
    result = None
    for shard in cache.shards:
        mask = (positions >= shard["start_position"]) & (positions < shard["stop_position"])
        if not mask.any():
            continue
        folder = cache.cache_dir/shard["path"]
        grid = np.load(folder/"action_grid.npy", allow_pickle=False)
        if result is None:
            result = dict(grid=grid, values=np.empty((len(rows), len(grid))),
                          derivatives=np.empty((len(rows), len(grid))), slopes=np.empty(len(rows)))
        np.testing.assert_array_equal(result["grid"], grid)
        local = positions[mask]-shard["start_position"]
        for key, filename in (("values", "churn_values"), ("derivatives", "churn_derivatives"), ("slopes", "upper_slopes")):
            result[key][mask] = np.load(folder/(filename+".npy"), allow_pickle=False, mmap_mode="r")[local]
    return result


def prepare(config, config_path, output):
    if output.exists() and any(p.name != "launch" for p in output.iterdir()):
        raise FileExistsError(f"Refuse to overwrite {output}")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    parent_path = Path(config["parent"])/"contract.json"
    parent = _read(parent_path)
    cache_root = Path(config["spline_cache"])
    cache = ShardedMonotoneSplineCache(cache_root, verify_checksums=True)
    assert cache.manifest["validation"]["status"] == "passed"
    assert cache.manifest["source_model"]["sha256"] == parent["models"]["acceptance"]["sha256"]
    _checked(cache.manifest["source_model"])
    state = manuscript._state(_checked(parent["prepared"]))
    rows = pd.read_csv(_checked(parent["rows"]), float_precision="round_trip")
    held_parent = _read(Path(parent["config"]["baseline"])/"contract.json")
    held = pd.read_csv(_checked(parent["calibration_rows"]), usecols=["source_row_index", "id", "U"], float_precision="round_trip")
    held_state = manuscript._state(_checked(held_parent["prepared"]))
    assert len(rows) == 20000 and len(held) == 4999
    assert not set(rows.id).intersection(held.id)
    np.testing.assert_array_equal(rows.source_row_index, state["row_indices"])
    np.testing.assert_array_equal(held.source_row_index, held_state["row_indices"])
    arrays = ordered_cache(cache, state["row_indices"], state["ids"])
    save_arrays_atomic(output/"spline_responses.npz", **arrays)
    response = SplineResponses(arrays, state["premium"], state["loss"])
    for actions in (state["historical_actions"], np.linspace(-.15, .5, len(rows)), -.1, 0., .08, .16, .2):
        a = np.broadcast_to(actions, (len(rows),))
        np.testing.assert_allclose(response.evaluate(a)["acceptance"],
            cache.acceptance(state["row_indices"], a, pairwise=True), atol=1e-14, rtol=0.)
    qheld = cache.acceptance(held.source_row_index.to_numpy(np.int64), held.U.to_numpy(float), pairwise=True)
    nominal = qheld*((1.+held_state["historical_actions"])*held_state["premium"]-held_state["loss"])
    residual = held_state["observed_profit"]-nominal
    historical = response.evaluate(state["historical_actions"])
    save_arrays_atomic(output/"response_state.npz", calibration_acceptance=qheld,
        calibration_nominal=nominal, calibration_target=residual,
        historical_acceptance=historical["acceptance"], historical_profit=historical["nominal"])
    bands, diagnostics = {}, []
    names = config.get("phis", [config.get("phi")])
    representations = {name:parent["representations"][name] for name in names}
    reference_seeds = None
    for name, record in representations.items():
        rep = manuscript._state(_checked(record["artifact"]))
        features = manuscript._state(_checked(record["features"]))
        phi, seeds = features["features"], features["draw_seeds"]
        assert len(seeds) == config["bootstrap"]["count"]
        if reference_seeds is not None:
            np.testing.assert_array_equal(seeds, reference_seeds)
        reference_seeds = seeds
        signs = np.stack([2*np.random.default_rng(int(s)).integers(0, 2, len(held), dtype=np.int8)-1 for s in seeds])
        weights, weighting = full_design_weights(phi, config["kappa"])
        for method, w in zip(METHODS, (np.ones(len(held)), weights)):
            band = previous.fit_band(phi, residual, w, signs, config["bootstrap"]["delta"])
            key = f"{name}/{method}" if "phis" in config else method
            path = output/"bands"/key/"band.npz"
            save_arrays_atomic(path, **band)
            bands[key] = file_record(path)
            diagnostics.append(dict(phi=name, head=method, postfit_rmse=float(np.sqrt(np.mean(band["residuals"]**2))),
                postfit_mae=float(np.mean(abs(band["residuals"]))), critical=float(band["critical"]),
                max_leverage=float(band["leverage"].max()), condition_number=float(band["condition_number"]),
                **({} if method == "ols" else weighting)))
            if method != "ols":
                assert band["leverage"].max() <= weighting["weighted_leverage_bound"]+1e-12
    pd.DataFrame(diagnostics).to_csv(output/"calibration_diagnostics.csv", index=False)
    sources = naive._snapshot(output)
    for path in (Path(__file__), ROOT/"scratch/generali_manuscript_mlp.py",
            ROOT/"scratch/generali_previous_year_mlp_optimization.py", ROOT/"scratch/generali_previous_year_mlp.py",
            ROOT/"scratch/generali_residual_basis_study.py", ROOT/"scratch/plot_generali_phi128_optimization.py", config_path):
        dest = output/"sources"/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, dest)
        sources.append(dict(source=file_record(path), snapshot=file_record(dest)))
    contract = dict(config=config, tasks=tasks(config), sources=sources,
        parent=file_record(parent_path), spline_manifest=file_record(cache_root/"manifest.json"),
        prepared=parent["prepared"], phi_inputs=parent["phi_inputs"], preprocessing=parent["preprocessing"],
        representation=representations[names[0]], representations=representations,
        rows=parent["rows"], calibration_rows=parent["calibration_rows"],
        spline_responses=file_record(output/"spline_responses.npz"), response_state=file_record(output/"response_state.npz"),
        bands=bands, acceptance_floor=config["acceptance_floor"], seeds=parent["seeds"],
        source_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        environment={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "jax", "jaxlib")},
        preparation_seconds=time.perf_counter()-started,
        separation="Frozen previous-year phi, fresh heads on held-out calibration outcomes, original 20k optimization covariates; no training targets loaded or phi fitting.",
        policy="Direct optimization over 20,000 customer price actions with repository trust-constr. First-order uses exact derivatives; Stein uses value-only probes and sparse zero curvature.",
        lower_formula="nominal - max(0, width - residual_fit); original asymmetric transfer, capped at nominal",
        selection="128-128-16 had best mean OLS test RMSE; seed 2 had smallest OLS test RMSE within it. Descriptive selection, not fresh test evaluation.")
    write_json_atomic(output/"resolved_config.json", config)
    write_json_atomic(output/"contract.json", contract)
    print(json.dumps({"prepared": str(output), "tasks": len(tasks(config)), "seconds": contract["preparation_seconds"]}), flush=True)


def load(output, task, gpu=True):
    c = _read(output/"contract.json")
    for record in c["sources"]:
        _checked(record["source"]); _checked(record["snapshot"])
    _checked(c["parent"]); _checked(c["spline_manifest"])
    state = manuscript._state(_checked(c["prepared"]))
    response = SplineResponses(manuscript._state(_checked(c["spline_responses"])), state["premium"], state["loss"])
    rngs = {k: np.random.default_rng(v) for k, v in c["seeds"].items()}
    inputs = rep = saved_band = None
    band = None
    if task["head"] is None:
        pass
    else:
        record = c["representations"][task["phi"]] if task.get("phi") else c["representation"]
        rep = manuscript._state(_checked(record["artifact"]))
        inputs = manuscript._state(_checked(c["phi_inputs"]))["optimization"]
        key = f"{task['phi']}/{task['head']}" if task.get("phi") else task["head"]
        saved_band = manuscript._state(_checked(c["bands"][key]))
        band = previous.FrozenBand(inputs, rep, _read(_checked(c["preprocessing"])), saved_band, gpu=gpu)
    if task.get("estimator") == "stein":
        objective = SteinDirectObjective(response, band, state["X"], c["acceptance_floor"],
            c["config"]["optimizer"], rngs["constraint_gradient"])
    else:
        objective = DirectActionObjective(response, band, state["X"], c["acceptance_floor"], exact_derivatives=gpu)
    return c, state, objective, rngs, inputs, rep, saved_band


def verify_derivatives(objective, state):
    n = len(state["X"])
    grid = objective.response.grid
    j = 30+np.arange(n)%400
    actions = grid[j]+.37*(grid[j+1]-grid[j])
    step = 1e-6
    key = "nominal" if objective.band is None else "lower"
    plus = objective.parts(actions+step, state["X"])
    minus = objective.parts(actions-step, state["X"])
    mask = np.ones(n, dtype=bool)
    if objective.band is not None:
        mask &= (plus["radius_lower"]>0) == (minus["radius_lower"]>0)
    finite_grad = -(plus[key]-minus[key])/(2*step)
    gradient = objective.grad(actions, state["X"])*n
    finite_hess = (objective.grad(actions+step, state["X"])-objective.grad(actions-step, state["X"]))*n/(2*step)
    hessian = objective.hess(actions).diagonal()*n
    np.testing.assert_allclose(gradient[mask],finite_grad[mask],rtol=1e-5,atol=1e-4)
    np.testing.assert_allclose(hessian[mask],finite_hess[mask],rtol=1e-4,atol=.02)
    return dict(checked_rows=int(mask.sum()), excluded_kink_crossings=int((~mask).sum()),
        max_gradient_abs_error=float(np.max(abs(gradient[mask]-finite_grad[mask]))),
        max_diagonal_hessian_abs_error=float(np.max(abs(hessian[mask]-finite_hess[mask]))))


def optimize(output, task, pilot=False):
    c, state, obj, rngs, inputs, rep, saved_band = load(output, task)
    folder = output/("pilot" if pilot else "tasks")/task["name"]
    folder.mkdir(parents=True, exist_ok=False)
    if saved_band is not None:
        previous.verify_band(obj, inputs, rep, saved_band, _read(_checked(c["preprocessing"])),
                             np.linspace(-.13, .23, len(state["X"])))
    theta0 = np.full(len(state["X"]), c["config"]["initial_action"])
    is_stein = task.get("estimator") == "stein"
    if not is_stein and (pilot or task["head"] is None):
        write_json_atomic(folder/"derivative_validation.json", verify_derivatives(obj, state))
    obj.parts(theta0, state["X"])
    settings = c["config"]["optimizer"]
    if not is_stein:
        obj.grad(theta0,state["X"]); obj.hess(theta0)
    progress = Progress(folder, obj, rngs)
    max_steps = settings.get("stein_max_steps", settings["max_steps"]) if is_stein else settings["max_steps"]
    optimizer = Optimization(obj, state["X"], SteinDifferenceGradient() if is_stein else FirstOrderGradient(), algorithm="trust-constr",
        t_steps=settings.get("pilot_steps",5) if pilot else max_steps,
        n_grad_samples=settings.get("n_grad_samples",50) if is_stein else 1, sigma=settings.get("sigma",.005),
        perturbation_space="u", gradient_rng=rngs["objective_gradient"],
        grad_norm_tol=settings["grad_norm_tol"], initial_constr_penalty=settings["initial_constr_penalty"],
        step_reporter=progress, parameter_bounds=tuple(c["config"]["action_bounds"]),
        objective_hess=obj.hess, acceptance_hess=obj.acceptance_hess, sparse_constraint_jacobian=True)
    optimizer._minimize_fn = naive._observe_minimizer(optimizer._minimize_fn, folder)
    base = dict(task=task, contract=file_record(output/"contract.json"), pilot=pilot,
                slurm_job_id=os.environ.get("SLURM_JOB_ID"), status="running")
    write_json_atomic(folder/"summary.json", base)
    theta, trace = optimizer.solve(theta0)
    values, acceptance = np.asarray(trace.objective_values), np.asarray(trace.mean_acceptance_values)
    feasible_steps = np.flatnonzero(np.isfinite(values) & (acceptance >= c["acceptance_floor"]))
    if not len(feasible_steps):
        raise RuntimeError("No feasible repository iterate, including initialization")
    selected_step = int(min(feasible_steps, key=lambda i:values[i]))
    selected_actions = np.asarray(trace.theta_values[selected_step])
    selected = obj.parts(selected_actions, state["X"])
    cache = ShardedMonotoneSplineCache(Path(c["config"]["spline_cache"]))
    np.testing.assert_allclose(selected["acceptance"],cache.acceptance(state["row_indices"],selected_actions,pairwise=True),atol=1e-14,rtol=0.)
    if saved_band is not None:
        previous.verify_band(obj, inputs, rep, saved_band, _read(_checked(c["preprocessing"])), selected_actions)
    save_arrays_atomic(folder/"selected.npz", **selected, row_indices=state["row_indices"])
    selected_metrics = dict(step=selected_step, objective=float(-values[selected_step]),
        mean_profit=float(selected["nominal"].mean()), mean_acceptance=float(selected["acceptance"].mean()),
        mean_price=float(selected_actions.mean()), fraction_ge_19pct=float(np.mean(selected_actions >= .19)),
        fraction_ge_19_9pct=float(np.mean(selected_actions >= .199)),
        gain_per_customer=float(np.mean(selected["nominal"]-manuscript._state(_checked(c["response_state"]))["historical_profit"])))
    parts = obj.parts(theta, state["X"])
    cache = ShardedMonotoneSplineCache(Path(c["config"]["spline_cache"]))
    q = cache.acceptance(state["row_indices"], parts["actions"], pairwise=True)
    np.testing.assert_allclose(q, parts["acceptance"], rtol=0., atol=1e-14)
    if saved_band is not None:
        previous.verify_band(obj, inputs, rep, saved_band, _read(_checked(c["preprocessing"])), parts["actions"])
    save_arrays_atomic(folder/"policy.npz", theta=theta, theta0=theta0, **parts, row_indices=state["row_indices"],
        theta_trace=np.asarray(trace.theta_values), objective_trace=trace.objective_values,
        gradient_norm_trace=trace.theta_grad_norms, acceptance_trace=trace.mean_acceptance_values)
    summary = dict(**{**base, "status": "complete"}, seconds=time.perf_counter()-progress.started,
        selected=selected_metrics, selected_artifact=file_record(folder/"selected.npz"),
        solver=optimization_trace_summary(trace), artifact=file_record(folder/"policy.npz"),
        mean_profit=float(parts["nominal"].mean()), mean_acceptance=float(q.mean()),
        acceptance_floor=c["acceptance_floor"], feasible=bool(q.mean() >= c["acceptance_floor"]),
        objective=float(parts[task["objective"]].mean()), independent_replay="passed",
        rng_after={k:r.bit_generator.state for k, r in rngs.items()})
    write_json_atomic(folder/"summary.json", summary)
    return summary


def run(args, argv, config, config_path, output):
    stage = args.manuscript_mlp_stage
    if stage == "prepare":
        return prepare(config, config_path, output)
    if _read(output/"resolved_config.json") != config:
        raise ValueError("Configuration changed since preparation")
    if stage in ("report", "evaluate"):
        if "phis" in config:
            from scratch.plot_generali_phi128_optimization import report_sweep
            return report_sweep(output)
        from scratch.plot_generali_phi128_optimization import report
        return report(output)
    if stage == "pilot":
        if "phis" in config:
            return sweep_pilot(config, output)
        task = next(t for t in tasks(config) if t["name"] == "lower-wls-kappa-1.5")
        summary = optimize(output, task, pilot=True)
        if summary["seconds"]*config["optimizer"]["max_steps"]/5 > 3000:
            raise RuntimeError("Pilot projects beyond reserved task time")
        return write_json_atomic(output/"pilot_passed.json", dict(status="passed", summary=summary,
            contract=file_record(output/"contract.json"), restart="Primary solves restart theta and paired RNG streams"))
    gate = _read(output/"pilot_passed.json"); _checked(gate["contract"])
    assert gate["status"] == "passed"
    resources = config["slurm"]
    profile = replace(GPU_PROFILE, partition=resources["partition"], cpus_per_task=resources["cpus_per_task"],
                      memory=resources["mem"], time=resources["time_limit"], job_name="phi128-spline-optimization")
    plan = LaunchPlan(name="phi128-spline-optimization", task_count=len(tasks(config)), requires_jax=True,
        run_task=lambda i, context: optimize(output, tasks(config)[i]), runs_root=str(output/"launch"),
        default_launch="local", default_array=True, slurm_profile=profile)
    run_launch_plan(plan, args=args, argv=[str(ROOT/"scratch/plot_generali_profit_residuals.py"), *argv], cwd=ROOT)


def sweep_pilot(config, output):
    """Check all maps, perturbation bias, and the largest-map runtime before launch."""
    import gc
    import jax
    audits = []
    for phi in config["phis"]:
        task = next(t for t in tasks(config) if t.get("phi") == phi and t["head"] == "wls-kappa-1.5" and t["estimator"] == "first_order")
        c,state,obj,rngs,inputs,rep,band = load(output,task)
        a = np.linspace(-.13,.23,len(inputs))
        previous.verify_band(obj, inputs, rep, band, _read(_checked(c["preprocessing"])), a)
        audits.append(dict(phi=phi, feature_and_band_replay="passed", derivatives=verify_derivatives(obj,state)))
        del obj,inputs,rep,band
        gc.collect(); jax.clear_caches()
    diagnostics = []
    phi = config["main_phi"]
    task = next(t for t in tasks(config) if t.get("phi") == phi and t["head"] == "wls-kappa-1.5" and t["estimator"] == "first_order")
    c,state,exact,_,inputs,rep,band = load(output,task)
    n = len(state["X"])
    for sigma in config["pilot_sigmas"]:
        settings = {**config["optimizer"],"sigma":sigma}
        obj = SteinDirectObjective(exact.response,exact.band,state["X"],c["acceptance_floor"],settings,
                                  np.random.default_rng(c["seeds"]["constraint_gradient"]))
        for label,a in (("initial",np.full(n,config["initial_action"])),("action_range",np.linspace(-.1,.2,n))):
            est=Optimization(obj,state["X"],SteinDifferenceGradient(),t_steps=1,n_grad_samples=settings["n_grad_samples"],
                sigma=sigma,perturbation_space="u",gradient_rng=np.random.default_rng(c["seeds"]["objective_gradient"]))
            tick=time.perf_counter()
            actual=est.gradient.theta_grad(est,a,est._full_indices)
            duration=time.perf_counter()-tick
            expected=exact.grad(a,state["X"])
            w=np.random.default_rng(c["seeds"]["objective_gradient"]).normal(size=settings["n_grad_samples"])
            diagnostics.append(dict(sigma=sigma,actions=label,seconds=duration,
                relative_error=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected)),
                cosine=float(np.dot(actual,expected)/(np.linalg.norm(actual)*np.linalg.norm(expected))),
                normalized_error_diagnostic=float(np.linalg.norm(actual/np.mean(w*w)-expected)/np.linalg.norm(expected))))
    write_json_atomic(output/"pilot_diagnostics.json",dict(maps=audits,sigma_diagnostics=diagnostics,
        normalization="Second-moment normalization is diagnostic only; production uses the unchanged repository estimator."))
    del exact,obj,inputs,rep,band
    gc.collect();jax.clear_caches()
    largest=max(config["phis"],key=lambda name:sum(map(int,name.split("-seed-")[0].split("-")[1:])))
    summaries=[]
    for estimator in config["estimators"]:
        task=next(t for t in tasks(config) if t.get("phi")==largest and t["head"]=="wls-kappa-1.5" and t["estimator"]==estimator)
        summary=optimize(output,task,pilot=True)
        summaries.append(summary)
        budget=config["optimizer"]["stein_max_steps"] if estimator=="stein" else config["optimizer"]["max_steps"]
        projected=summary["seconds"]*budget/config["optimizer"]["pilot_steps"]
        if projected > config["pilot_runtime_limit_seconds"]:
            raise RuntimeError(f"{estimator} projects {projected:.0f}s beyond task allowance")
        gc.collect();jax.clear_caches()
    write_json_atomic(output/"pilot_passed.json",dict(status="passed",summaries=summaries,
        contract=file_record(output/"contract.json"),restart="Uniform 8% actions and both existing RNG streams restart in every production solve"))
