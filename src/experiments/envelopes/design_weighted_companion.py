"""Repository optimization of a quadratic companion with identical linear residuals."""

from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from objective.base import Objective
from optimization.solvers import run_first_order_minimize
from experiments.provenance import file_record, read_json, write_json_atomic


def validate_companion(config):
    """Require a concave quadratic truth and explicit deterministic solver tolerances."""
    a, x = np.asarray(config.get("truth_action", [])), np.asarray(config.get("truth_context", []))
    if (a.shape != (3,) or x.ndim != 1 or not np.isfinite(a).all() or not np.isfinite(x).all()
            or a[2] >= 0 or config.get("max_steps", 0) < 1
            or any(not np.isfinite(config.get(k, np.nan)) or config[k] <= 0
                   for k in ("gradient_tolerance", "ftol", "gap_tolerance"))):
        raise ValueError("Require finite concave quadratic companion and positive solver tolerances.")


class QuadraticCompanionTruth(Objective):
    """Negative known quadratic mean, optimized through the repository full-batch solver."""

    def __init__(self, config):
        self.context = np.asarray(config["truth_context"])
        self.action = np.asarray(config["truth_action"])

    def means(self, actions, X):
        """Evaluate the exact companion truth for personalized actions."""
        return X @ self.context + np.polynomial.polynomial.polyval(actions, self.action)

    def value(self, theta, x_batch):
        return -float(self.means(theta, x_batch).mean())

    def grad(self, theta, x_batch):
        return -(self.action[1]+2*self.action[2]*np.asarray(theta))/len(x_batch)


class QuadraticCompanionLCB(QuadraticCompanionTruth):
    """Exact symmetric lower-envelope loss, preserving the inherited affine residual."""

    def __init__(self, config, design, beta, residual_truth, critical, *, contexts=None):
        super().__init__(config)
        self.design, self.beta, self.g, self.critical = design, beta, residual_truth, critical
        contexts = design.X if contexts is None else contexts
        phi0 = design.features(contexts, np.zeros(len(contexts)))
        self.base = solve_triangular(design._triangular.T, phi0.T, lower=True).T
        self.direction = solve_triangular(design._triangular.T, np.eye(len(beta))[-1], lower=True)
        self.intercept = phi0 @ beta

    def parts(self, actions):
        """Evaluate the residual fit, normalization and its action derivative exactly."""
        coordinates = self.base + np.asarray(actions)[:, None]*self.direction
        ell = np.linalg.norm(coordinates, axis=1)
        if np.any(ell <= 0) or not np.isfinite(ell).all():
            raise ValueError("Nonpositive or nonfinite companion normalization.")
        return self.intercept+self.beta[-1]*actions, ell, (coordinates @ self.direction)/ell

    def losses(self, actions, X):
        """Return negative lower endpoints; the fixed predictor is truth minus g."""
        fitted, ell, _ = self.parts(actions)
        g = self.design.features(X, actions) @ self.g
        return -self.means(actions, X)+g+np.abs(fitted)+self.critical*ell

    def value(self, theta, x_batch):
        return float(self.losses(theta, x_batch).mean())

    def grad(self, theta, x_batch):
        fitted, _, derivative = self.parts(theta)
        smooth = -(self.action[1]+2*self.action[2]*theta)+self.g[-1]+self.critical*derivative
        return (smooth+np.sign(fitted)*self.beta[-1])/len(x_batch)

    def gap_bounds(self, actions):
        r"""Bound each convex optimization gap using an epsilon-subgradient and strong convexity."""
        fitted, _, derivative = self.parts(actions)
        smooth = -(self.action[1]+2*self.action[2]*actions)+self.g[-1]+self.critical*derivative
        # This selects a dual certificate only; it never selects or alters an action.
        sign = np.clip(-smooth/self.beta[-1], -1., 1.) if self.beta[-1] != 0 else np.zeros(len(actions))
        gradient = smooth+self.beta[-1]*sign
        slack = np.abs(fitted)-sign*fitted
        return gradient**2 / (-4*self.action[2])+slack


def _solve(objective, X, config, start, path, digest):
    from .wild_study import _save_arrays
    actions, trace = run_first_order_minimize(
        np.asarray(start), X, objective, t_steps=config["max_steps"], n_grad_samples=1,
        sigma=0., algorithm="l-bfgs-b", grad_norm_tol=config["gradient_tolerance"]/len(X),
        ftol=config["ftol"], batch_size=len(X))
    _save_arrays(path, actions=actions, theta_values=np.asarray(trace.theta_values),
                 losses=np.asarray(trace.objective_values), gradient_norms=np.asarray(trace.theta_grad_norms))
    record = {"contract_sha256": digest, "solver": "optimization.solvers.run_first_order_minimize",
              "algorithm": "l-bfgs-b", "success": bool(trace.optimizer_success),
              "status": trace.optimizer_status, "message": trace.optimizer_message,
              "iterations_recorded": len(trace.steps)-1, "arrays": file_record(path)}
    return actions, record


def prepare_reference(config, X, folder, digest):
    """Solve or provenance-check replay of the common quadratic truth optimum."""
    from .design_weighted_study import _verified
    if X.shape[1] != len(config["truth_context"]):
        raise ValueError("Companion truth context dimension differs from saved data.")
    folder = Path(folder)
    metadata, path = folder / "companion_truth.json", folder / "companion_truth.npz"
    if metadata.exists():
        record = read_json(metadata)
        if record["contract_sha256"] != digest:
            raise ValueError("Companion reference contract changed.")
        _verified(path, record["arrays"])
        with np.load(path, allow_pickle=False) as saved:
            return saved["actions"]
    objective = QuadraticCompanionTruth(config)
    actions, record = _solve(objective, X, config, np.zeros(len(X)), path, digest)
    gradient = objective.grad(actions, X)*len(X)
    record["max_true_gradient"] = float(np.abs(gradient).max())
    if not record["success"] or record["max_true_gradient"] > 1e-7:
        raise RuntimeError("Repository quadratic reference optimization did not converge.")
    write_json_atomic(metadata, record)
    return actions


def reference_metrics(design, beta, residual_truth, critical, actions):
    """Measure mean full width and true-mean coverage at saved repository reference actions."""
    parts = design.residual_components(design.X, actions, beta, critical)
    truth = design.features(design.X, actions) @ residual_truth
    fitted, half = parts["residual_fit"], parts["width"]
    radius = np.abs(fitted)+half
    return {"optimum_residual_width": float(2*half.mean()),
            "optimum_full_width": float(2*radius.mean()),
            "optimum_residual_joint": float(np.all(np.abs(fitted-truth) <= half)),
            "optimum_symmetric_joint": float(np.all(np.abs(truth) <= radius))}


def run_headline_policy(config, design, beta, residual_truth, critical, reference, folder, method, digest):
    """Save a repository lower-envelope policy and an independent convex gap certificate."""
    objective = QuadraticCompanionLCB(config, design, beta, residual_truth, critical)
    path = Path(folder) / f"companion_{method}.npz"
    actions, record = _solve(objective, design.X, config, reference, path, digest)
    gaps = objective.gap_bounds(actions)
    refinements = []
    initial = actions.copy()
    # The objective is separable. Refine only uncertified coordinates using the
    # same repository solver; no grid, analytic action, or substitute optimizer.
    for index in np.flatnonzero(gaps > config["gap_tolerance"]):
        x = design.X[index:index+1]
        scalar = QuadraticCompanionLCB(config, design, beta, residual_truth, critical, contexts=x)
        endpoint = actions[index:index+1]
        for algorithm in ("l-bfgs-b", "trust-constr"):
            endpoint, trace = run_first_order_minimize(
                endpoint, x, scalar, t_steps=config["max_steps"], n_grad_samples=1,
                sigma=0., algorithm=algorithm, grad_norm_tol=config["gradient_tolerance"],
                ftol=config["ftol"], batch_size=1)
            refinements.append({"context": int(index), "algorithm": algorithm,
                                "success": bool(trace.optimizer_success), "status": trace.optimizer_status,
                                "message": trace.optimizer_message,
                                "actions": np.asarray(trace.theta_values).ravel().tolist(),
                                "losses": list(trace.objective_values)})
            if scalar.gap_bounds(endpoint)[0] <= config["gap_tolerance"]:
                break
        actions[index] = endpoint[0]
    if refinements:
        from .wild_study import _save_arrays
        with np.load(path, allow_pickle=False) as saved:
            state = dict(saved)
        _save_arrays(path, **{**state, "actions": actions, "initial_batch_actions": initial})
        record["arrays"] = file_record(path)
    record["refinements"] = refinements
    gaps = objective.gap_bounds(actions)
    own = reference_metrics(design, beta, residual_truth, critical, actions)
    common = reference_metrics(design, beta, residual_truth, critical, reference)
    record["metrics"] = {
        "method": method, "repetition": 0,
        "optimizer_success": record["success"] and all(item["success"] for item in refinements),
        "batch_optimizer_success": record["success"],
        "optimizer_message": record["message"], "certified_contexts": int(np.sum(gaps <= config["gap_tolerance"])),
        "refined_contexts": len({item["context"] for item in refinements}),
        "refinement_attempts": len(refinements),
        "refinement_solver_failures": sum(not item["success"] for item in refinements),
        "contexts": len(actions), "max_gap_bound": float(gaps.max()), "mean_gap_bound": float(gaps.mean()),
        "mean_action": float(actions.mean()), "mean_abs_action_shift": float(np.abs(actions-reference).mean()),
        "true_regret": float((objective.means(reference, design.X)-objective.means(actions, design.X)).mean()),
        "mean_lower_endpoint": float(-objective.losses(actions, design.X).mean()),
        "mean_full_width_own_policy": own["optimum_full_width"],
        "mean_full_width_truth_policy": common["optimum_full_width"]}
    write_json_atomic(path.with_suffix(".json"), record)
    return record
