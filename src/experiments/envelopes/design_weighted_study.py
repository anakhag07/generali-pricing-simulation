"""Paired OLS/WLS revision of the saved one-moved-observation residual study."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import platform

import numpy as np

from experiments.launch import LaunchPlan
from experiments.provenance import array_sha256, file_record, read_json, write_json_atomic
from experiments.settings import repetition_draws
from experiments.slurm import CPU_PROFILE
from experiments.sweep_reporting import write_rows_csv
from .core import wilson_interval
from .wild import WildLinearDesign, central_design_weights

EVENTS = ("residual_joint", "symmetric_joint", "outside_residual", "outside_symmetric",
          "central_logged_residual_joint", "central_logged_symmetric_joint",
          "optimum_residual_joint", "optimum_symmetric_joint")
WIDTHS = ("central_logged_residual_width", "central_logged_full_width",
          "central_window_residual_width", "central_window_full_width",
          "outside_residual_width", "outside_full_width", "optimum_residual_width", "optimum_full_width")
NUMERIC = (*EVENTS, *WIDTHS, "critical", "truth_statistic", "central_logged_residual_fraction")


def load_weighted_manifest(path, payload):
    """Validate the saved-input weighted revision without changing historical contracts."""
    from .wild_study import WildEnvelopeManifest
    p = payload
    for key in ("name", "revision"):
        value = p.get(key)
        if (not isinstance(value, str) or not value or value in {".", ".."}
                or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in value)):
            raise ValueError(f"Require a safe {key}.")
    sources = p.get("source_projects", [])
    if (not sources or len(set(sources)) != len(sources)
            or any(not isinstance(s, str) or Path(s).name != s or s in {".", ".."} for s in sources)):
        raise ValueError("Require distinct saved project names.")
    factors = p.get("tau_multipliers", [])
    if (not factors or len(set(factors)) != len(factors)
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not np.isfinite(v) or v < 1 for v in factors)):
        raise ValueError("Require distinct finite tau multipliers >= 1.")
    noise = p.get("outside_noise_multipliers", [1.])
    if (not isinstance(noise, list) or not noise or len(set(noise)) != len(noise)
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not np.isfinite(v) or v < 1 for v in noise)):
        raise ValueError("Require distinct finite outside noise multipliers >= 1.")
    for key in ("repetitions", "checkpoint_every"):
        if isinstance(p.get(key), bool) or not isinstance(p.get(key), int) or p[key] < 1:
            raise ValueError(f"Require a positive integer {key}.")
    if p.get("transfer") != "symmetric_residual":
        raise ValueError("This comparison requires symmetric residual transfer for every method.")
    from .design_weighted_companion import validate_companion
    validate_companion(p.get("companion", {}))
    launch = p["launch"]
    if launch["mode"] not in {"local", "slurm", "auto"} or launch["array"] != "condition":
        raise ValueError("Require condition-array launch settings.")
    return WildEnvelopeManifest(p, Path(path).resolve(), SimpleNamespace(**launch))


def _verified(path, record):
    actual = file_record(path)
    if any(actual[k] != record[k] for k in ("sha256", "bytes")):
        raise ValueError(f"Saved artifact changed: {path}")
    return actual


def _load_source(root, name):
    project = Path(root) / name
    summary = read_json(project / "summary.json")
    receipt = _verified(project / "environment.json", summary["environment"])
    metadata = read_json(project / "environment.json")
    if (metadata["contract_sha256"] != summary["contract_sha256"]
            or metadata["contract"]["manifest"] != summary["manifest"]):
        raise ValueError("Historical environment and summary contracts disagree.")
    p = summary["manifest"]
    if (p["band_target"] != "residual" or p["target"] != {"contexts": "calibration", "actions": "real_line"}
            or p["design"].get("action_degree", 1) != 1
            or "moved_observation_sigma" not in p["noise"]
            or len(p["n_values"]) != 1 or len(p["B_values"]) != 1 or len(p["deltas"]) != 1):
        raise ValueError("Require a fixed-n affine residual study with a fixed moved-row noise scale.")
    arrays_receipt = _verified(project / "environment.npz", metadata["arrays"])
    with np.load(project / "environment.npz", allow_pickle=False) as saved:
        snapshot = dict(saved)
    return {"project": project, "summary": summary, "p": p, "snapshot": snapshot,
            "receipts": [file_record(project / "summary.json"), receipt, arrays_receipt]}


def _load_sources(manifest, root):
    source_root = manifest.payload.get("source_root", root)
    sources = [_load_source(source_root, name) for name in manifest.payload["source_projects"]]
    base = sources[0]
    index = base["p"]["design"]["action_override"]["index"]
    mask = np.arange(len(base["snapshot"]["actions"])) != index
    signature = None
    for item in sources:
        p = json.loads(json.dumps(item["p"]))
        p.pop("name")
        p["design"]["action_override"].pop("value")
        if signature is None:
            signature = p
        if (p != signature or item["p"]["repetitions"] < manifest.payload["repetitions"]
                or item["p"]["design"]["action_override"]["index"] != index):
            raise ValueError("Only moved action may differ between historical conditions.")
        for key in ("X", "sigma", "gp_cos", "gp_sin", "actions_grid"):
            if not np.array_equal(base["snapshot"][key], item["snapshot"][key]):
                raise ValueError(f"Saved conditions disagree on {key}.")
        if not np.array_equal(base["snapshot"]["actions"][mask], item["snapshot"]["actions"][mask]):
            raise ValueError("The trusted observations changed across conditions.")
    return sources


def _contract(manifest, sources):
    folder = Path(__file__).parent
    paths = [Path(__file__), folder / "wild.py", folder / "linear.py", folder / "quadratic.py",
             folder / "core.py", folder.parent / "settings.py", folder / "design_weighted_companion.py",
             folder.parent / "offline_bootstrap_math.py"]
    paths += sorted((folder.parent / "seeds").glob("*.py"))
    paths += sorted((folder.parents[1] / "optimization").rglob("*.py"))
    paths += [folder.parents[1] / "objective" / "base.py", folder.parent / "results.py"]
    contract = {"manifest": manifest.payload, "sources": [file_record(p) for p in paths],
                "inputs": [s["receipts"] for s in sources],
                "numpy": np.__version__, "python": platform.python_version()}
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return digest, contract


def _designs(source, factors):
    snapshot, p = source["snapshot"], source["p"]
    moved = p["design"]["action_override"]["index"]
    ordinary = WildLinearDesign(snapshot["X"], snapshot["actions"])
    trusted = np.arange(len(ordinary.X)) != moved
    designs, geometry = [ordinary], []
    for factor in [None, *factors]:
        cap = central_design_weights(ordinary.design, trusted, tau_multiplier=factor or 1.)
        design = ordinary if factor is None else WildLinearDesign(
            snapshot["X"], snapshot["actions"], weights=cap["weights"])
        if factor is not None:
            designs.append(design)
            if np.max(design.leverage) > cap["tau"] + 1e-12:
                raise ValueError("Weighted leverage exceeded the design cap.")
        geometry.append({"method": "ols" if factor is None else f"wls_tau_x{factor:g}",
                         "tau_multiplier": factor, "tau": None if factor is None else cap["tau"],
                         "base_tau": cap["base_tau"], "outside_weight": float(design.weights[moved]),
                         "outside_b": float(cap["central_relative_leverage"][moved]),
                         "outside_leverage": float(design.leverage[moved]),
                         "max_leverage": float(np.max(design.leverage)),
                         "condition_number": float(np.linalg.cond(design._triangular))})
    return designs, geometry, trusted, moved


def _query_geometry(design, snapshot, trusted):
    grid = snapshot["actions_grid"]
    X = np.repeat(snapshot["X"][trusted], len(grid), axis=0)
    a = np.tile(grid, np.sum(trusted))
    phi = design.features(X, a)
    zero = np.zeros(design.design.shape[1])
    ell = design.residual_components(snapshot["X"], snapshot["actions"], zero, 1.)["width"]
    window = design.residual_components(X, a, zero, 1.)["width"]
    return phi, ell, float(window.mean())


def _conditions(manifest, sources):
    return [(source, float(scale)) for source in sources
            for scale in manifest.payload.get("outside_noise_multipliers", [1.])]


def _condition_folder(project, source, scale, manifest):
    folder = project / "conditions" / source["project"].name
    if "outside_noise_multipliers" in manifest.payload:
        folder = folder / f"outside-sd-x{scale:g}"
    return folder


def _noise_scales(snapshot, moved, multiplier):
    sigma = np.array(snapshot["sigma"], copy=True)
    sigma[moved] *= multiplier
    return sigma


def evaluate_fit(design, beta, residual_truth, critical, trusted, moved, query):
    """Evaluate true-mean coverage and full widths on fixed logged and all-real domains."""
    phi_window, ell, window_mean_ell = query
    fitted, truth = design.design @ beta, design.design @ residual_truth
    half = critical*ell
    radius = np.abs(fitted)+half
    residual = np.abs(fitted-truth) <= half
    transferred = np.abs(truth) <= radius
    joint = design.auxiliary_contains(beta, residual_truth, critical)
    symmetric_joint = joint or design.symmetric_residual_contains(beta, residual_truth, critical)
    return {
        "residual_joint": float(joint), "symmetric_joint": float(symmetric_joint),
        "outside_residual": float(residual[moved]), "outside_symmetric": float(transferred[moved]),
        "central_logged_residual_joint": float(residual[trusted].all()),
        "central_logged_symmetric_joint": float(transferred[trusted].all()),
        "central_logged_residual_fraction": float(residual[trusted].mean()),
        "central_logged_residual_width": float(2*half[trusted].mean()),
        "central_logged_full_width": float(2*radius[trusted].mean()),
        "central_window_residual_width": float(2*critical*window_mean_ell),
        "central_window_full_width": float(2*(np.abs(phi_window@beta).mean()+critical*window_mean_ell)),
        "outside_residual_width": float(2*half[moved]), "outside_full_width": float(2*radius[moved]),
        "critical": float(critical),
        "truth_statistic": float(design.statistics((beta-residual_truth)[None])[0]),
    }


def run_weighted_condition(manifest, index, root):
    """Fit paired methods on verified saved responses and checkpoint without overwriting history."""
    from .wild_study import _save_arrays
    sources = _load_sources(manifest, root)
    conditions = _conditions(manifest, sources)
    if not 0 <= index < len(conditions):
        raise IndexError(index)
    digest, contract = _contract(manifest, sources)
    source, noise_multiplier = conditions[index]
    p, snapshot = source["p"], source["snapshot"]
    project = Path(root) / manifest.name / manifest.payload["revision"]
    output = _condition_folder(project, source, noise_multiplier, manifest)
    output.mkdir(parents=True, exist_ok=True)
    state_path, record_path = output / "repetitions.npz", output / "state.json"
    designs, geometry, trusted, moved = _designs(source, manifest.payload["tau_multipliers"])
    sigma = _noise_scales(snapshot, moved, noise_multiplier)
    methods, repetitions = len(designs), manifest.payload["repetitions"]
    residual_truth = np.asarray(p["truth"]["coefficients"])-p["predictor"]["coefficients"]
    queries = [_query_geometry(d, snapshot, trusted) for d in designs]
    from .design_weighted_companion import prepare_reference, reference_metrics, run_headline_policy
    companion = manifest.payload["companion"]
    reference = prepare_reference(companion, snapshot["X"], output, digest)
    arrays = {key: np.full((repetitions, methods), np.nan) for key in NUMERIC}
    arrays.update(beta=np.full((repetitions, methods, len(residual_truth)), np.nan),
                  available=np.zeros((repetitions, methods), dtype=bool),
                  failure=np.full((repetitions, methods), "", dtype="U240"),
                  completed=np.zeros(repetitions, dtype=bool),
                  ols_beta_max_absdiff=np.full(repetitions, np.nan),
                  ols_statistic_max_absdiff=np.full(repetitions, np.nan))
    receipts, elapsed = [], 0.
    if record_path.exists():
        record = read_json(record_path)
        if record["contract_sha256"] != digest:
            raise ValueError("Weighted run contract changed; choose a new revision.")
        _verified(state_path, record["arrays"])
        with np.load(state_path, allow_pickle=False) as saved:
            arrays = dict(saved)
        receipts, elapsed = record["repetition_inputs"], record["elapsed_seconds"]
    np.testing.assert_array_equal(arrays["completed"], np.arange(repetitions) < len(receipts))
    source_records = {Path(r["path"]).name: r for r in source["summary"]["repetitions"]}
    start = time.monotonic()
    for rep in range(len(receipts), repetitions):
        stem = f"rep-{rep:05d}"
        metadata_path = source["project"] / "repetitions" / f"{stem}.json"
        receipt = _verified(metadata_path, source_records[f"{stem}.json"])
        metadata = read_json(metadata_path)
        if metadata["contract_sha256"] != source["summary"]["contract_sha256"] or metadata["index"] != rep:
            raise ValueError("Saved repetition has a different source contract or index.")
        arrays_path = metadata_path.with_suffix(".npz")
        arrays_receipt = _verified(arrays_path, metadata["arrays"])
        with np.load(arrays_path, allow_pickle=False) as saved:
            old = dict(saved)
        innovations, signs, seeds = repetition_draws(p, rep)
        if (seeds != metadata["seeds"] or list(signs.shape) != metadata["multiplier_shape"]
                or array_sha256(signs) != metadata["multiplier_sha256"]
                or not np.array_equal(innovations, old["innovations"])):
            raise ValueError("Saved observations/bootstrap pairing could not be reproduced exactly.")
        # Preserve historical arithmetic, not just its algebraic simplification.
        y = designs[0].design @ p["truth"]["coefficients"] + sigma*innovations
        predictor = designs[0].design @ p["predictor"]["coefficients"]
        headline = {}
        for mi, design in enumerate(designs):
            beta, errors = design.bootstrap_errors(y, signs, predictor=predictor)
            statistics = design.statistics(errors)
            order = int(np.ceil(len(signs)*(1-p["deltas"][0])))-1
            critical = float(np.partition(statistics, order)[order])
            arrays["beta"][rep, mi] = beta
            arrays["critical"][rep, mi] = critical
            if mi == 0 and noise_multiplier == 1:
                np.testing.assert_allclose(beta, old["beta"][0], rtol=1e-10, atol=1e-11)
                np.testing.assert_allclose(statistics, old["bootstrap_statistics"][0], rtol=1e-9, atol=1e-10)
                arrays["ols_beta_max_absdiff"][rep] = np.max(np.abs(beta-old["beta"][0]))
                arrays["ols_statistic_max_absdiff"][rep] = np.max(np.abs(statistics-old["bootstrap_statistics"][0]))
            try:
                metrics = evaluate_fit(design, beta, residual_truth, critical, trusted, moved, queries[mi])
                metrics.update(reference_metrics(design, beta, residual_truth, critical, reference))
                if (mi == 0 and noise_multiplier == 1
                        and bool(metrics["residual_joint"]) != old["auxiliary_covered"][0, 0, 0, 1]):
                    raise RuntimeError("Historical OLS coverage was not reproduced.")
                for key, value in metrics.items():
                    arrays[key][rep, mi] = value
                arrays["available"][rep, mi] = True
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                arrays["failure"][rep, mi] = str(exc)[:240]
            if rep == 0:
                headline[f"method{mi}_bootstrap_errors"] = errors
                headline[f"method{mi}_bootstrap_statistics"] = statistics
                run_headline_policy(companion, design, beta, residual_truth, critical, reference,
                                    output, geometry[mi]["method"], digest)
        if rep == 0:
            _save_arrays(output / "headline.npz", **headline, **snapshot,
                         effective_sigma=sigma, outside_noise_multiplier=np.array(noise_multiplier),
                         residual_truth=residual_truth, trusted=trusted,
                         weights=np.stack([d.weights for d in designs]))
        receipts.append({"metadata": receipt, "arrays": arrays_receipt,
                         "multiplier_sha256": metadata["multiplier_sha256"], "seeds": seeds})
        arrays["completed"][rep] = True
        if (rep+1) % manifest.payload["checkpoint_every"] == 0 or rep+1 == repetitions:
            _save_arrays(state_path, **arrays)
            record = {"contract_sha256": digest, "contract": contract, "arrays": file_record(state_path),
                      "headline": file_record(output / "headline.npz"), "geometry": geometry,
                      "companion_files": [file_record(path) for path in sorted(output.glob("companion_*"))],
                      "outlier_action": float(snapshot["actions"][moved]),
                      "outside_noise_multiplier": noise_multiplier,
                      "outside_noise_sd": float(sigma[moved]),
                      "completed": rep+1, "repetition_inputs": receipts,
                      "elapsed_seconds": elapsed+time.monotonic()-start}
            write_json_atomic(record_path, record)
            print(f"action={record['outlier_action']:g}, outside SD x{noise_multiplier:g}: "
                  f"{rep+1}/{repetitions} paired repetitions", flush=True)
    return {"state": str(record_path), "repetitions": repetitions}


def collect_weighted(manifest, root):
    """Summarize saved paired estimates and replay figures without fitting or sampling."""
    sources = _load_sources(manifest, root)
    digest, contract = _contract(manifest, sources)
    project = Path(root) / manifest.name / manifest.payload["revision"]
    rows, paired, inputs, states, policies = [], [], [], [], []
    for source, noise_multiplier in _conditions(manifest, sources):
        folder = _condition_folder(project, source, noise_multiplier, manifest)
        record = read_json(folder / "state.json")
        if record["contract_sha256"] != digest or record["completed"] != manifest.payload["repetitions"]:
            raise ValueError("Incomplete or incompatible weighted comparison.")
        inputs.append(file_record(folder / "state.json"))
        inputs.append(_verified(folder / "repetitions.npz", record["arrays"]))
        inputs.append(_verified(folder / "headline.npz", record["headline"]))
        for receipt in record["companion_files"]:
            path = folder / Path(receipt["path"]).name
            inputs.append(_verified(path, receipt))
            if path.suffix == ".json" and path.name != "companion_truth.json":
                policy = read_json(path)
                policies.append({"outlier_action": record["outlier_action"],
                                 "outside_noise_multiplier": noise_multiplier, **policy["metrics"]})
        with np.load(folder / "repetitions.npz", allow_pickle=False) as saved:
            arrays = dict(saved)
        if not arrays["completed"].all():
            raise ValueError("Incomplete repetition state.")
        for mi, geometry in enumerate(record["geometry"]):
            valid = arrays["available"][:, mi]
            row = {"outlier_action": record["outlier_action"], **geometry,
                   "outside_noise_multiplier": noise_multiplier,
                   "outside_noise_sd": record["outside_noise_sd"],
                   "repetitions": len(valid), "available": int(valid.sum()), "unavailable": int((~valid).sum())}
            for metric in NUMERIC:
                values = arrays[metric][valid, mi]
                row[metric] = float(values.mean()) if len(values) else None
                if metric in EVENTS:
                    interval = wilson_interval(int(values.sum()), len(values)) if len(values) else (None, None)
                    row[metric+"_lower"], row[metric+"_upper"] = interval
                else:
                    row[metric+"_se"] = float(values.std(ddof=1)/np.sqrt(len(values))) if len(values)>1 else None
            rows.append(row)
            if mi:
                mask = valid & arrays["available"][:, 0]
                for metric in NUMERIC:
                    delta = arrays[metric][mask, mi]-arrays[metric][mask, 0]
                    mean = float(delta.mean()) if len(delta) else None
                    se = float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else None
                    paired.append({"outlier_action": record["outlier_action"], "method": geometry["method"],
                                   "outside_noise_multiplier": noise_multiplier,
                                   "metric": metric, "paired_repetitions": len(delta), "difference": mean,
                                   "se": se, "lower": mean-1.96*se if se is not None else None,
                                   "upper": mean+1.96*se if se is not None else None})
        states.append({"folder": str(folder), "geometry": record["geometry"],
                       "outside_noise_multiplier": noise_multiplier,
                       "outlier_action": record["outlier_action"],
                       "elapsed_seconds": record["elapsed_seconds"],
                       "max_ols_beta_absdiff": float(arrays["ols_beta_max_absdiff"].max()) if noise_multiplier == 1 else None,
                       "max_ols_statistic_absdiff": float(arrays["ols_statistic_max_absdiff"].max()) if noise_multiplier == 1 else None})
    write_rows_csv(project / "summary.csv", rows, list(rows[0]))
    write_rows_csv(project / "paired_differences.csv", paired, list(paired[0]))
    write_rows_csv(project / "companion_policies.csv", policies, list(policies[0]))
    guide = "design_weighted_noise_and_generali.md" if "outside_noise_multipliers" in manifest.payload else "design_weighted_leverage.md"
    documentation = Path(__file__).parents[3] / "docs" / guide
    (project / "EXPERIMENT.md").write_text(documentation.read_text())
    summary = {"contract_sha256": digest, "contract": contract, "metrics": rows, "conditions": states,
               "inputs": inputs, "coverage_target": "conditional mean residual; not noisy outcomes",
               "joint_domain": "all 300 calibration contexts crossed with every real action",
               "central_window": "299 trusted contexts equally weighted over original 101 actions in [-2,2]",
               "transfer": "symmetric radius abs(fitted residual)+bootstrap half-width",
               "intervals": "95% Wilson for marginal coverage; paired normal Monte Carlo intervals for differences",
               "optimum": "repository optimizer reference for a labeled quadratic companion with unchanged g and noise",
               "companion_policies": policies,
               "unavailable": sum(r["unavailable"] for r in rows)}
    write_json_atomic(project / "summary.json", summary)
    from .wild_reporting import write_design_weighted_report
    plots = write_design_weighted_report(summary, project)
    write_json_atomic(project / "report_provenance.json", {
        "source": file_record(Path(__file__).with_name("wild_reporting.py")),
        "inputs": [file_record(project / "summary.json")],
        "outputs": [file_record(p) for p in [project / "summary.csv", project / "paired_differences.csv", *plots]]})
    return summary


def build_weighted_launch_plan(manifest, *, runs_root=None, force=False):
    """Use one shared-launcher task per saved moved-point condition."""
    if force:
        raise ValueError("Weighted comparisons preserve completed runs; use a new revision, not --force.")
    count = len(manifest.payload["source_projects"])*len(manifest.payload.get("outside_noise_multipliers", [1.]))
    def task(index, context):
        return run_weighted_condition(manifest, index, context.runs_root)
    def all_tasks(context):
        for index in range(count):
            task(index, context)
        collect_weighted(manifest, context.runs_root)
    return LaunchPlan(name=manifest.name, task_count=count, requires_jax=False,
                      run_task=task, run_all=all_tasks,
                      collect=lambda context: collect_weighted(manifest, context.runs_root),
                      runs_root=runs_root, default_launch=manifest.launch.mode, default_array=True,
                      slurm_profile=replace(CPU_PROFILE, cpus_per_task=1, memory="4G", time="00:30:00"))
