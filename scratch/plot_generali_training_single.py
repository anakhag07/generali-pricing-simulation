"""Replay one completed training-covariate policy into manuscript summary figures."""

from dataclasses import replace
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf

from experiments.provenance import file_record, write_json_atomic
from experiments.slurm import CPU_PROFILE, submit_to_slurm_if_needed
from scratch import generali_naive_optimization as original


def report(output, sigma):
    output = output.resolve()
    config = original._read(output / "resolved_config.json")
    parent, state = original._load_state(output, config)
    folder = output / f"sigma-{sigma:g}"
    contract = original._read(folder / "contract.json")
    original._checked(contract["parent_contract"])
    run = folder / ("stopped-policy" if (folder / "stopped-policy/summary.json").exists() else "optimization")
    result = original._read(run / "summary.json")
    if result["status"] not in ("complete", "stopped_by_user"):
        raise ValueError("Require a completed run or an explicitly documented saved user-stopped iterate.")
    original._checked(result["contract"])
    assert contract["config"]["optimizer"]["sigma"] == sigma
    assert contract["prepared"] == parent["prepared"]
    with np.load(original._checked(result["artifact"])) as archive:
        policy = dict(archive)
    np.testing.assert_array_equal(policy["row_indices"], state["row_indices"])
    np.testing.assert_equal(policy["nominal"].mean(), result["mean_profit"])
    np.testing.assert_equal(policy["acceptance"].mean(), result["mean_acceptance"])
    assert np.all((policy["actions"] >= -.1) & (policy["actions"] <= .2))
    assert result["feasible"] == (result["mean_acceptance"] >= parent["acceptance_floor"])
    assert parent["selected_rows"] == 530092 and parent["heldout_rows_selected"] == 0
    assert parent["observed_targets_loaded"] == []
    rows = pd.read_csv(original._checked(parent["rows"]), usecols=["source_row_index", "id", "split"])
    reserved = pd.read_csv(original._checked(parent["reserved_calibration_ids"]))
    assert rows.split.eq("train").all() and not rows.id.isin(reserved.id).any()
    np.testing.assert_array_equal(rows.source_row_index, state["row_indices"])
    for record in parent["models"].values():
        original._checked(record)
    trace_path = original._checked(result["trace"])
    trace = pd.DataFrame([json.loads(line) for line in trace_path.read_text().splitlines()])
    diagnostic_path = original._checked(result["solver_trace"]) if "solver_trace" in result else run / "solver_trace.jsonl"
    diagnostics = pd.DataFrame([json.loads(line) for line in diagnostic_path.read_text().splitlines()])
    final_path = original._checked(result["solver_state"]) if "solver_state" in result else run / "solver_final.json"
    final = original._read(final_path)
    destination = folder / "summary"
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError("Archive an existing report before regenerating it.")
    destination.mkdir(parents=True, exist_ok=True)
    figures = destination / "figures"
    figures.mkdir()
    masks = [("All", np.ones(len(state["groups"]), dtype=bool)),
             *[(name, state["groups"] == i) for i, name in enumerate(("Low", "Medium", "High"))]]
    edges = np.linspace(-.1, .2, 31)
    metrics, histograms, curves = [], [], []
    for column, (group, mask) in enumerate(masks):
        for name, actions, profit, acceptance in (
            ("Optimized", policy["actions"], policy["nominal"], policy["acceptance"]),
            ("Historical", state["historical_actions"], state["historical_profit"], state["historical_acceptance"])):
            selected = actions[mask]
            metrics.append({"group": group, "policy": name, "contexts": int(mask.sum()),
                "mean_action": selected.mean(), "std_action": selected.std(),
                "p05_action": np.quantile(selected, .05), "p95_action": np.quantile(selected, .95),
                "minimum_action": selected.min(), "maximum_action": selected.max(),
                "fraction_at_least_019": np.mean(selected >= .19),
                "fraction_at_least_0199": np.mean(selected >= .199),
                "mean_profit": profit[mask].mean(), "mean_acceptance": acceptance[mask].mean(),
                "outside_display": int(np.sum((selected < -.1) | (selected > .2)))})
            counts = np.histogram(selected, edges)[0]
            density = original._density(selected, edges)
            assert counts.sum() + metrics[-1]["outside_display"] == len(selected)
            np.testing.assert_allclose(density * np.diff(edges) * len(selected), counts, atol=1e-9)
            histograms.extend({"group": group, "policy": name, "left": left, "right": right,
                "count": count, "density": value} for left, right, count, value in zip(edges[:-1], edges[1:], counts, density))
        curves.extend({"group": group, "action": action, "mean_profit": profit, "mean_acceptance": acceptance}
            for action, profit, acceptance in zip(state["grid"], state["mean_profit_curves"][:, column], state["mean_acceptance_curves"][:, column]))
    for name, records in (("policy_metrics", metrics), ("action_histograms", histograms), ("context_average_curves", curves)):
        pd.DataFrame(records).to_csv(destination / f"{name}.csv", index=False)
    with plt.rc_context(original.STYLE):
        for grouped in (False, True):
            selected_masks = masks[1:] if grouped else masks[:1]
            for overlay in (False, True):
                fig, axes = plt.subplots(1, len(selected_masks), figsize=(15 if grouped else 7, 4.5),
                    sharex=True, sharey=True, squeeze=False, constrained_layout=True)
                for ax, (name, mask) in zip(axes.flat, selected_masks):
                    original._action_histogram(ax, edges, policy["actions"][mask],
                        state["historical_actions"][mask] if overlay else None)
                    title = f"{name} elasticity (n = {mask.sum():,})" if grouped else f"Price-change distribution (σ = {sigma:g})"
                    original._axis(ax, "Density", title)
                    ax.set_xlim(-.1, .2)
                    ax.legend()
                if grouped:
                    fig.suptitle(f"Price-change distributions (σ = {sigma:g})")
                prefix = "elasticity_policy_distributions" if grouped else "policy_distribution"
                fig.savefig(figures / f"{prefix}{'_vs_historical' if overlay else ''}.pdf", format="pdf")
                plt.close(fig)
            fig, axes = plt.subplots(1, len(selected_masks), figsize=(15 if grouped else 7, 4.5),
                sharex=True, squeeze=False, constrained_layout=True)
            for column, (ax, (name, mask)) in enumerate(zip(axes.flat, selected_masks), start=1 if grouped else 0):
                ax.plot(state["grid"], state["mean_profit_curves"][:, column], label="Common-price prediction")
                ax.axhline(policy["nominal"][mask].mean(), color=original.OPTIMIZED_COLOR, linestyle="--", label="Optimized policy mean")
                ax.axhline(state["historical_profit"][mask].mean(), color=original.HISTORICAL_COLOR, linestyle=":", label="Historical policy mean")
                title = f"{name} elasticity" if grouped else f"Context-averaged profit (σ = {sigma:g})"
                original._axis(ax, "Mean predicted profit (€)", title)
                ax.legend()
            if grouped:
                fig.suptitle(f"Predicted profit by elasticity group (σ = {sigma:g})")
            fig.savefig(figures / ("elasticity_mean_profit_vs_historical.pdf" if grouped else "context_average_vs_historical.pdf"), format="pdf")
            plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
        axes[0, 0].plot(trace.step, -trace.objective, color=original.OPTIMIZED_COLOR)
        axes[0, 0].set(ylabel="Mean predicted profit (€)", title="Predicted profit")
        axes[0, 1].plot(trace.step, 100 * (trace.mean_acceptance - parent["acceptance_floor"]), color=original.OPTIMIZED_COLOR)
        axes[0, 1].axhline(0, color=original.HISTORICAL_COLOR, linestyle="--")
        axes[0, 1].set(ylabel="Acceptance above floor (percentage points)", title="Constraint feasibility")
        for ax, field, tolerance, label, title in (
            (axes[1, 0], "tr_radius", 1e-8, "Trust-region radius", "Step-size termination"),
            (axes[1, 1], "optimality", 1e-6, "Lagrangian gradient infinity norm", "Constrained optimality")):
            ax.semilogy(diagnostics.nit, diagnostics[field], color=original.OPTIMIZED_COLOR)
            ax.axhline(tolerance, color=original.HISTORICAL_COLOR, linestyle="--", label=f"{'xtol' if field == 'tr_radius' else 'gtol'} = {tolerance:g}")
            ax.set(ylabel=label, title=title)
            ax.legend()
        for ax in axes.flat:
            ax.set_xlabel("Solver iteration")
        suffix = f"; stopped at iteration {result['solver']['steps']}" if result["status"] == "stopped_by_user" else ""
        fig.suptitle(f"Stein-difference optimization (σ = {sigma:g}{suffix})")
        fig.savefig(figures / "stein_convergence.pdf", format="pdf")
        plt.close(fig)
    historical_mean = float(state["historical_profit"].mean())
    summary = {"sigma": sigma, "status": result["status"], "contexts": len(policy["actions"]), "solver": result["solver"],
        "solver_final": final, "mean_profit": result["mean_profit"], "historical_mean_profit": historical_mean,
        "profit_gain": result["mean_profit"] - historical_mean, "mean_acceptance": result["mean_acceptance"],
        "acceptance_floor": parent["acceptance_floor"], "feasible": result["feasible"],
        "optimized_distribution": metrics[0], "historical_distribution": metrics[1],
        "scope": "Only sigma=0.005 is reported, using its last saved repository iterate when stopped at user request. Sigma=0.05 was preempted and is not reported.",
        "interpretation": "Predicted training-cohort outcomes; no observed outcomes or calibration covariates evaluated. Common-price curves do not select a solution. xtol termination is not gradient convergence. Cohort size, composition, floor and preprocessing differ from the earlier held-out study."}
    write_json_atomic(destination / "summary.json", summary)
    old_folder = output.parent / "stein-perturbation-pilot/sigma-0.005"
    old_summary = original._read(old_folder / "optimization/summary.json")
    with np.load(original._checked(old_summary["artifact"])) as old:
        old_actions = old["actions"]
    pd.DataFrame([{"cohort": name, "contexts": len(actions), "mean_action": actions.mean(),
        "std_action": actions.std(), "maximum_action": actions.max(), "fraction_at_least_019": np.mean(actions >= .19)}
        for name, actions in (("Training covariates", policy["actions"]), ("Earlier held-out policy", old_actions))]).to_csv(destination / "saved_cohort_comparison.csv", index=False)
    pdfs = sorted(figures.glob("*.pdf"))
    assert len(pdfs) == 7
    # Full font ascent/descent boxes overestimate these rotated PDF labels.
    # Check font-size glyph boxes, followed by a visual inspection of the PDFs.
    pymupdf.TOOLS.set_small_glyph_heights(True)
    for path in pdfs:
        with pymupdf.open(path) as document:
            assert len(document) == 1 and not document[0].get_images()
            for block in document[0].get_text("dict")["blocks"]:
                if block["type"] == 0:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            assert document[0].rect.contains(pymupdf.Rect(span["bbox"])), (path, span["text"])
    sources = destination / "sources"
    sources.mkdir()
    source_paths = [Path(__file__), Path(original.__file__)]
    if "replay_source" in result:
        source_paths.append(original._checked(result["replay_source"]))
    for path in source_paths:
        shutil.copy2(path, sources / path.name)
    write_json_atomic(destination / "provenance.json", {
        "inputs": [file_record(output / "contract.json"), result["contract"], parent["prepared"],
            file_record(run / "summary.json"), result["artifact"], result["trace"],
            file_record(diagnostic_path), file_record(final_path),
            file_record(old_folder / "optimization/summary.json"), old_summary["artifact"]],
        "sources": [file_record(p) for p in sorted(sources.iterdir())],
        "outputs": [file_record(p) for p in [*pdfs, *sorted(destination.glob("*.csv")), destination / "summary.json"]],
        "verification": ["All immutable prepared source snapshots and recorded inputs checked", "530092 training contexts and zero reserved policy ID overlap", "Saved policy means, bounds and feasibility checked", "Histogram counts include outside-display tails", "Seven valid single-page vector PDFs with text inside page bounds"],
        "elasticity_grouping": {"reference_action": parent["sensitivity_reference_action"], "difference_step": .01,
            "definition": "Fixed tertiles of absolute saved finite-difference acceptance sensitivity"}})
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sigma", type=float, default=.005, choices=[.005])
    parser.add_argument("--after-job", help="Submit a report after this Slurm job succeeds.")
    parser.add_argument("--no-sbatch", action="store_true")
    args = parser.parse_args()
    if args.after_job and not args.no_sbatch:
        profile = replace(CPU_PROFILE, partition="mit_preemptable", cpus_per_task=2,
            memory="8G", time="00:10:00", job_name="manuscript-traincov-report")
        submission = submit_to_slurm_if_needed(requires_jax=False, no_sbatch=False,
            argv=[str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT,
            profile=profile, dependency=f"afterok:{args.after_job}")
        if submission:
            print(f"Submitted single-policy report job {submission.job_id}")
    else:
        report(args.output, args.sigma)
