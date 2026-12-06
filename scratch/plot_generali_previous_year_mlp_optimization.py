"""Replay saved policies from the supplied-acceptance comparison; no fitting/solving."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.provenance import file_record, write_json_atomic
from scratch.generali_heldout_ols import _checked, _read
from scratch.generali_manuscript_mlp import _state
from scratch.generali_naive_optimization import STYLE
from scratch.generali_previous_year_mlp_optimization import VARIANTS, METHODS, response_for, task_name


def report(output):
    output = Path(output)
    contract = _read(output/"contract.json")
    state = _state(_checked(contract["prepared"]))
    responses = {variant: response_for(output, contract, state, variant) for variant in VARIANTS}
    rows, missing, policies, records = [], [], {}, []
    for task in contract["tasks"]:
        name = task_name(task)
        path = output/"tasks"/name/"summary.json"
        if not path.exists() or _read(path)["status"] != "complete":
            missing.append(name)
            continue
        summary = _read(path)
        assert summary["contract"]["sha256"] == file_record(output/"contract.json")["sha256"]
        parts = _state(_checked(summary["artifact"]))
        np.testing.assert_array_equal(parts["row_indices"], state["row_indices"])
        actions = parts["actions"]
        row = {**task, "architecture": task["phi"].rsplit("-seed-", 1)[0],
            "seed": -1 if task["phi"] == "none" else int(task["phi"].rsplit("-", 1)[1]),
            **{k: summary[k] for k in ("mean_profit", "gain_per_customer", "mean_acceptance", "feasible", "seconds")},
            "mean_lower": float(parts.get("lower", parts["nominal"]).mean()),
            "mean_full_width": float((parts.get("radius_lower", np.zeros(len(actions)))+parts.get("radius_upper", np.zeros(len(actions)))).mean()),
            "mean_action": float(actions.mean()), "median_action": float(np.median(actions)),
            "fraction_above_019": float(np.mean(actions >= .19)), "fraction_above_0199": float(np.mean(actions >= .199)),
            "fraction_below_minus0099": float(np.mean(actions <= -.099)),
            "mean_change_from_logged": float(np.mean(actions-state["historical_actions"])),
            "solver": json.dumps(summary["solver"], sort_keys=True)}
        cached = np.array([i for i, curve in responses["supplied_smoothed"][0].curves], dtype=int)
        mask = np.zeros(len(actions), dtype=bool); mask[cached] = True
        for label, subset in (("cached", mask), ("fallback", ~mask)):
            row[f"fraction_above_0199_{label}"] = float(np.mean(actions[subset] >= .199)) if subset.any() else np.nan
        for variant, (response, saved) in responses.items():
            evaluated = response.evaluate(actions)
            row[f"profit_under_{variant}"] = float(evaluated["nominal"].mean())
            row[f"gain_under_{variant}"] = float(np.mean(evaluated["nominal"]-saved["historical_profit"]))
            row[f"acceptance_under_{variant}"] = float(evaluated["acceptance"].mean())
            row[f"feasible_under_{variant}"] = bool(evaluated["acceptance"].mean() >= contract["acceptance_floor"])
            if variant == task["variant"]:
                np.testing.assert_array_equal(evaluated["acceptance"], parts["acceptance"])
                np.testing.assert_array_equal(evaluated["nominal"], parts["nominal"])
        rows.append(row); policies[name] = parts
        records.extend((file_record(path), summary["artifact"]))
    frame = pd.DataFrame(rows)
    frame.to_csv(output/"comparison.csv", index=False)
    status = {"status": "incomplete" if missing else "complete", "expected": len(contract["tasks"]),
              "completed": len(rows), "missing": missing, "contract": file_record(output/"contract.json"),
              "policies": records, "refitted": False, "new_optimization": False}
    write_json_atomic(output/"collection.json", status)
    if missing:
        raise RuntimeError(f"Incomplete comparison: {len(rows)}/{len(contract['tasks'])}; see collection.json")
    metrics = ("gain_per_customer", "mean_lower", "mean_full_width", "mean_acceptance", "fraction_above_0199", "mean_action")
    grouped = frame[frame.method != "naive"].groupby(["variant", "architecture", "method"])[list(metrics)].agg(["mean", "std"])
    grouped.to_csv(output/"architecture_summary.csv")
    plt.rcParams.update(STYLE)
    architectures = ["mlp-"+"-".join(map(str, w)) for w in contract["config"]["architectures"]]
    labels = [a.removeprefix("mlp-") for a in architectures]
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), constrained_layout=True)
    names = ("Predicted gain per customer", "Mean lower profit endpoint", "Mean transferred band width",
             "Mean acceptance probability", "Fraction of actions ≥ 0.199", "Mean price action U")
    coordinates = []
    for ax, metric, ylabel in zip(axes.flat, metrics, names):
        for variant in VARIANTS:
            for method in METHODS:
                values = grouped.loc[(variant, slice(None), method), :].droplevel([0, 2]).reindex(architectures)
                ax.errorbar(np.arange(len(labels)), values[(metric, "mean")], yerr=values[(metric, "std")],
                            marker="o", capsize=3, label=f"{variant}, {method}")
                coordinates.extend({"metric": metric, "variant": variant, "method": method, "architecture": a,
                                    "mean": values.loc[a, (metric, "mean")], "sd": values.loc[a, (metric, "std")]} for a in architectures)
        if metric == "mean_acceptance":
            ax.axhline(contract["acceptance_floor"], linestyle=":", label="Common floor")
        ax.set_xticks(np.arange(len(labels)), labels); ax.set_xlabel("Frozen MLP widths"); ax.set_ylabel(ylabel)
    axes[0, 0].legend(fontsize=10)
    fig.savefig(output/"optimization_comparison.pdf", format="pdf"); plt.close(fig)
    pd.DataFrame(coordinates).to_csv(output/"optimization_comparison_coordinates.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for column, variant in enumerate(VARIANTS):
        for method in ("naive", *METHODS):
            for architecture in (["none"] if method == "naive" else architectures):
                selected = frame[(frame.variant == variant) & (frame.method == method) & (frame.architecture == architecture)]
                actions = np.concatenate([policies[task_name(r)]["actions"] for r in selected.to_dict("records")])
                hist, edges = np.histogram(actions, bins=np.linspace(-.1, .2, 31))
                axes[0, column].stairs(hist/len(actions), edges, label=f"{architecture.removeprefix('mlp-')}, {method}")
        baseline = dict(variant=variant, phi="none", method="naive")
        for task in [baseline, *[t for t in contract["tasks"] if t["variant"] == variant and t["phi"].endswith("-seed-0")]]:
            trace = policies[task_name(task)]["objective_trace"]
            axes[1, column].plot(np.arange(len(trace)), -trace, label=f"{task['phi'].removeprefix('mlp-')}, {task['method']}")
        axes[0, column].set_title(variant); axes[0, column].set_xlabel("Price action U"); axes[0, column].set_ylabel("Fraction per bin")
        axes[1, column].set_xlabel("Repository optimizer iteration"); axes[1, column].set_ylabel("Mean optimized profit endpoint")
    axes[0, 1].legend(fontsize=10); axes[1, 0].legend(fontsize=10)
    fig.savefig(output/"price_distributions_and_solver_traces.pdf", format="pdf"); plt.close(fig)
    (output/"RESULTS.txt").write_text(
        "Completed 48 calibrated policies and 2 naive policies on the same 20,000 covariates.\n"
        "comparison.csv includes each policy evaluated under both supplied acceptance artifacts.\n"
        "architecture_summary.csv reports mean and sample SD over three initialization seeds.\n"
        "supplied_smoothed uses 6 cached smooth optimization curves and 19,994 raw fallbacks; calibration uses 2 cached curves.\n"
        "This compares the supplied artifacts as-is; it does not isolate smoothing from differences in their trees.\n"
        "Profit is model-predicted; counterfactual regret and simultaneous real-data coverage are unknown.\n"
        "Calibration errors are in-sample diagnostics, not measured simultaneous coverage.\n"
        "Read solver fields separately from feasibility; xtol termination does not establish gradient convergence.\n"
        "Boundary fractions use U>=.19 and U>=.199 within fixed [-.1,.2] policy bounds.\n")
    status["outputs"] = [file_record(output/name) for name in ("comparison.csv", "architecture_summary.csv", "calibration_diagnostics.csv",
        "optimization_comparison.pdf", "price_distributions_and_solver_traces.pdf", "optimization_comparison_coordinates.csv", "RESULTS.txt")]
    write_json_atomic(output/"collection.json", status)
    print(json.dumps({"completed": len(rows), "output": str(output)}), flush=True)
