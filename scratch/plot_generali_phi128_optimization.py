"""Replay the single-phi comparison; never fit or select new policies."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.provenance import file_record, write_json_atomic
from scratch.generali_heldout_ols import _checked, _read
from scratch.generali_manuscript_mlp import _state
from scratch.generali_phi128_optimization import load, METHODS


def report(output):
    output = Path(output)
    c = _read(output/"contract.json")
    policies, summaries, records = {}, {}, []
    for task in c["tasks"]:
        path = output/"tasks"/task["name"]/"summary.json"
        summary = _read(path)
        assert summary["status"] == "complete"
        assert summary["contract"]["sha256"] == file_record(output/"contract.json")["sha256"]
        policies[task["name"]] = _state(_checked(summary["artifact"]))
        summaries[task["name"]] = summary
        records.extend([file_record(path), summary["artifact"]])
    _, state, nominal, _, _, _, _ = load(output, c["tasks"][0], gpu=False)
    heads = {m: load(output, next(t for t in c["tasks"] if t["head"] == m and t["objective"] == "lower"), gpu=False)[2]
             for m in METHODS}
    historical = _state(_checked(c["response_state"]))
    table, coordinates = [], {"source_row_index": state["row_indices"], "logged_action": state["historical_actions"]}
    for task in c["tasks"]:
        name = task["name"]
        p, s = policies[name], summaries[name]
        np.testing.assert_array_equal(p["row_indices"], state["row_indices"])
        evaluated = nominal.response.evaluate(p["actions"])
        np.testing.assert_array_equal(evaluated["nominal"], p["nominal"])
        np.testing.assert_array_equal(evaluated["acceptance"], p["acceptance"])
        solver = _read(output/"tasks"/name/"solver_final.json")
        row = dict(method=name, mean_profit=float(p["nominal"].mean()),
            gain_from_logged=float(np.mean(p["nominal"]-historical["historical_profit"])),
            acceptance=float(p["acceptance"].mean()), acceptance_floor=c["acceptance_floor"],
            feasible=s["feasible"], mean_price=float(p["actions"].mean()), median_price=float(np.median(p["actions"])),
            fraction_ge_19pct=float(np.mean(p["actions"] >= .19)), fraction_ge_19_9pct=float(np.mean(p["actions"] >= .199)),
            fraction_le_minus9_9pct=float(np.mean(p["actions"] <= -.099)),
            iterations=solver["nit"], solver_success=solver["success"], solver_message=solver["message"],
            optimality=solver["optimality"], constraint_violation=solver["constr_violation"], seconds=s["seconds"])
        for method, head in heads.items():
            band = head.band.components(p["actions"])
            row["lower_"+method] = float(np.mean(p["nominal"]-band["radius_lower"]))
            row["residual_fit_"+method] = float(band["residual_fit"].mean())
            row["width_"+method] = float(band["width"].mean())
        table.append(row)
        coordinates[name] = p["actions"]
    frame = pd.DataFrame(table)
    frame.to_csv(output/"comparison.csv", index=False)
    pd.DataFrame(coordinates).to_csv(output/"pricing_coordinates.csv", index=False)
    plt.rcParams.update({"figure.titlesize":16, "axes.titlesize":14, "axes.labelsize":12,
                         "xtick.labelsize":10, "ytick.labelsize":10, "legend.fontsize":10})
    labels = {"naive":"Naive", "lower-ols":"Lower bound, OLS", "lower-wls-kappa-1.5":"Lower bound, WLS"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for task in c["tasks"]:
        name = task["name"]; p = policies[name]; label = labels.get(name, name)
        hist, edges = np.histogram(100*p["actions"], bins=np.linspace(-10, 20, 31))
        axes[0,0].stairs(hist/len(p["actions"]), edges, label=label)
        sorted_actions = np.sort(100*p["actions"])
        axes[0,1].plot(sorted_actions, np.arange(1,len(sorted_actions)+1)/len(sorted_actions), label=label)
        axes[1,0].plot(-p["objective_trace"], label=label)
        trace = pd.read_json(output/"tasks"/name/"solver_trace.jsonl", lines=True)
        axes[1,1].semilogy(trace.nit, trace.optimality, label=label)
    axes[0,0].set(xlabel="Price change (%)", ylabel="Fraction of customers per 1-point bin")
    axes[0,1].set(xlabel="Price change (%)", ylabel="Cumulative fraction of customers")
    axes[1,0].set(xlabel="Repository optimizer iteration", ylabel="Mean optimized profit endpoint")
    axes[1,1].set(xlabel="Repository optimizer iteration", ylabel="Lagrangian gradient infinity norm")
    axes[1,1].axhline(c["config"]["optimizer"]["grad_norm_tol"], linestyle=":", label="Requested tolerance")
    axes[0,0].legend(); axes[1,1].legend()
    fig.savefig(output/"pricing_comparison.pdf", format="pdf"); plt.close(fig)
    (output/"RESULTS.txt").write_text(
        "One frozen previous-year MLP: 128-128-16, seed 2; no representation retraining.\n"
        "Same 20,000 optimization covariates, newly cached calibration-XGB smoother, floor 88%, bounds -10% to +20%.\n"
        "Naive maximizes base nominal profit. Phi enters only the lower-bound residual fit and uncertainty.\n"
        "Lower = nominal - max(0, width - residual_fit), the original asymmetric transfer rule.\n"
        "Both residual heads use fresh calibration targets on the 4,999 held-out rows.\n"
        "Each arm directly chooses 20,000 prices under the same portfolio acceptance constraint. No shared policy class.\n"
        "Exact gradients and sparse diagonal curvature use the repository trust-constr solver.\n"
        "No phi-corrected naive solve. This allocates prices to a fixed cohort; it does not learn an out-of-sample policy.\n"
        "Numerical convergence and residual-model error remain distinct; no global optimum is certified.\n"
        "Profit is model-predicted; real-data truth, simultaneous coverage and counterfactual regret are unknown.\n"
        "Interpret solver optimality separately from feasibility and xtol termination.\n")
    outputs = [file_record(output/name) for name in ("comparison.csv", "pricing_coordinates.csv", "pricing_comparison.pdf", "calibration_diagnostics.csv", "RESULTS.txt")]
    write_json_atomic(output/"collection.json", dict(status="complete", completed=len(table),
        contract=file_record(output/"contract.json"), policies=records, outputs=outputs, new_optimization=False))
    print(frame.to_string(index=False), flush=True)
