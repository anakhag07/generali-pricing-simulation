"""Report best feasible saved repository iterates, without solving or refitting.

The constrained solver can finish with an infeasible iterate after exhausting
its budget. Select an incumbent only among its actual saved iterates, using the
same rule in every arm. An evaluation grid never supplies an allocation.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/"src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.provenance import file_record, save_arrays_atomic, write_json_atomic
from scratch.generali_heldout_ols import _checked, _read
from scratch.generali_manuscript_mlp import _state
from scratch.generali_phi128_optimization import load, METHODS


def report(source, output):
    if output.exists():
        raise FileExistsError(f"Refuse to replace {output}")
    output.mkdir(parents=True)
    c = _read(source/"contract.json")
    source_hash = file_record(source/"contract.json")["sha256"]
    rows, selected, records, trace_records = [], {}, [], {}
    coordinates = None
    for task in c["tasks"]:
        name = task["name"]
        summary_path = source/"tasks"/name/"summary.json"
        summary = _read(summary_path)
        assert summary["status"] == "complete" and summary["contract"]["sha256"] == source_hash
        saved_path = _checked(summary["artifact"])
        with np.load(saved_path, allow_pickle=False) as saved:
            values, acceptance = saved["objective_trace"], saved["acceptance_trace"]
            eligible = np.flatnonzero(np.isfinite(values) & np.isfinite(acceptance) & (acceptance >= c["acceptance_floor"]))
            if not len(eligible):
                raise ValueError(f"No feasible saved solver iterate for {name}")
            step = min(eligible, key=lambda k: float(values[k]))
            # theta IS the action vector in this direct-action experiment.
            actions = saved["theta_trace"][step].copy()
            objective_trace = values.copy()
            acceptance_trace = acceptance.copy()
        _, state, objective, _, _, _, _ = load(source, task, gpu=False)
        assert len(actions) == 20000
        assert np.all(actions >= c["config"]["action_bounds"][0]) and np.all(actions <= c["config"]["action_bounds"][1])
        parts = objective.parts(actions, state["X"])
        q = float(parts["acceptance"].mean())
        value = float(parts[task["objective"]].mean())
        np.testing.assert_allclose(q,acceptance_trace[step],atol=1e-13,rtol=0.)
        np.testing.assert_allclose(value,-objective_trace[step],atol=1e-8,rtol=0.)
        assert q >= c["acceptance_floor"]
        solver = _read(source/"tasks"/name/"solver_final.json")
        trace = pd.read_json(source/"tasks"/name/"solver_trace.jsonl",lines=True)
        at = trace[trace.nit == int(step)]
        selected_optimality = None
        if len(at) == 1 and abs(float(at.iloc[0].fun)+value) < 1e-8:
            selected_optimality = float(at.iloc[0].optimality)
        save_arrays_atomic(output/(name+".npz"), actions=actions, row_indices=state["row_indices"],
                           **{k:v for k,v in parts.items() if k != "actions"})
        if coordinates is None:
            coordinates = dict(source_row_index=state["row_indices"],logged_actions=state["historical_actions"])
        coordinates[name] = actions
        selected[name] = parts
        trace_records[name] = (objective_trace,acceptance_trace,trace)
        rows.append(dict(method=name,selected_step=int(step),total_iterations=solver["nit"],
            predicted_profit=float(parts["nominal"].mean()), acceptance=q, feasible=True,
            mean_price=float(actions.mean()),median_price=float(np.median(actions)),
            fraction_ge_19pct=float(np.mean(actions >= .19)),fraction_ge_19_9pct=float(np.mean(actions >= .199)),
            final_solver_feasible=summary["feasible"],final_solver_optimality=solver["optimality"],
            selected_iterate_optimality=selected_optimality,termination=solver["message"],
            mean_optimized_endpoint=value))
        records.append(dict(method=name,summary=file_record(summary_path),source=summary["artifact"],
            selected_step=int(step),selected=file_record(output/(name+".npz"))))
        del objective
    # Score every selected allocation under both calibrated bounds for a common
    # comparison; these are evaluations of saved actions, not further solves.
    for method in METHODS:
        task = next(t for t in c["tasks"] if t["head"] == method)
        _,_,objective,_,_,_,_ = load(source,task,gpu=False)
        for row in rows:
            parts = selected[row["method"]]
            b = objective.band.components(parts["actions"])
            row["mean_lower_"+method] = float(np.mean(parts["nominal"]-b["radius_lower"]))
        del objective
    frame = pd.DataFrame(rows)
    frame.to_csv(output/"comparison.csv",index=False)
    pd.DataFrame(coordinates).to_csv(output/"pricing_coordinates.csv",index=False)
    labels={"naive":"Naive","lower-ols":"Lower bound, OLS","lower-wls-kappa-1.5":"Lower bound, WLS"}
    plt.rcParams.update({"figure.titlesize":16,"axes.titlesize":14,"axes.labelsize":12,
        "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":10})
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for row in rows:
        name=row["method"];a=selected[name]["actions"];label=labels[name]
        hist,edges=np.histogram(100*a,bins=np.linspace(-10,20,31))
        axes[0,0].stairs(hist/len(a),edges,label=label)
        values,acceptance,trace=trace_records[name]
        accepted_line,=axes[0,1].plot(100*acceptance,label=label)
        axes[0,1].plot(row["selected_step"],100*acceptance[row["selected_step"]],"o",color=accepted_line.get_color())
        line,=axes[1,0].plot(-values,label=label)
        axes[1,0].plot(row["selected_step"],-values[row["selected_step"]],"o",color=line.get_color())
        axes[1,1].semilogy(trace.nit,trace.optimality,label=label)
    axes[0,0].set(xlabel="Price change (%)",ylabel="Fraction of customers per 1-point bin")
    axes[0,1].set(xlabel="Repository optimizer iteration",ylabel="Mean predicted acceptance (%)")
    axes[0,1].axhline(100*c["acceptance_floor"],linestyle=":",label="88% floor")
    axes[1,0].set(xlabel="Repository optimizer iteration",ylabel="Mean optimized profit endpoint")
    axes[1,1].set(xlabel="Repository optimizer iteration",ylabel="Lagrangian gradient infinity norm")
    axes[1,1].axhline(c["config"]["optimizer"]["grad_norm_tol"],linestyle=":",label="Requested tolerance")
    axes[0,0].legend();axes[0,1].legend();axes[1,1].legend()
    fig.savefig(output/"pricing_comparison.pdf",format="pdf");plt.close(fig)
    (output/"RESULTS.txt").write_text(
        "Current comparison: best feasible saved repository iterate in each of three direct-action solves.\n"
        "One action per customer; no shared pricing policy; common 88% portfolio acceptance floor and [-10%,+20%] bounds.\n"
        "Same frozen previous-year 128-128-16 seed-2 representation, newly calibrated OLS/WLS heads, and matched acceptance spline.\n"
        "Naive does not use phi. No phi-corrected naive optimization or representation retraining.\n"
        "Selection uses the smallest saved negative objective among iterations whose saved acceptance is at least 88%.\n"
        "All selected actions come from repository Optimization.solve; no grid or external optimizer selects actions.\n"
        "Every selected vector is independently replayed and verified feasible. Dots on objective traces mark selected iterates.\n"
        "These are feasible finite-budget allocations, not certified global optima or gradient-converged solutions.\n"
        "Final solver diagnostics and the diagnostics at a selected earlier iterate are reported separately.\n"
        "Profit is model-predicted; the comparison does not establish real-data coverage or true-profit improvement.\n")
    write_json_atomic(output/"verification.json",dict(status="passed",source_contract=file_record(source/"contract.json"),
        rule="best feasible saved repository iterate; identical rule for all three arms",records=records,
        report_source=file_record(Path(__file__)),outputs=[file_record(output/f) for f in
        ("comparison.csv","pricing_coordinates.csv","pricing_comparison.pdf","RESULTS.txt")],
        all_selected_feasible=True,refitted=False,new_optimization=False))
    print(frame.to_string(index=False),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path);parser.add_argument("output",type=Path)
    args=parser.parse_args();report(args.source,args.output)
