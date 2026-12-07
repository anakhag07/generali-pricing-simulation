"""Replay available all-phi saved allocations without changing frozen sources.

Adapted from the numerical commit 29893fb report_sweep renderer.
Incomplete tasks are explicit; this module never fits, optimizes, or selects actions.
"""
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


def summary_path(output, task):
    folder = output / "tasks" / task["name"]
    recovered = folder / "summary.recovered.json"
    return recovered if recovered.exists() else folder / "summary.json"


def appendix_tables(frame, contract, target):
    """Write tables with explicit missing entries; never rank pricing outcomes."""
    rows, records = [], []
    for phi, rep in contract["representations"].items():
        source = _checked(rep["source"])
        metrics_path = source.parent / "metrics.csv"
        metrics = pd.read_csv(metrics_path)
        metric = metrics[(metrics["head"] == "ols") & (metrics["split"] == "test")].iloc[0]
        rows.append(dict(phi=phi, architecture=metric.architecture, seed=int(metric.replicate), rmse=float(metric.rmse)))
        records.append(file_record(metrics_path))
    ranking = pd.DataFrame(rows).sort_values("rmse")
    architectures = ranking.groupby("architecture").rmse.agg(["mean", "std"]).sort_values("mean")
    winning_architecture = architectures.index[0]
    assert ranking[ranking.architecture == winning_architecture].iloc[0].phi == contract["config"]["main_phi"]
    ranking.to_csv(target / "previous_year_predictive_ranking.csv", index=False)
    architectures.to_csv(target / "previous_year_architecture_ranking.csv")
    ordered = sorted(rows, key=lambda r: ([int(x) for x in r["architecture"].split("-")], r["seed"]))
    text = [r"% Generated from saved allocations; missing rows are explicit.",
        r"\subsection{All Twelve Frozen Representations}",
        f"This report contains {len(frame)} of {len(contract['tasks'])} selected allocations."]
    if len(frame) < len(contract["tasks"]):
        text.append(r"The sweep is incomplete after a storage-quota failure; dashes indicate pending results, not zero values.")
    text.extend([r"The fixed main representation uses the architecture with the lowest mean previous-year OLS test RMSE across its three seeds (128-128-16: $60.5743\pm0.0031$), then its best seed (seed 2: 60.5714). The lowest individual score across all twelve fits is 64-64-16/0 (60.4473); it is distinct from this architecture-level selection. Pricing outcomes do not determine the selected representation.",
        r"\begin{center}\begin{tabular}{lrr}\hline",
        r"Architecture & Seed & Previous-year OLS RMSE\\\hline"])
    for row in ordered:
        text.append(f"{row['architecture']} & {row['seed']} & {row['rmse']:.4f}" + r"\\")
    text.append(r"\hline\end{tabular}\end{center}")
    for head, title in [("ols", "OLS"), ("wls-kappa-1.5", "WLS, $\\kappa=1.5$")]:
        text.extend([r"\paragraph{" + title + r" Stein allocations.}",
            r"Boundary is the percentage within one percentage point of either action bound; support is the percentage in the cohort's logged-action 5th--95th percentile interval. Gain is predicted profit per customer relative to logged prices.",
            r"\begin{center}\small\begin{tabular}{lrrrrrr}\hline",
            r"Architecture/seed & Price (\%) & Accept (\%) & Gain & Boundary (\%) & Support (\%) & FO$-$Stein\\\hline"])
        for row in ordered:
            matches = frame[(frame.estimator == "stein") & (frame.phi == row["phi"]) & (frame["head"] == head)]
            label = f"{row['architecture']}/{row['seed']}"
            if len(matches):
                s = matches.iloc[0]
                vals = [100*s.mean_price, 100*s.mean_acceptance, s.gain_per_customer,
                    100*(s.fraction_ge_19pct+s.fraction_le_minus9pct), 100*s.fraction_within_historical_90pct,
                    s.first_order_minus_selected_objective]
                text.append(label + " & " + " & ".join(f"{v:.3f}" if np.isfinite(v) else "--" for v in vals) + r"\\")
            else:
                text.append(label + r" & -- & -- & -- & -- & -- & --\\")
        text.append(r"\hline\end{tabular}\end{center}")
    text.append(r"FO$-$Stein compares each head's own lower endpoint at its selected first-order and Stein iterates. It is signed: negative values mean Stein found a larger feasible endpoint. Neither result is a certified optimum, and OLS and WLS optimize different endpoints.")
    text.extend([r"\subsection{Selected-Representation Numerical References}",
        r"\begin{center}\small\begin{tabular}{llrrrrr}\hline",
        r"Estimator & Objective & Endpoint & Gain & Accept (\%) & Selected step & Total steps\\\hline"])
    main = frame[frame.phi.isna() | (frame.phi == contract["config"]["main_phi"])]
    for _, row in main.iterrows():
        estimator = "First order" if row.estimator == "first_order" else "Stein"
        method = "Naive" if pd.isna(row["head"]) else ("OLS lower" if row["head"] == "ols" else "WLS lower")
        text.append(f"{estimator} & {method} & {row.objective:.4f} & {row.gain_per_customer:.4f} & {100*row.mean_acceptance:.4f} & {int(row.step)} & {int(row.iterations)}" + r"\\")
    text.extend([r"\hline\end{tabular}\end{center}",
        r"\begin{center}\small\begin{tabular}{llrrl}\hline",
        r"Estimator & Objective & Selected optimality & Final optimality & Termination\\\hline"])
    for _, row in main.iterrows():
        estimator = "First order" if row.estimator == "first_order" else "Stein"
        method = "Naive" if pd.isna(row["head"]) else ("OLS lower" if row["head"] == "ols" else "WLS lower")
        termination = "xtol" if "xtol" in row.termination else "budget"
        text.append(f"{estimator} & {method} & {row.selected_optimality:.3g} & {row.final_optimality:.3g} & {termination}" + r"\\")
    text.append(r"\hline\end{tabular}\end{center}")
    text.append(r"Optimality is the solver's Lagrangian-gradient infinity norm; the requested tolerance is $10^{-8}$. Feasible selected iterates and final termination are reported separately. The full per-run diagnostics, calibration checks, pricing coordinates, and provenance are retained in the CSV/JSON report.")
    recovered = frame[frame.artifact_status == "recovered_selected"]
    if len(recovered):
        text.append(r"The first-order 256-256-128-16/1 WLS selected allocation survived the quota failure and passed independent replay against the frozen model, cache, and complete scalar trace. Its full action-history archive and original completed summary did not survive; recovery is recorded separately and does not rerun or select new actions.")
    (target / "appendix_tables.tex").write_text("\n\n".join(text) + "\n")
    return records


def report_sweep(output, refresh=False):
    """Replay saved feasible iterates; main figures use only Stein allocations."""
    output=Path(output)
    c=_read(output/"contract.json")
    target=output/"report"
    if target.exists():
        if not refresh:
            raise FileExistsError(f"Preserve existing report: {target}; pass --refresh to archive it")
        import datetime
        import shutil
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
        archive = Path("/home/anakhag/projects/generali-pricing/scratch-results/all-phi-direct-action-reports") / stamp
        archive.mkdir(parents=True, exist_ok=False)
        records = [file_record(p) for p in sorted(target.rglob("*")) if p.is_file()]
        shutil.move(str(target), str(archive / "report"))
        if (output / "collection.json").exists():
            records.append(file_record(output / "collection.json"))
            shutil.move(str(output / "collection.json"), str(archive / "collection.json"))
        write_json_atomic(archive / "relocation.json", dict(original=str(target), archive=str(archive), files=records))
    completed_tasks = [t for t in c["tasks"]
        if summary_path(output, t).exists()
        and _read(summary_path(output, t)).get("status") in ("complete", "recovered_selected")]
    completed_names = {t["name"] for t in completed_tasks}
    missing = [t["name"] for t in c["tasks"] if t["name"] not in completed_names]
    main_required = [t["name"] for t in c["tasks"] if t["estimator"] == "stein"
        and (t["phi"] is None or t["phi"] == c["config"]["main_phi"])]
    if any(name not in completed_names for name in main_required):
        raise RuntimeError("Main-text Stein allocations are incomplete")
    target.mkdir()
    _,state,nominal,_,_,_,_=load(output,c["tasks"][0],gpu=False)
    historical=_state(_checked(c["response_state"]))
    logged=state["historical_actions"]
    support=np.quantile(logged,[.05,.95])
    center=np.full(len(logged),np.median(logged))
    sensitivity=np.abs(nominal.response.evaluate(center+.01)["acceptance"]-nominal.response.evaluate(center-.01)["acceptance"])/.02
    cuts=np.quantile(sensitivity,[1/3,2/3]);groups=np.digitize(sensitivity,cuts)
    policies,table,records,group_rows={ },[],[],[]
    for task in completed_tasks:
        folder=output/"tasks"/task["name"]
        s=_read(summary_path(output, task))
        assert s["status"] in ("complete", "recovered_selected") and s["contract"]["sha256"]==file_record(output/"contract.json")["sha256"]
        p=_state(_checked(s["selected_artifact"]))
        np.testing.assert_array_equal(p["row_indices"],state["row_indices"])
        evaluated=nominal.response.evaluate(p["actions"])
        for key in ("nominal","acceptance"):
            np.testing.assert_allclose(p[key],evaluated[key],atol=1e-12,rtol=0.)
        assert p["acceptance"].mean() >= c["acceptance_floor"]
        assert np.all((p["actions"]>=-.1)&(p["actions"]<=.2))
        trace=pd.read_json(folder/"solver_trace.jsonl",lines=True)
        chosen=trace[trace.nit==s["selected"]["step"]]
        row=dict({**task,**s["selected"]},iterations=s["solver"]["steps"],seconds=s["seconds"],
            artifact_status=s["status"],
            final_feasible=s["feasible"],final_optimality=s["solver"]["optimality"],
            selected_optimality=float(chosen.iloc[0].optimality) if len(chosen)==1 else None,
            termination=s["solver"]["message"],
            fraction_within_historical_90pct=float(np.mean((p["actions"]>=support[0])&(p["actions"]<=support[1]))),
            fraction_le_minus9pct=float(np.mean(p["actions"]<=-.09)),
            gain_total=float(np.sum(p["nominal"]-historical["historical_profit"])))
        # Keep the objective label separate from its numeric endpoint.
        row["objective_kind"]=task["objective"]
        row["objective"]=s["selected"]["objective"]
        table.append(row);policies[task["name"]]=p
        records.extend([file_record(summary_path(output, task)),s["selected_artifact"]])
        for group,mask in [("All",np.ones(len(logged),dtype=bool)),*[(label,groups==i) for i,label in enumerate(("Low","Medium","High"))]]:
            local_support=np.quantile(logged[mask],[.05,.95])
            group_rows.append(dict(name=task["name"],group=group,n=int(mask.sum()),
                gain_per_customer=float(np.mean(p["nominal"][mask]-historical["historical_profit"][mask])),
                acceptance=float(p["acceptance"][mask].mean()),support_low=local_support[0],support_high=local_support[1],
                fraction_within_group_historical_90pct=float(np.mean((p["actions"][mask]>=local_support[0])&(p["actions"][mask]<=local_support[1])))))
    frame=pd.DataFrame(table)
    for i,row in frame.iterrows():
        counterpart=row['name'].replace('stein__','first_order__')
        ref=frame[frame.name==counterpart]
        frame.loc[i,'first_order_minus_selected_objective']=float(ref.iloc[0].objective-row.objective) if len(ref) else np.nan
    frame.to_csv(target/"comparison.csv",index=False)
    pd.DataFrame(group_rows).to_csv(target/"elasticity_comparison.csv",index=False)
    pd.DataFrame(dict(source_row_index=state["row_indices"],logged_action=logged,elasticity_group=groups,
        **{name:p['actions'] for name,p in policies.items()})).to_csv(target/"pricing_coordinates.csv",index=False)
    from scratch.generali_naive_optimization import HISTORICAL_COLOR, OPTIMIZED_COLOR
    plt.rcParams.update({"figure.titlesize":16,"axes.titlesize":14,"axes.labelsize":12,
        "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":10})
    main_phi=c["config"]["main_phi"]
    figures=target/"figures";figures.mkdir()
    main_tasks=[t for t in completed_tasks if t['estimator']=='stein' and (t['phi'] is None or t['phi']==main_phi)]
    curve_rows=[]
    edges=np.linspace(-10,20,31)
    def histogram(ax,actions,mask,label,color):
        counts=np.histogram(actions[mask]*100,edges)[0]
        ax.stairs(counts/mask.sum(),edges,fill=True,alpha=.45,color=color,label=label)
    for task in main_tasks:
        p=policies[task['name']]
        label='naive' if task['head'] is None else task['head']
        _,_,obj,_,_,_,_=load(output,task,gpu=False)
        grid=np.linspace(-.1,.2,121)
        curves={key:[] for key in ('nominal','acceptance','lower','upper') if key in p or key in ('nominal','acceptance')}
        for a in grid:
            parts=obj.parts(np.full(len(logged),a),state['X'])
            for key in curves:curves[key].append(float(parts[key].mean()))
            curve_rows.append(dict(method=label,action=a,**{key:curves[key][-1] for key in curves}))
        fig,(curve,hist)=plt.subplots(1,2,figsize=(10,3.1),constrained_layout=True)
        if 'lower' in curves:
            curve.fill_between(100*grid,curves['lower'],curves['upper'],color='C0',alpha=.2,label='Mean transferred band')
        curve.plot(100*grid,curves['nominal'],color='C0',label='Model prediction')
        curve.axhline(p['nominal'].mean(),color=OPTIMIZED_COLOR,linestyle='--',label='Selected allocation')
        curve.axhline(historical['historical_profit'].mean(),color=HISTORICAL_COLOR,linestyle=':',label='Historical prices')
        curve.set(xlabel='Price change (%)',ylabel='Mean predicted profit');curve.legend(loc='best')
        all_rows=np.ones(len(logged),dtype=bool)
        histogram(hist,logged,all_rows,'Historical',HISTORICAL_COLOR)
        histogram(hist,p['actions'],all_rows,'Optimized',OPTIMIZED_COLOR)
        hist.set(xlabel='Price change (%)',ylabel='Fraction per 1-point bin');hist.legend()
        fig.savefig(figures/f'{label}_profit_and_pricing.pdf',format='pdf');plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(10,3.1),constrained_layout=True,sharey=True)
        for i,ax in enumerate(axes):
            mask=groups==i
            histogram(ax,logged,mask,'Historical',HISTORICAL_COLOR)
            histogram(ax,p['actions'],mask,'Optimized',OPTIMIZED_COLOR)
            ax.set(title=('Low elasticity','Medium elasticity','High elasticity')[i],xlabel='Price change (%)',ylabel='Fraction per 1-point bin')
        axes[0].legend()
        fig.savefig(figures/f'{label}_elasticity_pricing.pdf',format='pdf');plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(target/'mean_curves.csv',index=False)
    main=frame[(frame.estimator=='stein')&(frame.phi.isna()|(frame.phi==main_phi))]
    main.to_csv(target/'main_text_comparison.csv',index=False)
    records.extend(appendix_tables(frame, c, target))
    write_json_atomic(target/'historical.json',dict(mean_profit=float(historical['historical_profit'].mean()),
        mean_acceptance=float(historical['historical_acceptance'].mean()),mean_price=float(logged.mean()),
        support_quantiles=[.05,.95],support_interval=support.tolist(),elasticity_cuts=cuts.tolist(),main_phi=main_phi))
    write_json_atomic(output/'collection.json',dict(status='partial' if missing else 'complete',completed=len(frame),expected=len(c['tasks']),
        missing=missing,recovered_selected=frame.loc[frame.artifact_status=='recovered_selected','name'].tolist(),
        report_source=file_record(Path(__file__)),new_optimization=False,
        contract=file_record(output/'contract.json'),inputs=records,
        outputs=[file_record(p) for p in sorted(target.rglob('*')) if p.is_file()]))
    print(main.to_string(index=False),flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refresh", action="store_true", help="Archive the previous report before replay")
    args = parser.parse_args()
    report_sweep(args.output, refresh=args.refresh)
