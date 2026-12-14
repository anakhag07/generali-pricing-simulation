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


def report_sweep(output):
    """Replay saved feasible iterates; main figures use only Stein allocations."""
    output=Path(output)
    c=_read(output/"contract.json")
    target=output/"report"
    if target.exists():
        raise FileExistsError(f"Preserve existing report: {target}")
    missing=[t["name"] for t in c["tasks"] if not (output/"tasks"/t["name"]/"summary.json").exists()]
    if missing:
        raise RuntimeError(f"Incomplete tasks: {missing}")
    target.mkdir()
    _,state,nominal,_,_,_,_=load(output,c["tasks"][0],gpu=False)
    historical=_state(_checked(c["response_state"]))
    logged=state["historical_actions"]
    support=np.quantile(logged,[.05,.95])
    center=np.full(len(logged),np.median(logged))
    sensitivity=np.abs(nominal.response.evaluate(center+.01)["acceptance"]-nominal.response.evaluate(center-.01)["acceptance"])/.02
    cuts=np.quantile(sensitivity,[1/3,2/3]);groups=np.digitize(sensitivity,cuts)
    policies,table,records,group_rows={ },[],[],[]
    for task in c["tasks"]:
        folder=output/"tasks"/task["name"]
        s=_read(folder/"summary.json")
        assert s["status"]=="complete" and s["contract"]["sha256"]==file_record(output/"contract.json")["sha256"]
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
        records.extend([file_record(folder/"summary.json"),s["selected_artifact"]])
        for group,mask in [("All",np.ones(len(logged),dtype=bool)),*[(label,groups==i) for i,label in enumerate(("Low","Medium","High"))]]:
            local_support=np.quantile(logged[mask],[.05,.95])
            group_rows.append(dict(name=task["name"],group=group,n=int(mask.sum()),
                gain_per_customer=float(np.mean(p["nominal"][mask]-historical["historical_profit"][mask])),
                acceptance=float(p["acceptance"][mask].mean()),support_low=local_support[0],support_high=local_support[1],
                fraction_within_group_historical_90pct=float(np.mean((p["actions"][mask]>=local_support[0])&(p["actions"][mask]<=local_support[1])))))
    frame=pd.DataFrame(table)
    for i,row in frame.iterrows():
        counterpart=row['name'].replace('stein__','first_order__')
        ref=frame[frame.name==counterpart].iloc[0]
        frame.loc[i,'first_order_minus_selected_objective']=ref.objective-row.objective
    frame.to_csv(target/"comparison.csv",index=False)
    pd.DataFrame(group_rows).to_csv(target/"elasticity_comparison.csv",index=False)
    pd.DataFrame(dict(source_row_index=state["row_indices"],logged_action=logged,elasticity_group=groups,
        **{name:p['actions'] for name,p in policies.items()})).to_csv(target/"pricing_coordinates.csv",index=False)
    from scratch.generali_naive_optimization import HISTORICAL_COLOR, OPTIMIZED_COLOR
    plt.rcParams.update({"figure.titlesize":16,"axes.titlesize":14,"axes.labelsize":12,
        "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":10})
    main_phi=c["config"]["main_phi"]
    figures=target/"figures";figures.mkdir()
    main_tasks=[t for t in c["tasks"] if t['estimator']=='stein' and (t['phi'] is None or t['phi']==main_phi)]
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
    write_json_atomic(target/'historical.json',dict(mean_profit=float(historical['historical_profit'].mean()),
        mean_acceptance=float(historical['historical_acceptance'].mean()),mean_price=float(logged.mean()),
        support_quantiles=[.05,.95],support_interval=support.tolist(),elasticity_cuts=cuts.tolist(),main_phi=main_phi))
    write_json_atomic(output/'collection.json',dict(status='complete',completed=len(frame),new_optimization=False,
        contract=file_record(output/'contract.json'),inputs=records,
        outputs=[file_record(p) for p in sorted(target.rglob('*')) if p.is_file()]))
    print(main.to_string(index=False),flush=True)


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
