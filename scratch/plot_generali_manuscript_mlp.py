"""Replay completed OLS/WLS policies and saved mean bands into thesis figures."""

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf

from experiments.provenance import file_record, write_json_atomic
from scratch.generali_heldout_ols import _checked, _read
from scratch.generali_manuscript_mlp import METHODS, _state
from scratch import generali_naive_optimization as naive


def report(output):
    """Render four vector figures using saved evaluations, without optimization."""
    output = Path(output)
    contract = _read(output/"contract.json")
    state = _state(_checked(contract["prepared"]))
    evaluation = _read(output/"evaluation_provenance.json")
    for item in evaluation["outputs"]:
        _checked(item)
    figures = output/"figures"
    if figures.exists():
        raise FileExistsError("Archive the prior report before regenerating figures.")
    figures.mkdir()
    masks = [("All", np.ones(len(state["X"]), dtype=bool)),
             *[(name, state["groups"] == i) for i,name in enumerate(("Low", "Medium", "High"))]]
    edges = np.linspace(-.1, .2, 31)
    metrics, histograms, curves, customers, sources = [], [], [], [], []
    titles = {"ols": "OLS", "wls-kappa-1.5": "WLS (κ = 1.5)"}
    with plt.rc_context(naive.STYLE):
        for method in METHODS:
            summary = _read(output/method/"optimization/summary.json")
            assert summary["status"] == "complete"
            policy = _state(_checked(summary["artifact"]))
            np.testing.assert_array_equal(policy["row_indices"], state["row_indices"])
            mean_curves = _state(output/method/"mean_curves.npz")
            sources.extend([file_record(output/method/"optimization/summary.json"), summary["artifact"]])
            for column,(group,mask) in enumerate(masks):
                gain = policy["nominal"][mask]-state["historical_profit"][mask]
                metrics.append({"method": method, "group": group, "n": int(mask.sum()),
                    "historical_mean_profit": state["historical_profit"][mask].mean(),
                    "optimized_mean_profit": policy["nominal"][mask].mean(),
                    "profit_increase_per_customer": gain.mean(), "profit_increase_total": gain.sum(),
                    "optimized_lower_mean": policy["lower"][mask].mean(),
                    "historical_mean_action": state["historical_actions"][mask].mean(),
                    "optimized_mean_action": policy["actions"][mask].mean(),
                    "minimum_action": policy["actions"][mask].min(), "maximum_action": policy["actions"][mask].max(),
                    "fraction_within_one_pp_of_boundary": np.mean((policy["actions"][mask] < -.09)|(policy["actions"][mask] > .19)),
                    "historical_acceptance": state["historical_acceptance"][mask].mean(),
                    "optimized_acceptance": policy["acceptance"][mask].mean()})
                for label,actions in (("Historical", state["historical_actions"]), ("Optimized", policy["actions"])):
                    counts = np.histogram(actions[mask], edges)[0]
                    histograms.extend({"method": method, "group": group, "policy": label,
                        "left": l, "right": r, "count": int(c), "density": c/(mask.sum()*(r-l))}
                        for l,r,c in zip(edges[:-1],edges[1:],counts))
                curves.extend({"method": method, "group": group, "action": a,
                    **{key:mean_curves[key][j,column] for key in ("nominal", "lower", "upper", "acceptance")}}
                    for j,a in enumerate(mean_curves["grid"]))
            customers.append(pd.DataFrame({"method": method, "source_row_index": state["row_indices"],
                "group": np.array(["Low", "Medium", "High"])[state["groups"]],
                "historical_action": state["historical_actions"], "optimized_action": policy["actions"],
                "historical_profit": state["historical_profit"], "optimized_profit": policy["nominal"],
                "optimized_lower": policy["lower"], "optimized_upper": policy["upper"]}))
            fig,(curve,hist) = plt.subplots(1,2,figsize=(8,4.5),constrained_layout=True)
            grid = mean_curves["grid"]
            curve.fill_between(grid,mean_curves["lower"][:,0],mean_curves["upper"][:,0],
                alpha=.2,color="C0",label="Mean transferred band")
            curve.plot(grid,mean_curves["nominal"][:,0],color="C0",label="Model prediction")
            curve.axhline(policy["nominal"].mean(),color=naive.OPTIMIZED_COLOR,linestyle="--",label="Optimized policy mean")
            curve.axhline(state["historical_profit"].mean(),color=naive.HISTORICAL_COLOR,linestyle=":",label="Historical policy mean")
            naive._axis(curve,"Mean predicted profit",titles[method]+": mean band")
            naive._action_histogram(hist,edges,policy["actions"],state["historical_actions"])
            naive._axis(hist,"Density","Price changes (n = 20,000)")
            for ax in (curve,hist):
                ax.set_xlim(-.1,.2)
                ax.legend()
            fig.savefig(figures/f"{method}_mean_band_and_pricing.pdf",format="pdf")
            plt.close(fig)
            fig,axes = plt.subplots(1,3,figsize=(9.5,4),sharex=True,sharey=True,constrained_layout=True)
            for ax,(group,mask) in zip(axes,masks[1:]):
                naive._action_histogram(ax,edges,policy["actions"][mask],state["historical_actions"][mask])
                naive._axis(ax,"Density",f"{group} elasticity\n(n = {mask.sum():,})")
                ax.set_xlim(-.1,.2)
                ax.legend()
            fig.savefig(figures/f"{method}_elasticity_pricing.pdf",format="pdf")
            plt.close(fig)
    pd.DataFrame(metrics).to_csv(output/"profit_comparison.csv",index=False)
    pd.DataFrame(histograms).to_csv(output/"histogram_coordinates.csv",index=False)
    pd.DataFrame(curves).to_csv(output/"mean_band_coordinates.csv",index=False)
    pd.concat(customers,ignore_index=True).to_csv(output/"customer_results.csv",index=False)
    pymupdf.TOOLS.set_small_glyph_heights(True)
    for path in figures.glob("*.pdf"):
        with pymupdf.open(path) as doc:
            assert len(doc) == 1 and not doc[0].get_images()
            for block in doc[0].get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        assert doc[0].rect.contains(pymupdf.Rect(span["bbox"])), (path,span["text"])
    thesis = Path(contract["config"]["baseline"]).parents[2]/"MEng-Thesis/figures/12-01-generali-experiments"
    copies = []
    for path in sorted(figures.glob("*.pdf")):
        target = thesis/path.name
        if target.exists():
            raise FileExistsError(target)
        shutil.copy2(path,target)
        assert file_record(path)["sha256"] == file_record(target)["sha256"]
        copies.append(file_record(target))
    shutil.copy2(Path(__file__),output/Path(__file__).name)
    write_json_atomic(output/"report_provenance.json", {"contract": file_record(output/"contract.json"),
        "inputs": sources+[file_record(output/"evaluation_provenance.json")],
        "source": file_record(output/Path(__file__).name), "thesis_copies": copies,
        "outputs": [file_record(p) for p in [*sorted(figures.glob("*.pdf")),*sorted(output.glob("*.csv"))]],
        "new_optimization": False, "new_model_queries": False,
        "interpretation": "Identical 20000 training covariates; held-out calibration. Mean band is the average of transferred customer endpoints, not a confidence interval for mean profit. Historical tails remain in all denominators."})
    print(pd.DataFrame(metrics).to_string(index=False),flush=True)
