"""Replay the saved sigma=.01 policy into the three Generali chapter figures."""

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
from scratch import generali_naive_optimization as original


def report(variant, thesis):
    """Render saved predictions and policy actions without model queries or fitting."""
    variant, thesis = variant.resolve(), thesis.resolve()
    config = original._read(variant / "resolved_config.json")
    contract, state = original._load_state(variant, config)
    result = original._read(variant / "optimization/summary.json")
    original._checked(result["contract"])
    assert result["status"] == "complete" and config["optimizer"]["sigma"] == .01
    with np.load(original._checked(result["artifact"])) as saved:
        policy = dict(saved)
    np.testing.assert_array_equal(policy["row_indices"], state["row_indices"])
    np.testing.assert_equal(policy["nominal"].mean(), result["mean_profit"])
    assert len(state["row_indices"]) == 4999
    assert contract["training_rows_selected"] == 0
    output = variant / "chapter-figures"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Archive an existing chapter report before regenerating it.")
    output.mkdir(parents=True, exist_ok=True)
    grid, groups = state["grid"], state["groups"]
    edges = np.linspace(-.1, .2, 31)
    masks = [("All", np.ones(len(groups), dtype=bool)),
             *[(name, groups == i) for i, name in enumerate(("Low", "Medium", "High"))]]
    metrics, densities = [], []
    for group, mask in masks:
        gain = policy["nominal"][mask] - state["historical_profit"][mask]
        metrics.append({"group": group, "contexts": int(mask.sum()),
            "historical_mean_profit": state["historical_profit"][mask].mean(),
            "optimized_mean_profit": policy["nominal"][mask].mean(),
            "profit_increase_per_customer": gain.mean(), "profit_increase_total": gain.sum(),
            "mean_action": policy["actions"][mask].mean(), "maximum_action": policy["actions"][mask].max()})
        for label, actions in (("Historical", state["historical_actions"]), ("Optimized", policy["actions"])):
            counts = np.histogram(actions[mask], edges)[0]
            densities.extend({"group": group, "policy": label, "left": left, "right": right,
                "count": int(count), "density": density}
                for left, right, count, density in zip(edges[:-1], edges[1:], counts, original._density(actions[mask], edges)))
    with plt.rc_context(original.STYLE):
        fig, (curve, hist) = plt.subplots(1, 2, figsize=(8, 4.5), constrained_layout=True)
        curve.plot(grid, state["profit_curves"].mean(axis=1), label="Common-price prediction")
        curve.axhline(policy["nominal"].mean(), color=original.OPTIMIZED_COLOR, linestyle="--", label="Optimized policy mean")
        curve.axhline(state["historical_profit"].mean(), color=original.HISTORICAL_COLOR, linestyle=":", label="Historical policy mean")
        original._axis(curve, "Mean predicted profit", "Context-averaged profit")
        original._action_histogram(hist, edges, policy["actions"], state["historical_actions"])
        original._axis(hist, "Density", "Price changes (n = 4,999)")
        for ax in (curve, hist):
            ax.set_xlim(-.1, .2)
            ax.legend()
        fig.savefig(output / "naive_profit_and_pricing_sigma_001.pdf", format="pdf")
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(9.5, 7.5), constrained_layout=True)
        for column, (name, i) in enumerate(zip(("Low", "Medium", "High"), state["representatives"])):
            for row, (curves, optimized, historical, label) in enumerate((
                (state["acceptance_curves"], policy["acceptance"], state["historical_acceptance"], "Acceptance probability"),
                (state["profit_curves"], policy["nominal"], state["historical_profit"], "Predicted profit"))):
                ax = axes[row, column]
                actions = np.r_[grid, policy["actions"][i], state["historical_actions"][i]]
                values = np.r_[curves[:, i], optimized[i], historical[i]]
                # Ordering only renders the curve, never chooses a policy action.
                order = np.argsort(actions, kind="stable")
                ax.plot(actions[order], values[order], label=label)
                ax.scatter(policy["actions"][i], optimized[i], color=original.OPTIMIZED_COLOR,
                    label="Optimized price", zorder=5)
                ax.scatter(state["historical_actions"][i], historical[i], facecolors="none",
                    edgecolors=original.HISTORICAL_COLOR, marker="s", label="Historical price", zorder=4)
                original._axis(ax, label, f"{name} elasticity")
                ax.set_xlim(-.1, .2)
                ax.legend()
        fig.savefig(output / "naive_customer_curves_sigma_001.pdf", format="pdf")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.0), sharex=True, sharey=True, constrained_layout=True)
        for ax, (name, mask) in zip(axes, masks[1:]):
            original._action_histogram(ax, edges, policy["actions"][mask], state["historical_actions"][mask])
            original._axis(ax, "Density", f"{name} elasticity\n(n = {mask.sum():,})")
            ax.set_xlim(-.1, .2)
            ax.legend()
        fig.savefig(output / "naive_elasticity_distributions_sigma_001.pdf", format="pdf")
        plt.close(fig)
    pd.DataFrame(metrics).to_csv(output / "profit_comparison.csv", index=False)
    pd.DataFrame(densities).to_csv(output / "histogram_coordinates.csv", index=False)
    pdfs = sorted(output.glob("*.pdf"))
    pymupdf.TOOLS.set_small_glyph_heights(True)
    for path in pdfs:
        with pymupdf.open(path) as document:
            assert len(document) == 1 and not document[0].get_images()
            for block in document[0].get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        assert document[0].rect.contains(pymupdf.Rect(span["bbox"])), (path, span["text"])
    destination = thesis / "figures/12-01-generali-experiments"
    destination.mkdir(parents=True, exist_ok=True)
    copies = []
    for path in pdfs:
        target = destination / path.name
        if target.exists():
            raise FileExistsError(f"Refuse to overwrite existing thesis figure: {target}")
        shutil.copy2(path, target)
        assert file_record(path)["sha256"] == file_record(target)["sha256"]
        copies.append(file_record(target))
    shutil.copy2(Path(__file__), output / Path(__file__).name)
    shutil.copy2(Path(original.__file__), output / Path(original.__file__).name)
    write_json_atomic(output / "provenance.json", {
        "inputs": [result["contract"], contract["prepared"], result["artifact"], file_record(variant / "optimization/summary.json")],
        "sources": [file_record(p) for p in sorted(output.glob("*.py"))],
        "outputs": [file_record(p) for p in [*pdfs, *sorted(output.glob("*.csv"))]], "thesis_copies": copies,
        "cohort": "Exact saved 4999 held-out contexts; no training covariates", "sigma": .01,
        "new_optimization": False, "new_model_queries": False,
        "grouping": {"reference_action": contract["sensitivity_reference_action"], "step": .01,
            "definition": "Saved tertiles of absolute finite-difference acceptance sensitivity; saved median-sensitivity representatives"},
        "interpretation": "Historical and optimized profit evaluated with the same fixed model on the same 4999 rows. Budget-limited policy, no convergence claim. Distinct from the planned 20000-context OLS/WLS comparison."})
    print(pd.DataFrame(metrics).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", type=Path)
    parser.add_argument("thesis", type=Path)
    args = parser.parse_args()
    report(args.variant, args.thesis)
