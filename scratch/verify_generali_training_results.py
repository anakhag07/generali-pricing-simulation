"""Verify and compare saved training-covariate experiment artifacts without fitting."""

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import pymupdf


def verify(output):
    output = Path(output).resolve()
    contract = json.loads((output / "contract.json").read_text())
    config = contract["config"]
    assert contract["selected_rows"] == 530092
    assert contract["heldout_rows_selected"] == 0
    assert contract["observed_targets_loaded"] == []
    rows = pd.read_csv(output / "training_covariates.csv")
    reserved = pd.read_csv(output / "reserved_calibration_ids.csv")
    assert len(reserved) == 5000 and rows.split.eq("train").all()
    assert not rows.id.isin(reserved.id).any()
    checked = {}

    def check_records(value):
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                path = Path(value["path"])
                if str(path) not in checked:
                    digest = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
                    assert digest == value["sha256"], path
                    checked[str(path)] = digest
            for item in value.values():
                check_records(item)
        elif isinstance(value, list):
            for item in value:
                check_records(item)

    check_records(contract)
    with np.load(contract["prepared"]["path"]) as archive:
        state = {key: archive[key] for key in ("row_indices", "historical_actions", "historical_profit", "historical_acceptance", "groups")}
    np.testing.assert_array_equal(rows.source_row_index, state["row_indices"])
    np.testing.assert_equal(state["historical_acceptance"].mean(), contract["acceptance_floor"])
    edges = np.linspace(-.1, .2, 31)
    comparison = []
    for sigma in config["sigmas"]:
        summary = json.loads((output / f"sigma-{sigma:g}/optimization/summary.json").read_text())
        assert summary["status"] == "complete"
        check_records(summary)
        with np.load(summary["artifact"]["path"]) as archive:
            actions = archive["actions"]
            np.testing.assert_array_equal(archive["row_indices"], state["row_indices"])
            np.testing.assert_equal(archive["nominal"].mean(), summary["mean_profit"])
            np.testing.assert_equal(archive["acceptance"].mean(), summary["mean_acceptance"])
        assert np.all((actions >= -.1) & (actions <= .2))
        assert summary["feasible"] == (summary["mean_acceptance"] >= contract["acceptance_floor"])
        for folder, grouped in (("policy-distributions", False), ("elasticity-distributions", True)):
            hist = pd.read_csv(output / folder / "histogram_coordinates.csv")
            hist = hist[np.isclose(hist.sigma, sigma)]
            masks = [(name, state["groups"] == index) for index, name in enumerate(("Low", "Medium", "High"))] if grouped else [(None, np.ones(len(actions), dtype=bool))]
            for name, mask in masks:
                selected = hist[hist.elasticity_group.eq(name)] if grouped else hist
                for field, values in (("optimized_density", actions), ("historical_density", state["historical_actions"])):
                    expected = np.histogram(values[mask], edges)[0] / (mask.sum() * np.diff(edges))
                    np.testing.assert_allclose(selected[field], expected, rtol=1e-12, atol=1e-12)
        historical_mean = state["historical_profit"].mean()
        old_folder = output.parent if sigma == .05 else output.parent / "stein-perturbation-pilot" / f"sigma-{sigma:g}"
        old = json.loads((old_folder / "optimization/summary.json").read_text())
        check_records(old)
        with np.load(old["artifact"]["path"]) as archive:
            old_actions = archive["actions"]
        comparison.append({"sigma": sigma, "training_contexts": len(actions),
            "training_mean_action": actions.mean(), "training_fraction_at_least_019": np.mean(actions >= .19),
            "training_fraction_at_least_0199": np.mean(actions >= .199), "training_maximum_action": actions.max(),
            "training_mean_profit": summary["mean_profit"], "training_historical_mean_profit": historical_mean,
            "training_profit_gain": summary["mean_profit"] - historical_mean,
            "training_mean_acceptance": summary["mean_acceptance"], "training_acceptance_floor": contract["acceptance_floor"],
            "training_steps": summary["solver"]["steps"], "training_termination": summary["solver"]["message"],
            "training_optimality": summary["solver"]["optimality"],
            "heldout_contexts": len(old_actions), "heldout_mean_action": old_actions.mean(),
            "heldout_fraction_at_least_019": np.mean(old_actions >= .19), "heldout_maximum_action": old_actions.max()})
    for path in output.rglob("*provenance.json"):
        check_records(json.loads(path.read_text()))
    pdfs = sorted(output.rglob("*.pdf"))
    assert len(pdfs) == 7, pdfs
    pages = {}
    for path in pdfs:
        with pymupdf.open(path) as document:
            assert len(document) == 1 and not document[0].get_images()
            text = document[0].get_text()
            assert "Price change" in text or "Solver iteration" in text
            for block in document[0].get_text("dict")["blocks"]:
                if block["type"] == 0:
                    for line in block["lines"]:
                        for span in line["spans"]:
                            assert document[0].rect.contains(pymupdf.Rect(span["bbox"])), (path, span["text"])
            pages[str(path.relative_to(output))] = {"pages": len(document), "width": document[0].rect.width, "height": document[0].rect.height}
    table = pd.DataFrame(comparison)
    table.to_csv(output / "training_vs_saved_heldout.csv", index=False)
    report = {"checks": ["Recorded input/source/artifact hashes", "530092 training rows; zero held-out policy ID overlap", "No observed target or OOF columns", "Saved means, action bounds and exact acceptance floor", "All marginal and elasticity histogram coordinates", "Seven valid vector PDFs; all text within page bounds"],
        "checked_files": len(checked), "pdfs": pages,
        "interpretation": "Comparison replays earlier saved held-out policies only. New policies are not evaluated on reserved calibration covariates. Different cohorts, floors and fitted feature preprocessing prevent a sample-size-only interpretation.",
        "verification_source": {"path": str(Path(__file__).resolve()), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(table.to_string(index=False))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output)
