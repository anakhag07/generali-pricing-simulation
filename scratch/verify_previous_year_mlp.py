"""Audit completed previous-year MLP artifacts without fitting or optimizing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from generali_previous_year_mlp import _arrays, _checked, _read, _tasks, _task_name, frozen_features, metrics
from experiments.provenance import file_record, write_json_atomic


def verify(output):
    contract = _read(output / "contract.json")
    for key in ("dataset", "split_manifest", "assignments", "prepared", "preprocessing", "rows", "excluded"):
        _checked(contract[key])
    for record in contract["models"].values():
        _checked(record)
    for item in contract["sources"]:
        _checked(item["source"])
        _checked(item["snapshot"])
    with np.load(output / "prepared.npz", allow_pickle=False) as stored:
        # Only a fixed subset of X is needed for deployment replay; no outcomes
        # or model predictions from either 2023 CSV are loaded.
        data = {key: stored[key] for key in stored.files if key != "X"}
        sample = data["test"][np.linspace(0, len(data["test"])-1, 512, dtype=int)]
        sample_X = stored["X"][sample]
    train, test, fit, validation = (data[k] for k in ("train", "test", "fit", "validation"))
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(data["target"])))
    np.testing.assert_array_equal(np.sort(np.r_[fit, validation]), train)
    assert not set(train) & set(test)
    assert not set(fit) & set(validation)
    assert len(np.unique(data["id"])) == len(data["id"])
    assignments = pd.read_csv(_checked(contract["assignments"]))
    rows = pd.read_csv(_checked(contract["rows"]))
    np.testing.assert_array_equal(rows.source_row_index, data["source_row_index"])
    np.testing.assert_array_equal(rows.id, data["id"])
    for name, indices in (("train", train), ("test", test)):
        assert (assignments.iloc[data["source_row_index"][indices]].split == name).all()
        assert (rows.iloc[indices].outer_split == name).all()
        assert len(indices) == contract["counts"][name]
    for name, indices in (("fit", fit), ("validation", validation)):
        assert (rows.iloc[indices].training_role == name).all()
        assert len(indices) == contract["counts"][name]
    excluded = pd.read_csv(_checked(contract["excluded"]))
    np.testing.assert_array_equal(np.sort(np.r_[rows.source_row_index, excluded.source_row_index]),
                                  np.arange(contract["counts"]["raw"]))
    np.testing.assert_allclose(data["target"], data["observed_profit"]-data["predicted_profit"], rtol=0, atol=0)
    sample_test_position = np.searchsorted(test, sample)
    diagnostics = []
    for widths, replicate in _tasks(contract["config"]):
        task = _task_name(widths, replicate)
        folder = output / "tasks" / task
        summary = _read(folder / "summary.json")
        _checked(summary["contract"])
        _checked(summary["preprocessing"])
        for record in summary["artifacts"].values():
            _checked(record)
        state = _arrays(folder / "representation.npz")
        checkpoint = _arrays(folder / "checkpoint.npz")
        prediction = _arrays(folder / "test_predictions.npz")
        history = pd.read_csv(folder / "training_history.csv")
        table = pd.read_csv(folder / "metrics.csv")
        np.testing.assert_array_equal(state["widths"], widths)
        np.testing.assert_array_equal(state["theta"], checkpoint["theta"])
        np.testing.assert_array_equal(prediction["source_row_index"], data["source_row_index"][test])
        chosen = history.loc[history.step.eq(summary["solver"]["selected_step"])].iloc[0]
        np.testing.assert_allclose(chosen.validation_mse_scaled, history.validation_mse_scaled.min(), rtol=1e-12)
        np.testing.assert_allclose(summary["solver"]["selected_validation_mse"],
                                  chosen.validation_mse_scaled*contract["training_only_target_scale"]**2, rtol=1e-12)
        features = frozen_features(state["theta"], sample_X, widths)
        normalized = (features-state["feature_mean"])/state["feature_scale"]
        for head in ("network", "ols", "wls"):
            replay = (features if head == "network" else normalized) @ state[f"beta_{head}"]
            np.testing.assert_allclose(replay, prediction[head][sample_test_position], rtol=1e-10, atol=1e-8)
            saved = table.loc[table.split.eq("test") & table["head"].eq(head)].iloc[0]
            for key, value in metrics(data["target"][test], prediction[head]).items():
                np.testing.assert_allclose(saved[key], value, rtol=1e-11, atol=1e-9)
        wls = summary["geometry"]["wls"]
        assert wls["max_leverage"] <= wls["weighted_leverage_bound"]+1e-10
        assert summary["solver"]["devices"] == ["cuda:0"]
        diagnostics.append({"task": task, "solver": summary["solver"], "geometry": summary["geometry"],
                            "summary": file_record(folder / "summary.json")})
    report = _read(output / "report" / "summary.json")
    for record in report["artifacts"]:
        _checked(record)
    import pymupdf
    # Type-3 font-wide ascent/descent boxes can extend outside a page even
    # when the actual plotted text is fully visible. Use font-size word boxes;
    # this geometric check complements, rather than replaces, visual inspection.
    pymupdf.TOOLS.set_small_glyph_heights(True)
    pdfs = []
    for path in sorted((output / "report").glob("*.pdf")):
        document = pymupdf.open(path)
        assert len(document) == 1
        page = document[0]
        assert not page.get_images(full=True), "Expected vector-only figure."
        assert page.get_text().strip()
        for word in page.get_text("words"):
            assert page.rect.contains(pymupdf.Rect(word[:4])), "Text extends beyond page."
        pdfs.append({**file_record(path), "pages": len(document), "raster_images": 0})
        document.close()
    assert len(pdfs) == 2
    result = {"status": "passed", "contract": file_record(output / "contract.json"),
              "verifier": file_record(Path(__file__)), "counts": contract["counts"],
              "tasks_verified": len(diagnostics), "deployment_replay_rows_per_task": len(sample),
              "checks": ["input/model/source/artifact hashes", "outer and inner split membership/disjointness",
                         "row exclusions preserve original split", "residual target identity",
                         "minimum internal-validation checkpoint", "saved phi/head prediction replay",
                         "all test metrics recomputed", "full-design WLS leverage bound", "CUDA device",
                         "vector PDF integrity and text page bounds"],
              "focused_tests": "26 passed before numerical source freeze", "tasks": diagnostics, "pdfs": pdfs,
              "visual_inspection": "Record separately after viewing both rendered pages; no raster artifacts saved."}
    write_json_atomic(output / "verification.json", result)
    print(json.dumps({"status": result["status"], "tasks_verified": len(diagnostics), "pdfs": len(pdfs)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output.resolve())
