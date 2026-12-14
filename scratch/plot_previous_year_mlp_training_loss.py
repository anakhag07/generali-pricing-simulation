"""Plot the saved previous-year MLP training objective without refitting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def record(path):
    path = path.resolve()
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def plot(output):
    contract_path = output / "contract.json"
    contract = json.loads(contract_path.read_text())
    config = contract["config"]
    destination = output / "training_loss_curves.pdf"
    provenance_path = output / "training_loss_curves_provenance.json"
    if destination.exists() or provenance_path.exists():
        raise FileExistsError("Archive existing plot artifacts before regeneration.")
    histories, inputs = {}, []
    for widths in config["architectures"]:
        architecture = "-".join(map(str, widths))
        for seed in config["replicates"]:
            folder = output / "tasks" / f"mlp-{architecture}-seed-{seed}"
            summary_path = folder / "summary.json"
            summary = json.loads(summary_path.read_text())
            assert summary["contract"]["sha256"] == record(contract_path)["sha256"]
            history_path = folder / "training_history.csv"
            assert record(history_path)["sha256"] == summary["artifacts"]["training_history.csv"]["sha256"]
            history = pd.read_csv(history_path)
            values = history[["step", "penalized_training_loss"]].to_numpy()
            assert np.isfinite(values).all() and (np.diff(values[:, 0]) > 0).all()
            histories[architecture, seed] = history
            inputs.extend([record(summary_path), record(history_path)])
    settings = {"font.size": 10, "axes.titlesize": 14, "axes.labelsize": 12,
                "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
                "figure.titlesize": 16, "font.weight": "normal", "axes.titleweight": "normal"}
    with plt.rc_context(settings):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        assert len(config["architectures"]) == len(axes.flat)
        for axis, widths in zip(axes.flat, config["architectures"]):
            architecture = "-".join(map(str, widths))
            for seed in config["replicates"]:
                history = histories[architecture, seed]
                line, = axis.plot(history.step, history.penalized_training_loss, label=f"Seed {seed}")
                np.testing.assert_array_equal(line.get_xdata(), history.step)
                np.testing.assert_array_equal(line.get_ydata(), history.penalized_training_loss)
            axis.set(title=architecture, xlabel="Repository optimizer iteration",
                     ylabel="Penalized training loss")
            axis.legend()
        fig.savefig(destination, format="pdf")
        plt.close(fig)
    provenance = {"source": record(Path(__file__)), "contract": record(contract_path),
                  "inputs": inputs, "figure": record(destination), "runs": len(histories),
                  "loss": "0.5 * mean standardized-residual squared error + 0.5 * weight_decay * sum of squared weights; biases unpenalized",
                  "weight_decay": config["training"]["weight_decay"],
                  "target_scale": contract["training_only_target_scale"],
                  "training_rows": contract["counts"]["fit"],
                  "interpretation": "Full recorded trajectories, including iterations after the validation-selected checkpoint. Dimensionless penalized objective, not MAE or profit-unit MSE.",
                  "validation": "All 12 history hashes and plotted coordinates checked. No refitting or optimizer call."}
    provenance_path.write_text(json.dumps(provenance, indent=2)+"\n")
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Completed previous-year MLP result folder")
    plot(parser.parse_args().output.resolve())
