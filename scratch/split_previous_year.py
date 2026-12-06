"""Create a reproducible, cell-preserving 80/20 split for phi development only."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.dataset_metadata import (  # noqa: E402
    CALIBRATION_DATASET_PATH, DATASET_PATH, HELDOUT_PREV_YEAR_DATASET_PATH,
    USED_X_COLS,
)


def record(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest, "bytes": path.stat().st_size}


def split_previous_year(source, output, split_seed, references):
    """Split unique policy IDs before filtering; never parse/rewrite source cells."""
    if output.exists():
        raise FileExistsError(f"Refuse to overwrite split: {output}")
    source_record = record(source)
    with source.open(encoding="utf-8", newline="") as handle:
        header, *rows = csv.reader(handle, delimiter=";")
    if len(rows) < 2 or len(set(header)) != len(header) or any(len(r) != len(header) for r in rows):
        raise ValueError("Require at least two rows and a consistent, unique-column CSV schema.")
    ids = np.array([row[header.index("id")] for row in rows])
    if any(not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Require nonmissing unique policy IDs; repeated IDs need a grouped split.")
    reference_records = {}
    for name, path in references.items():
        reference_ids = pd.read_csv(path, sep=";", usecols=["id"], dtype=str)["id"]
        reference_id_set = set(reference_ids)
        overlap = sum(pid in reference_id_set for pid in ids)
        if overlap:
            raise ValueError(f"Previous-year IDs overlap {name}: {overlap}")
        reference_records[name] = {**record(path), "shared_previous_year_ids": overlap}

    # This dedicated seed owns only phi train/test membership, independently of
    # later initialization, inner validation, bootstrap and optimization streams.
    rng = np.random.Generator(np.random.PCG64(split_seed))
    test_rows = math.ceil(0.2 * len(rows))
    is_test = np.zeros(len(rows), dtype=bool)
    is_test[rng.permutation(len(rows))[:test_rows]] = True
    labels = np.where(is_test, "test", "train")
    frame = pd.read_csv(source, sep=";", low_memory=False)
    complete = frame[list(USED_X_COLS) + ["U"]].notna().all(axis=1).to_numpy()
    counts = {}
    output.mkdir(parents=True)
    for name in ("train", "test"):
        positions = np.flatnonzero(labels == name)
        destination = output / f"{name}.csv"
        with destination.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter=";", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows[i] for i in positions)
        # Compare all exported string cells, including blanks and decimal commas.
        with destination.open(encoding="utf-8", newline="") as handle:
            exported_header, *exported_rows = csv.reader(handle, delimiter=";")
        if exported_header != header or exported_rows != [rows[i] for i in positions]:
            raise AssertionError("Split export changed source cells.")
        counts[name] = {
            "rows": len(positions), "complete_model_inputs_and_action": int(complete[positions].sum()),
            "missing_model_inputs_or_action": int((~complete[positions]).sum()),
        }
    with (output / "assignments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["source_row_index", "id", "split"])
        writer.writerows((i, pid, label) for i, (pid, label) in enumerate(zip(ids, labels)))
    if record(source) != source_record:
        raise AssertionError("Source changed during splitting.")
    manifest = {
        "purpose": "Previous-year phi representation development; no fit or optimization performed.",
        "source": source_record, "driver": record(Path(__file__)), "references": reference_records,
        "split_seed": split_seed, "seed_stream": "phi_previous_year_train_test",
        "algorithm": "NumPy PCG64 permutation; first ceil(0.2*n) rows test; export in source order",
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "test_fraction_requested": 0.2, "source_rows": len(rows), "counts": counts,
        "stratified": False, "filtered_rows": 0, "train_test_shared_ids": 0,
        "validation": {"all_exported_cells_equal_source": True, "source_hash_unchanged": True,
                       "unique_nonmissing_policy_ids": True, "every_row_assigned_once": True},
        "artifacts": {name: record(output / name) for name in ("train.csv", "test.csv", "assignments.csv")},
        "usage": [
            "Use inner validation or cross-validation within train for architecture selection and early stopping.",
            "Reserve test for final phi assessment; repeated selection on test makes it validation data.",
            "Fit preprocessing on train only. Retain this membership when handling missing values.",
            "Y_G_Loss retains decimal commas; observed-versus-predicted provenance remains unverified.",
            "Calibration held_out rows are reserved for fitting residual heads and bootstrap bands after phi freezes.",
            "Policy-ID disjointness does not establish customer-level independence or base-model training exclusion.",
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HELDOUT_PREV_YEAR_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT.parent / "results/calibration-inputs-eda/previous-year-split")
    parser.add_argument("--split-seed", type=int, default=20261205)
    args = parser.parse_args()
    result = split_previous_year(args.source, args.output_dir, args.split_seed,
                                 {"original_2023": DATASET_PATH, "calibration_2023": CALIBRATION_DATASET_PATH})
    print(json.dumps({"output_dir": str(args.output_dir), "split_seed": result["split_seed"],
                      "counts": result["counts"]}, indent=2))


if __name__ == "__main__":
    main()
