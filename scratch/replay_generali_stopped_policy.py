"""Evaluate the last saved repository iterate after an explicit user stop."""

from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd

from experiments.provenance import file_record, save_arrays_atomic, write_json_atomic
from scratch import generali_naive_optimization as original


def replay(variant):
    variant = variant.resolve()
    stop = original._read(variant / "user_stop.json")
    index = original._read(Path(stop["index"]))
    for record in index["files"]:
        original._checked({"path": record["archive"], "sha256": record["sha256"], "bytes": record["bytes"]})
    archive = Path(stop["archive"]) / "optimization"
    contract, state = original._load_state(variant, original._read(variant / "resolved_config.json"))
    traces = [json.loads(line) for line in (archive / "trace.jsonl").read_text().splitlines()]
    checkpoint = traces[-1]
    assert checkpoint["step"] == stop["last_saved_iteration"]
    diagnostics = [json.loads(line) for line in (archive / "solver_trace.jsonl").read_text().splitlines()]
    matching = [row for row in diagnostics if row["nit"] == checkpoint["step"]]
    assert len(matching) == 1
    last_state = matching[0]
    theta = np.array(checkpoint["theta"])
    policy = original.SoftmaxPolicy(action_low=-.1, action_high=.2)
    actions = np.clip(policy.value(theta, state["X"]), -.1, .2)
    response = original._CachedTreeResponses(state["action_thresholds"],
        np.load(original._checked(contract["acceptance_cache"]), mmap_mode="r"), state["premium"], state["loss"])
    parts = response.evaluate(actions)
    np.testing.assert_allclose(parts["nominal"].mean(), -checkpoint["objective"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(parts["acceptance"].mean(), checkpoint["mean_acceptance"], rtol=0, atol=1e-14)
    models, _ = original._models(contract["config"], contract["models"])
    model = models["acceptance"].model
    model.n_jobs = 2
    model.get_booster().set_param({"nthread": 2})
    inputs = pd.DataFrame(state["model_inputs"], columns=contract["model_columns"])
    inputs["U"] = actions
    native = model.predict_proba(inputs)[:, 1].astype(float)
    np.testing.assert_array_equal(native, parts["acceptance"])
    np.testing.assert_array_equal(parts["nominal"], native * ((1 + actions) * state["premium"] - state["loss"]))
    destination = variant / "stopped-policy"
    if destination.exists():
        raise FileExistsError("The stopped policy replay already exists.")
    destination.mkdir()
    save_arrays_atomic(destination / "policy.npz", theta=theta, actions=actions, **parts,
        row_indices=state["row_indices"], theta_trace=np.array([row["theta"] for row in traces]))
    write_json_atomic(destination / "solver_last_state.json", {**last_state,
        "status": "stopped_by_user", "success": False,
        "message": "Stopped at user request; last complete callback state, not a returned solver result."})
    result = {"status": "stopped_by_user", "contract": file_record(variant / "contract.json"),
        "optimizer_entry": "Replay of optimization.Optimization.solve / SteinDifferenceGradient trace",
        "solver": {"steps": checkpoint["step"], "optimality": last_state["optimality"],
            "constraint_violation": last_state["constr_violation"], "success": False,
            "message": "Stopped at user request; last saved repository iterate."},
        "mean_profit": float(parts["nominal"].mean()), "mean_acceptance": float(native.mean()),
        "mean_action": float(actions.mean()), "feasible": bool(native.mean() >= contract["acceptance_floor"]),
        "exact_constraint_violation": max(0., contract["acceptance_floor"] - native.mean()),
        "artifact": file_record(destination / "policy.npz"), "trace": file_record(archive / "trace.jsonl"),
        "solver_trace": file_record(archive / "solver_trace.jsonl"),
        "solver_state": file_record(destination / "solver_last_state.json"),
        "source_checkpoint": {"step": checkpoint["step"], "elapsed_seconds": checkpoint["seconds"],
            "original_running_summary": file_record(archive / "summary.json"), "archive_index": file_record(Path(stop["index"]))},
        "replay_source": file_record(Path(__file__)),
        "verification": "Last recorded theta only; no optimization or best-iterate selection. Exact full-cohort native/cache acceptance and profit equality. Replayed means agree with the saved callback."}
    write_json_atomic(destination / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", type=Path)
    replay(parser.parse_args().variant)
