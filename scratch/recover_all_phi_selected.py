"""Validate a saved selected allocation after failure to save full action history.

No optimization or action selection occurs. Original incomplete artifacts remain
untouched; a separate recovery summary records the missing history explicitly.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.provenance import file_record, write_json_atomic
from scratch.generali_heldout_ols import _checked, _read
from scratch.generali_manuscript_mlp import _state
from scratch.generali_phi128_optimization import load, previous, ShardedMonotoneSplineCache


def recover(output, index):
    contract = _read(output / "contract.json")
    task = contract["tasks"][index]
    folder = output / "tasks" / task["name"]
    destination = folder / "summary.recovered.json"
    if destination.exists():
        raise FileExistsError(destination)
    base = _read(folder / "summary.json")
    assert base["status"] == "running"
    _checked(base["contract"])
    selected = _state(folder / "selected.npz")
    c, state, obj, _, inputs, rep, band = load(output, task, gpu=False)
    np.testing.assert_array_equal(selected["row_indices"], state["row_indices"])
    replay = obj.parts(selected["actions"], state["X"])
    for key in replay:
        np.testing.assert_allclose(selected[key], replay[key], atol=1e-10, rtol=1e-12)
    cache = ShardedMonotoneSplineCache(Path(c["config"]["spline_cache"]))
    np.testing.assert_allclose(selected["acceptance"],
        cache.acceptance(state["row_indices"], selected["actions"], pairwise=True), atol=1e-14, rtol=0.)
    previous.verify_band(obj, inputs, rep, band, _read(_checked(c["preprocessing"])), selected["actions"])
    assert selected["acceptance"].mean() >= c["acceptance_floor"]
    assert np.all((selected["actions"] >= -.1) & (selected["actions"] <= .2))
    import json
    trace = pd.DataFrame([json.loads(line) for line in (folder / "trace.jsonl").read_text().splitlines()])
    solver = _read(folder / "solver_final.json")
    assert len(trace) == solver["nit"] + 1
    objective = float(selected[task["objective"]].mean())
    feasible = trace[trace.mean_acceptance >= c["acceptance_floor"]]
    # Check the already saved selection against the scalar repository trace.
    np.testing.assert_allclose(objective, -feasible.objective.min(), atol=1e-10, rtol=0.)
    matching = feasible[feasible.objective == feasible.objective.min()]
    step = int(matching.iloc[0].step)
    np.testing.assert_allclose(selected["actions"].mean(), matching.iloc[0].mean_action, atol=1e-12, rtol=0.)
    historical = _state(_checked(c["response_state"]))
    metrics = dict(step=step, objective=objective,
        mean_profit=float(selected["nominal"].mean()), mean_acceptance=float(selected["acceptance"].mean()),
        mean_price=float(selected["actions"].mean()), fraction_ge_19pct=float(np.mean(selected["actions"] >= .19)),
        fraction_ge_19_9pct=float(np.mean(selected["actions"] >= .199)),
        gain_per_customer=float(np.mean(selected["nominal"] - historical["historical_profit"])))
    summary = dict(**{**base, "status": "recovered_selected"}, selected=metrics,
        selected_artifact=file_record(folder / "selected.npz"), independent_replay="passed",
        seconds=None, solve_seconds_from_trace=float(trace.iloc[-1].seconds),
        feasible=bool(trace.iloc[-1].mean_acceptance >= c["acceptance_floor"]),
        solver=dict(steps=solver["nit"], optimality=solver["optimality"], message=solver["message"]),
        recovery=dict(reason="User reported storage quota failure; full policy.npz and original completed summary are absent",
            missing=["policy.npz", "final action vector", "full action history", "end-to-end runtime"],
            original_files=[file_record(p) for p in sorted(folder.iterdir()) if p.is_file()],
            source=file_record(Path(__file__)), no_new_optimization=True))
    write_json_atomic(destination, summary)
    print(task["name"], metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    recover(args.output, args.index)
