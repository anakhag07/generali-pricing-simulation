"""Runtime artifact cleanup preserves separately supplied calibration models."""

import importlib.util
from pathlib import Path


def test_prune_preserves_calibration_models(tmp_path):
    source = Path(__file__).resolve().parents[2] / "scripts/prepare_runtime_model_artifacts.py"
    spec = importlib.util.spec_from_file_location("prepare_runtime_artifacts", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = tmp_path / "xgb/acceptance.pkl"
    calibration = tmp_path / "calibration-xgb/acceptance_model_xgb_calib_split.pkl"
    smoothing = tmp_path / "calibration-xgb/acceptance-smoothed-monotone-spline.pkl"
    stale = tmp_path / "obsolete/export.pkl"
    for path in [runtime, calibration, smoothing, stale]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())

    module._prune(tmp_path, {runtime})

    assert runtime.read_bytes() == runtime.name.encode()
    assert calibration.read_bytes() == calibration.name.encode()
    assert smoothing.read_bytes() == smoothing.name.encode()
    assert not stale.parent.exists()
