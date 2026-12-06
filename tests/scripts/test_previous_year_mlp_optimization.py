import json
from pathlib import Path

import numpy as np
import pytest
import pandas as pd
from types import SimpleNamespace
from scipy.interpolate import PchipInterpolator

from experiments.envelopes.feature_wild import WildFeatureDesign, feature_band_components
from optimization import Optimization, SteinDifferenceGradient
from scratch.generali_manuscript_mlp import _LowerObjective
from scratch.generali_previous_year_mlp import frozen_features
from scratch.generali_previous_year_mlp_optimization import FrozenBand, SuppliedResponses, compatible_wrapper_probabilities, curve_churn, fit_band, tasks, task_name


def fixture(widths):
    rng = np.random.default_rng(735)
    n, d, index = 100, 14, 10
    inputs = rng.normal(size=(n, d))
    theta = np.concatenate([np.r_[rng.normal(size=a*b)/np.sqrt(a), rng.normal(size=b)]
                            for a, b in zip([d, *widths], [*widths, 1])])
    rep = dict(theta=theta, widths=np.asarray(widths), feature_mean=np.zeros(widths[-1]+1), feature_scale=np.ones(widths[-1]+1))
    pre = dict(numeric=[*[f"x{i}" for i in range(index)], "U"], mean=[0.]*index+[.07], scale=[1.]*index+[.08])
    phi = frozen_features(theta, inputs, widths)
    y = rng.normal(size=n)
    signs = 2*rng.integers(0, 2, size=(19, n))-1
    band = fit_band(phi, y, np.ones(n), signs, .05)
    return inputs, rep, pre, band


@pytest.mark.parametrize("widths", [[5, 4], [8, 6, 4], [9, 8, 6, 4]])
def test_encoded_action_is_not_last_column_and_arbitrary_depth(widths):
    inputs, rep, pre, saved = fixture(widths)
    band = FrozenBand(inputs, rep, pre, saved)
    actions = np.linspace(-.3, .5, len(inputs))
    direct_inputs = inputs.copy(); direct_inputs[:, 10] = (actions-.07)/.08
    phi = frozen_features(rep["theta"], direct_inputs, widths)
    np.testing.assert_allclose(band.features(actions), phi, atol=2e-15)
    expected = feature_band_components(phi, saved["beta"], saved["triangular"], saved["critical"])
    for key in expected:
        np.testing.assert_allclose(band.components(actions)[key], expected[key], atol=1e-10)


def test_saved_polynomial_tails_fallback_and_probability_order():
    spline = PchipInterpolator([0., .1, .2], [.1, .3, .8])
    curve = dict(c=spline.c.tolist(), x=spline.x.tolist(), x_min=0., x_max=.2, p_min=.1, p_max=.8, slope_p=2.)
    actions = np.array([-.1, 0., .05, .1, .15, .2, .3, 1.])
    expected = np.where(actions < 0, .1, np.where(actions > .2, np.clip(.8+2*(actions-.2), 0, 1), np.clip(spline(actions), 0, 1)))
    np.testing.assert_allclose(curve_churn(curve, actions), expected, atol=1e-14)
    table = np.array([[.9, .8], [.7, .6]], dtype=np.float32)
    response = SuppliedResponses(np.array([.1], dtype=np.float32), table, [100, 100], [50, 50], ["cached", "other"], {"cached": curve})
    for a in (-.2, .05, .1, .4):
        parts = response.evaluate(a)
        assert parts["acceptance"][0] == pytest.approx(1.-curve_churn(curve, a))
        assert parts["acceptance"][1] == table[int(np.float32(a) >= np.float32(.1)), 1]
        np.testing.assert_allclose(parts["nominal"], parts["acceptance"]*((1+a)*100-50))
    np.testing.assert_array_equal(table, np.array([[.9, .8], [.7, .6]], dtype=np.float32))


def test_full_design_bootstrap_independent_refits_and_stein_gradient():
    inputs, rep, pre, saved = fixture([8, 6, 4])
    band = FrozenBand(inputs, rep, pre, saved)
    n = len(inputs)
    response = SuppliedResponses(np.array([.08], dtype=np.float32), np.array([np.full(n, .9), np.full(n, .8)]),
                                np.full(n, 100.), np.full(n, 50.), np.arange(n), {})
    x = inputs[:, :3].copy()
    config = {"action_bounds": [-.1, .2], "optimizer": {"sigma": .01, "n_grad_samples": 5, "perturbation_space": "u"}}
    obj = _LowerObjective(response, band, x, config, .8, np.random.default_rng(12))
    opt = Optimization(obj, x, SteinDifferenceGradient(), t_steps=1, n_grad_samples=5, sigma=.01,
                       perturbation_space="u", gradient_rng=np.random.default_rng(11))
    theta = np.zeros(4)
    actual = opt.gradient.theta_grad(opt, theta, opt._full_indices)
    def direct(x, a):
        z = inputs.copy(); z[:, 10] = (a-.07)/.08
        phi = frozen_features(rep["theta"], z, rep["widths"].tolist())
        pieces = feature_band_components(phi, saved["beta"], saved["triangular"], saved["critical"])
        return -response.evaluate(a)["nominal"]+pieces["radius_lower"]
    obj._value_batch = direct; opt.rng = np.random.default_rng(11)
    np.testing.assert_allclose(actual, opt.gradient.theta_grad(opt, theta, opt._full_indices), rtol=1e-9, atol=1e-10)
    # A weighted fit and every wild replicate use the same fixed full design.
    phi = frozen_features(rep["theta"], inputs, rep["widths"].tolist())
    weights = np.linspace(.1, 1., n); target = np.sin(np.arange(n)); signs = np.where(np.arange(7*n).reshape(7,n)%3, 1, -1)
    fitted = fit_band(phi, target, weights, signs, .05)
    for sign, error in zip(signs, fitted["bootstrap_errors"]):
        refit = np.linalg.lstsq(np.sqrt(weights)[:, None]*phi,
            np.sqrt(weights)*(phi@fitted["beta"]+fitted["residuals"]*sign), rcond=None)[0]
        np.testing.assert_allclose(refit-fitted["beta"], error, atol=1e-10)


def test_exactly_50_paired_primary_tasks():
    config = json.loads((Path(__file__).parents[2]/"scratch/generali_previous_year_mlp_optimization.json").read_text())
    items = tasks(config)
    assert len(items) == len(set(map(task_name, items))) == 50
    assert sum(t["method"] == "naive" for t in items) == 2
    assert [(t["phi"], t["method"]) for t in items[:25]] == [(t["phi"], t["method"]) for t in items[25:]]


def test_numpy2_scalar_compatibility_keeps_wrapper_dispatch_and_order():
    wrapper = SimpleNamespace(_curves={"cached": lambda u: np.full_like(u, .2)}, _u_col="U",
        _raw_predict_proba=lambda frame: np.tile([.6, .4], (len(frame), 1)))
    frame = pd.DataFrame({"id": ["cached", "raw"], "U": [.1, .2]}, index=[9, 7])
    np.testing.assert_allclose(compatible_wrapper_probabilities(wrapper, frame), [[.8, .2], [.6, .4]])
    np.testing.assert_array_equal(compatible_wrapper_probabilities(wrapper, frame.drop(columns="id")), [[.6, .4], [.6, .4]])
    wrapper._curves = {}
    np.testing.assert_array_equal(compatible_wrapper_probabilities(wrapper, frame), [[.6, .4], [.6, .4]])
