import numpy as np
import pytest

from experiments.envelopes.feature_wild import WildFeatureDesign, feature_band_components, full_design_weights
from optimization import Optimization, SteinDifferenceGradient
from scratch.generali_manuscript_mlp import _FrozenMLPBand, _LowerObjective
from scratch.generali_naive_optimization import _CachedTreeResponses
from scratch.generali_residual_basis_study import _Basis


def test_full_design_weights_are_coordinate_invariant_and_obey_bound():
    rng = np.random.default_rng(26)
    phi = np.column_stack((np.ones(200), rng.normal(size=(200, 5))))
    phi[-1, 1:] *= 20
    w, diag = full_design_weights(phi, 1.5)
    transformed = phi@rng.normal(size=(6, 6))
    w2, _ = full_design_weights(transformed, 1.5)
    np.testing.assert_allclose(w, w2, rtol=1e-11, atol=1e-12)
    leverage = np.einsum('ij,ji->i', phi, np.linalg.solve(phi.T@phi, phi.T))
    np.testing.assert_allclose(w, np.minimum(1., 1.5*6/200/leverage))
    assert WildFeatureDesign(phi, weights=w).leverage.max() <= diag['weighted_leverage_bound']+1e-12
    assert 0 < diag['information_retention'] <= 1
    assert w[-1] < .1


@pytest.mark.parametrize('kappa', [0, -1, np.inf, np.nan])
def test_invalid_kappa(kappa):
    with pytest.raises(ValueError):
        full_design_weights(np.ones((4, 1)), kappa)


def test_exact_frozen_mlp_and_repository_stein_gradient():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(80, 3))
    weights = (rng.normal(size=(4, 5)), rng.normal(size=5), rng.normal(size=(5, 5)), rng.normal(size=5))
    basis = _Basis('mlp', np.array([1., 2., 3., .08]), np.array([2., 3., 4., .1]), hidden=5,
                   weights=weights, feature_mean=np.zeros(6), feature_scale=np.ones(6))
    a = rng.uniform(-.2, .3, len(x))
    phi = basis.evaluate(np.column_stack((x, a)))
    w, _ = full_design_weights(phi, 1.5)
    d = WildFeatureDesign(phi, weights=w)
    y = rng.normal(size=len(x))
    beta = d.fit(y)
    signs = 2*rng.integers(0, 2, size=(9, len(x)))-1
    errors, stats = d.bootstrap_errors(y-phi@beta, signs)
    for i in range(len(signs)):
        refit = np.linalg.lstsq(np.sqrt(w)[:, None]*phi,
            np.sqrt(w)*(phi@beta+(y-phi@beta)*signs[i]), rcond=None)[0]
        np.testing.assert_allclose(refit-beta, errors[i], atol=1e-10)
    band = _FrozenMLPBand(x, basis, beta, d.triangular, stats.max())
    np.testing.assert_allclose(band.features(a), phi, atol=1e-14)
    direct = feature_band_components(phi, beta, d.triangular, stats.max())
    for key in direct:
        np.testing.assert_allclose(band.components(a)[key], direct[key], atol=1e-11)
    response = _CachedTreeResponses(np.array([.08], dtype=np.float32),
        np.vstack((np.full(len(x), .9), np.full(len(x), .8))), np.full(len(x), 100), np.full(len(x), 50))
    config = {'action_bounds': [-.1, .2], 'optimizer': {'sigma': .01, 'n_grad_samples': 5, 'perturbation_space': 'u'}}
    obj = _LowerObjective(response, band, x, config, .8, np.random.default_rng(12))
    opt = Optimization(obj, x, SteinDifferenceGradient(), t_steps=1, n_grad_samples=5,
                       sigma=.01, perturbation_space='u', gradient_rng=np.random.default_rng(11))
    theta = np.zeros(4)
    fast = opt.gradient.theta_grad(opt, theta, opt._full_indices)
    # Replay the identical perturbations through independent direct feature/QR formulas.
    def direct_batch(x, actions):
        pieces = feature_band_components(basis.evaluate(np.column_stack((x, actions))), beta, d.triangular, stats.max())
        return -response.evaluate(actions)['nominal']+pieces['radius_lower']
    obj._value_batch = direct_batch
    opt.rng = np.random.default_rng(11)
    slow = opt.gradient.theta_grad(opt, theta, opt._full_indices)
    np.testing.assert_allclose(fast, slow, rtol=1e-9, atol=1e-10)
