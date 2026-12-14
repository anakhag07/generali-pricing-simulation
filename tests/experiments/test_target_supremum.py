"""Independent mathematical checks for the quartic target-supremum revision."""

import json
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as pol
import pytest

from experiments.envelopes.contextual_polynomial import (
    TotalDegreeBasis, synthetic_values, FiberObjective, solve_fibers,
    optimize_lower, fiber_geometry, fiber_coverage, _poly)
from experiments.envelopes.contextual_study import _environment, _designs, load_contextual_manifest
from experiments.envelopes.feature_wild import WildFeatureDesign
from experiments.envelopes.target_supremum import PolynomialTargetSupremum, polynomial_ratio_supremum
from experiments.envelopes.quadratic import nonnegative_on_real_line
from experiments.offline_bootstrap_math import strict_conjunction_empty

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = {'t_steps': 300, 'gradient_tolerance': 1e-8, 'ftol': 1e-14,
            'global_gap_tolerance': 1e-6, 'starts': [-.5, 0., .5]}


@pytest.fixture
def config():
    p = json.loads((ROOT/'manifests/synthetic-manuscript-target-supremum.json').read_text())
    p.update(n=400, evaluation_contexts=12, repetitions=1)
    p['bootstrap']['B'] = 19
    return p


def test_explicit_cubic_residual_and_full_feature_recovery(config):
    s = _environment(config)
    r = s['actions']-s['x'][:, 0]
    f, fh, g = synthetic_values(s['x'], s['actions'], quartic=True)
    np.testing.assert_allclose(f, -r*r-6.25*r**4)
    np.testing.assert_allclose(fh, -(r-.2)**2-6.25*(r-.2)**4+.05, atol=1e-13)
    assert s['features'].shape == (400, 35)
    basis = TotalDegreeBasis(s['x'], s['actions'], 3, quartic=True)
    design = WildFeatureDesign(s['features'])
    beta = design.fit(g)
    q = np.linspace(-3, 3, len(s['evaluation_x']))
    query = basis.evaluate(s['evaluation_x'], s['evaluation_x'][:, 0]+q)
    np.testing.assert_allclose(query@beta, -.6*q+1.5*q*q-5*q**3, atol=2e-10)
    np.testing.assert_allclose(np.einsum('npj,nj->np', s['mapping'], q[:, None]**np.arange(4)), query, atol=1e-10)


def test_assignments_pairing_and_conditional_variance(config):
    s = _environment(config)
    again = _environment(config)
    for name in s:
        np.testing.assert_array_equal(s[name], again[name])
    assert not np.array_equal(s['evaluation_x'], s['x'][:12])
    for name in config['noise_settings']:
        np.testing.assert_allclose(np.mean(s[f'sigma_{name}']**2), .0595)
    high = s['high_leverage_rows']
    assert len(high) == config['n']//20
    assert s['full_leverage'][high].min() >= np.delete(s['full_leverage'], high).max()
    assert len(s['random_high_rows']) == len(high)
    designs, diag = _designs(config, s)
    for name, (d, _) in designs.items():
        assert d.design.shape[1] == 35
        assert 0 < diag[name]['information_retention'] <= 1+1e-12


@pytest.mark.parametrize('p,d,expected', [
    ([0.], [1., 0., 1.], 0.),
    ([0., 1.], [1., 0., 1.], 1.),
    ([1.], [1., 0., 1.], 1.),
    ([1., 0., 1.], [1., 0., 2., 0., 1.], 1.),
    ([0., 1.], [1., 0., 3., 0., 3., 0., 1.], 2/np.sqrt(27)),
])
def test_supremum_tails_constants_and_finite_stationary_points(p, d, expected):
    got, _ = polynomial_ratio_supremum(p, d)
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_pruning_matches_exhaustive_and_independent_sign_certificates(config):
    s = _environment(config)
    design = WildFeatureDesign(s['features'])
    geometry = PolynomialTargetSupremum(s['mapping'], design.triangular)
    z = np.random.default_rng(config['seeds']['observations']).normal(size=config['n'])
    y = synthetic_values(s['x'], s['actions'], quartic=True)[2]+s['sigma_high_leverage_variance']*z
    beta = design.fit(y)
    residual = y-design.design@beta
    signs = 2*np.random.default_rng(config['seeds']['method']).integers(0, 2, size=(5, config['n']))-1
    errors, ellipsoid = design.bootstrap_errors(residual, signs)
    fast, info = geometry.statistics(errors)
    full, _ = geometry.statistics(errors, prune=False)
    np.testing.assert_allclose(fast, full, rtol=1e-12, atol=1e-12)
    assert np.all(fast <= ellipsoid+1e-10)
    assert info['fibers_checked'] <= info['fibers_total']
    coefficients = np.einsum('bp,npk->bnk', errors, geometry.mapping)
    for i in range(3):
        for j in range(3):
            p, d = coefficients[i, j], geometry.denominator[j]
            q, _ = polynomial_ratio_supremum(p, d)
            deficit = pol.polysub((q+1e-6)**2*d, pol.polymul(p, p))
            assert nonnegative_on_real_line(_poly(deficit))
            too_small = pol.polysub(max(0, q-1e-6)**2*d, pol.polymul(p, p))
            assert not nonnegative_on_real_line(_poly(too_small))


def test_quartic_repository_actions_gradients_and_global_gap(config):
    for oracle, expected in [(True, 0.), (False, .2)]:
        objective = FiberObjective(np.zeros(3), oracle=oracle, quartic=True)
        actions, _ = solve_fibers(objective, .25, SETTINGS)
        np.testing.assert_allclose(actions, expected, atol=1e-8)
    s = _environment(config)
    design = WildFeatureDesign(s['features'])
    fitted = np.tile([0., -.6, 1.5, -5.], (3, 1))
    squared = .2*fiber_geometry(s['mapping'][:3], design.triangular)
    obj = FiberObjective(np.zeros(3), fitted, squared, quartic=True)
    r = np.array([-.13, .04, .31])
    np.testing.assert_allclose(obj.derivatives(r), (obj.values(r+1e-6)-obj.values(r-1e-6))/2e-6, atol=1e-7)
    actions, gaps, intervals, _, _ = optimize_lower(np.zeros(3), fitted, squared, SETTINGS, quartic=True)
    assert np.all(gaps <= 1e-6)
    for i in range(3):
        first = pol.polysub([0., .6, -2.5, 5., -6.25], [obj.values(actions)[i]+gaps[i]])
        second = pol.polyadd(first, fitted[i])
        assert strict_conjunction_empty([_poly(first), _poly(second), _poly(pol.polysub(pol.polymul(second, second), squared[i]))])
        assert intervals[i, 0] <= actions[i] <= intervals[i, 1]
        events, _ = fiber_coverage(0., fitted[i], squared[i], [-.3, .3], quartic=True)
        np.testing.assert_array_equal(events, [1, 1, 1, 1])


def test_protocol_rejects_wrong_calibration_and_insufficient_feature_map(config):
    load_contextual_manifest('test.json', config)
    config['degree'] = 2
    with pytest.raises(ValueError, match='degree'):
        load_contextual_manifest('test.json', config)
    config['degree'] = 3
    config['bootstrap']['calibration'] = 'coefficient_ellipsoid'
    with pytest.raises(ValueError, match='target-supremum'):
        load_contextual_manifest('test.json', config)
