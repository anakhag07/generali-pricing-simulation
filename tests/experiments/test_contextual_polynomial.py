"""Numerical and statistical contract tests for the contextual manuscript protocol."""

import numpy as np
from numpy.polynomial import polynomial as pol
import pytest

from experiments.envelopes.contextual_polynomial import (
    TotalDegreeBasis, synthetic_parameters, synthetic_values, fiber_geometry,
    evaluate_fibers, fiber_coverage, FiberObjective, solve_fibers, optimize_lower,
    polynomial_nonnegative, positive_conjunction_empty, _poly)
from experiments.envelopes.feature_wild import WildFeatureDesign, full_design_weights
from experiments.envelopes.quadratic import nonnegative_on_real_line
from experiments.offline_bootstrap_math import strict_conjunction_empty

SETTINGS = {'t_steps': 300, 'gradient_tolerance': 1e-8, 'ftol': 1e-14,
            'global_gap_tolerance': 1e-6, 'starts': [-.5, 0., .5]}


@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(500, 3))
    mu, _ = synthetic_parameters(x)
    a = mu+rng.normal(scale=.4, size=len(x))
    return rng, x, a


@pytest.mark.parametrize('degree,dimension', [(0, 1), (1, 5), (2, 15), (3, 35), (4, 70), (5, 126)])
def test_total_degree_dimension_and_fiber_replay(sample, degree, dimension):
    _, x, a = sample
    basis = TotalDegreeBasis(x, a, degree)
    phi, mapping = basis.evaluate(x, a), basis.fibers(x)
    assert phi.shape == (len(x), dimension)
    r = a-synthetic_parameters(x)[0]
    replay = np.einsum('npj,nj->np', mapping, r[:, None]**np.arange(degree+1))
    np.testing.assert_allclose(phi, replay, atol=1e-10)


def test_exact_residual_recovery_and_qr_query_geometry(sample):
    _, x, a = sample
    basis = TotalDegreeBasis(x, a, 3)
    design = WildFeatureDesign(basis.evaluate(x, a))
    g = synthetic_values(x, a)[2]
    beta = design.fit(g)
    np.testing.assert_allclose(design.design@beta, g, atol=1e-12)
    mapping = basis.fibers(x[:10])
    squared = fiber_geometry(mapping, design.triangular)
    r = np.linspace(-2, 2, 10)
    query = basis.evaluate(x[:10], synthetic_parameters(x[:10])[0]+r)
    from scipy.linalg import solve_triangular
    direct = np.sum(solve_triangular(design.triangular.T, query.T, lower=True)**2, axis=0)
    np.testing.assert_allclose(pol.polyval(r, squared.T, tensor=False), direct, rtol=1e-11)


def test_matched_weighted_bootstrap_and_unit_weights(sample):
    rng, x, a = sample
    phi = TotalDegreeBasis(x, a, 3).evaluate(x, a)
    base, unit = WildFeatureDesign(phi), WildFeatureDesign(phi, weights=np.ones(len(x)))
    weights, diag = full_design_weights(phi, 1.5)
    weighted = WildFeatureDesign(phi, weights=weights)
    assert weighted.leverage.max() <= diag['weighted_leverage_bound']+1e-12
    y = synthetic_values(x, a)[2]+rng.normal(size=len(x))
    signs = 2*rng.integers(0, 2, size=(10, len(x)))-1
    np.testing.assert_array_equal(base.fit(y), unit.fit(y))
    for design in (base, weighted):
        beta = design.fit(y)
        residual = y-phi@beta
        errors, stats = design.bootstrap_errors(residual, signs)
        for j in range(len(signs)):
            refit = np.linalg.lstsq(design.sqrt_weights[:, None]*phi,
                design.sqrt_weights*(phi@beta+residual*signs[j]), rcond=None)[0]
            np.testing.assert_allclose(errors[j], refit-beta, atol=1e-11)
            np.testing.assert_allclose(stats[j], np.linalg.norm(design.triangular@errors[j]), atol=1e-12)


def test_rank_and_sample_size_rejected():
    with pytest.raises(ValueError, match='n > p'):
        WildFeatureDesign(np.eye(3))
    with pytest.raises(ValueError, match='rank-deficient'):
        WildFeatureDesign(np.ones((10, 2)))


def test_oracle_nominal_and_piecewise_gradient(sample):
    _, x, _ = sample
    _, b = synthetic_parameters(x[:8])
    for oracle in (False, True):
        obj = FiberObjective(b, oracle=oracle)
        actions, _ = solve_fibers(obj, .25, SETTINGS)
        np.testing.assert_allclose(actions, np.zeros(8) if oracle else b/1.6, atol=1e-8)
    fitted = np.tile([-.2, -.3, -.2, .01], (8, 1))
    squared = np.tile([.04, 0., .1, 0., .1, 0., .01], (8, 1))
    obj = FiberObjective(b, fitted, squared)
    r = np.linspace(-.4, .4, 8)
    fd = (obj.values(r+1e-6)-obj.values(r-1e-6))/2e-6
    np.testing.assert_allclose(fd, obj.derivatives(r), atol=1e-8)


def test_continuous_coverage_and_transfer_are_distinct():
    # h=g-1 and small width: residual interval misses, transferred band contains
    # nonpositive g because transfer also includes the fixed predictor.
    b = 0.
    events, _ = fiber_coverage(b, [-1., 0., -.2], [.04], [-.5, .5])
    np.testing.assert_array_equal(events, [0, 1, 0, 1])
    events, _ = fiber_coverage(.8, [0.], [.04], [-.1, .1])
    assert events[0] == events[1] == 0  # quadratic tails missed by constant radius
    assert events[2] == events[3] == 1


def test_roots_against_exact_signs_and_dense_grid():
    rng = np.random.default_rng(23)
    for _ in range(20):
        c = rng.normal(size=7)
        c[-1] = abs(c[-1])
        numeric, _ = polynomial_nonnegative(c)
        assert numeric == nonnegative_on_real_line(_poly(c))
        if numeric:
            assert np.min(pol.polyval(np.linspace(-20, 20, 4001), c)) >= -1e-8
        coeffs = [rng.normal(size=3), rng.normal(size=4), c]
        got, _ = positive_conjunction_empty(coeffs)
        assert got == strict_conjunction_empty([_poly(q) for q in coeffs])
    for c in ([1., -2., 1.], [1e-24, -2e-12, 1.], [-1e-12, 0., 1.]):
        got, _ = polynomial_nonnegative(c)
        assert got == nonnegative_on_real_line(_poly(c))


def test_optimized_endpoints_have_global_gap_and_valid_tail_interval():
    b = np.array([.5, .8, 1.1])
    fitted = np.column_stack((np.zeros(3), -b, np.full(3, -.2), np.zeros(3)))
    squared = np.tile([.01, 0., .02, 0., .01, 0., .002], (3, 1))
    r, gap, intervals, _, _ = optimize_lower(b, fitted, squared, SETTINGS)
    assert np.all(gap <= 1e-6)
    obj = FiberObjective(b, fitted, squared)
    for i in range(3):
        h = fitted[i]
        v = squared[i]
        nominal = [0., b[i], -.8]
        level = obj.values(r)[i]+gap[i]
        first = pol.polysub(nominal, [level])
        second = pol.polyadd(first, h)
        assert strict_conjunction_empty([_poly(first), _poly(second), _poly(pol.polysub(pol.polymul(second, second), v))])
        assert intervals[i, 0] <= r[i] <= intervals[i, 1]
