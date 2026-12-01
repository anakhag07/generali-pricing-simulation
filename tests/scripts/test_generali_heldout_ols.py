"""Independent checks of the supplied held-out constrained OLS workflow."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from experiments.envelopes.wild import WildLinearDesign, residual_radii
from optimization import Optimization, SteinDifferenceGradient
from scratch.generali_heldout_ols import _PolicyObjective, _select_rows
from scratch.generali_wild_policy import _FrozenFibers
from data.dataset_metadata import REQUIRED_DATASET_COLUMNS


def test_selection_uses_only_heldout_excludes_train_id_and_retains_outside_actions():
    frame = pd.DataFrame({key: np.ones(6) for key in REQUIRED_DATASET_COLUMNS})
    frame['id'] = [1, 2, 3, 1, 5, 6]
    frame['start_date'] = np.arange(6)
    frame['split'] = ['train', 'held_out', 'held_out', 'held_out', None, 'train']
    frame['U'] = [0., -.2, .4, 0., 0., 0.]
    selected, excluded = _select_rows(frame, 2)
    assert list(selected.index) == [1, 2]
    assert list(excluded.index) == [3]
    np.testing.assert_array_equal(selected.U, [-.2, .4])


def test_ols_and_bootstrap_equal_independent_refits_and_are_deterministic():
    rng = np.random.default_rng(29)
    z, a = rng.normal(size=(53, 3)), rng.uniform(-.3, .5, 53)
    design = WildLinearDesign(z, a)
    residual = rng.normal(size=53)
    signs = rng.choice([-1, 1], size=(27, 53))
    beta, errors = design.bootstrap_errors(residual, signs)
    expected = np.linalg.lstsq(design.design, residual, rcond=None)[0]
    np.testing.assert_allclose(beta, expected, atol=1e-14)
    for sign, error in zip(signs, errors):
        ystar = design.design@expected+(residual-design.design@expected)*sign
        refit = np.linalg.lstsq(design.design, ystar, rcond=None)[0]
        np.testing.assert_allclose(error, refit-expected, atol=2e-14)
    beta2, errors2 = design.bootstrap_errors(residual, signs)
    np.testing.assert_array_equal(beta, beta2)
    np.testing.assert_array_equal(errors, errors2)
    np.testing.assert_array_equal(design.statistics(errors, action_bounds=(-.1, .2)),
                                  design.statistics(errors2, action_bounds=(-.1, .2)))


@pytest.mark.parametrize('seed', range(5))
@pytest.mark.parametrize('weighted', [False, True])
def test_continuous_bounded_supremum_matches_independent_polynomial_roots(seed, weighted):
    rng = np.random.default_rng(seed)
    weights = np.linspace(.05, 1., 23) if weighted else np.ones(23)
    design = WildLinearDesign(rng.normal(size=(23, 2)), rng.normal(size=23), weights=weights)
    errors = rng.normal(size=(11, 4))
    bounds = (-.1, .2)
    V = np.linalg.inv(design.design.T@(weights[:, None]*design.design))
    expected = []
    for error in errors:
        candidates = []
        for z in design.X:
            h = np.r_[1., z, 0.]
            numerator = np.polynomial.Polynomial([h@error, error[-1]])**2
            denominator = np.polynomial.Polynomial([h@V@h, 2*h@V[:, -1], V[-1, -1]])
            stationary = (numerator.deriv()*denominator-numerator*denominator.deriv()).roots()
            points = [*bounds, *[r.real for r in stationary if abs(r.imag) < 1e-10 and bounds[0] <= r.real <= bounds[1]]]
            candidates.extend(np.abs(h@error+error[-1]*np.asarray(points))/np.sqrt(denominator(points)))
        expected.append(max(candidates))
    actual = design.statistics(errors, action_bounds=bounds)
    np.testing.assert_allclose(actual, expected, rtol=2e-13)
    assert np.all(actual <= design.statistics(errors)+1e-11)


def test_bounded_supremum_includes_endpoints_interior_zero_and_batch_boundary():
    # Orthogonal affine design: norm=sqrt((1+a²)/4).
    design = WildLinearDesign(np.empty((4, 0)), np.array([-1., -1., 1., 1.]))
    errors = np.tile([[0., 1.], [1., 0.], [1., .1], [0., 0.]], (40, 1))
    actual = design.statistics(errors, action_bounds=(-.1, .2))
    expected = np.tile([.4/np.sqrt(1.04), 2., 2*np.sqrt(1.01), 0.], 40)
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    assert actual[0] < design.statistics(errors[:1])[0]
    with pytest.raises(ValueError, match='finite low'):
        design.statistics(errors, action_bounds=(1, 1))


def test_asymmetric_transfer_and_negative_profit_sign():
    fit, width = np.array([-5., -1., 0., 2., 6.]), np.full(5, 3.)
    lower, upper = residual_radii(fit, width)
    np.testing.assert_array_equal(lower, [8., 4., 3., 1., 0.])
    np.testing.assert_array_equal(upper, [0., 2., 3., 5., 9.])
    obj, X = _objective('asymmetric_lower')
    theta = np.zeros(3)
    parts = obj.parts(theta, X)
    assert obj.value(theta, X) == -np.mean(parts['nominal']-parts['radius_lower'])


def _objective(endpoint='nominal'):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(31, 2))
    design = WildLinearDesign(X, rng.normal(size=31))
    fibers = _FrozenFibers(X, design._triangular, np.array([1., .2, -.3, 2.]), 3.)
    seen = []
    def evaluate(a):
        assert np.all((a >= -.1) & (a <= .2))
        seen.append(a.copy())
        return {'acceptance': .9-.2*a, 'nominal': 4+3*a}
    response = SimpleNamespace(evaluate=evaluate, seen=seen)
    config = {'action_bounds': [-.1, .2], 'acceptance_floor': .899,
        'optimizer': {'n_grad_samples': 50, 'sigma': .05}}
    return _PolicyObjective(response, fibers, X, config, endpoint, np.random.default_rng(43)), X


def test_constraint_gradient_routes_repository_stein_with_separate_rng_and_bounded_queries():
    obj, X = _objective()
    theta = np.array([.4, -.2, .1])
    rng_state = deepcopy(obj.constraint_estimator.rng.bit_generator.state)
    actual = obj.mean_acceptance_grad(theta, X)
    rng = np.random.default_rng()
    rng.bit_generator.state = rng_state
    eps = rng.normal(size=(50, 3))
    expected = np.mean([(obj.mean_acceptance(theta+.05*e, X)-obj.mean_acceptance(theta-.05*e, X))*e/.1
                        for e in eps], axis=0)
    np.testing.assert_allclose(actual, expected, atol=1e-16)
    theta_extreme = np.array([5000., -800., 900.])
    obj.mean_acceptance_grad(theta_extreme, X)
    with pytest.raises(ValueError, match='cohort'):
        obj.value(theta, X[::-1])


def test_repository_solver_receives_stein_constraint_and_infeasible_start():
    obj, X = _objective()
    calls = []
    original = obj.mean_acceptance_grad
    def routed(theta, X):
        calls.append(theta.copy())
        return original(theta, X)
    obj.mean_acceptance_grad = routed
    def minimize(fun, **kwargs):
        assert kwargs['method'] == 'trust-constr'
        constraint = kwargs['constraints'][0]
        assert constraint.fun(kwargs['x0'])[0] < constraint.lb[0]
        objective_rng_state = deepcopy(optimizer.rng.bit_generator.state)
        constraint.jac(kwargs['x0'])
        assert optimizer.rng.bit_generator.state == objective_rng_state
        assert calls
        kwargs['jac'](kwargs['x0'])
        return SimpleNamespace(x=kwargs['x0'], status=0, success=False, message='iteration limit')
    optimizer = Optimization(obj, X, SteinDifferenceGradient(), algorithm='trust-constr',
        t_steps=5, n_grad_samples=50, sigma=.05, gradient_rng=np.random.default_rng(44), minimize_fn=minimize)
    _, trace = optimizer.solve(np.array([.4, 0., 0.]))
    assert not trace.optimizer_success
    assert trace.constraint_violation > 0


def test_actual_constrained_solver_replays_from_corresponding_seed_states():
    runs = []
    for _ in range(2):
        objective, X = _objective('asymmetric_lower')
        rng = np.random.default_rng(47)
        optimizer = Optimization(objective, X, SteinDifferenceGradient(), algorithm='trust-constr',
            t_steps=5, n_grad_samples=50, sigma=.05, gradient_rng=rng,
            grad_norm_tol=1e-6, initial_constr_penalty=1.)
        theta, trace = optimizer.solve(np.array([.4, 0., 0.]))
        runs.append((theta, trace, deepcopy(rng.bit_generator.state),
                     deepcopy(objective.constraint_estimator.rng.bit_generator.state)))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1].theta_values, runs[1][1].theta_values)
    np.testing.assert_array_equal(runs[0][1].objective_values, runs[1][1].objective_values)
    assert runs[0][2:] == runs[1][2:]
