"""Cohort isolation and independently derived action-Stein checks."""

import numpy as np
import pandas as pd
import pytest

from data.dataset_metadata import REQUIRED_DATASET_COLUMNS
from objective.policy import SoftmaxPolicy
from optimization import Optimization, SteinDifferenceGradient
from scratch.generali_naive_optimization import _NaiveObjective, _density, _select_cohort


@pytest.mark.parametrize("exclude, expected", [(True, [1, 2]), (False, [1, 2, 3])])
def test_only_labeled_heldout_rows_enter_policy_fit(exclude, expected):
    raw = pd.DataFrame({key: np.ones(7) for key in REQUIRED_DATASET_COLUMNS})
    raw["is_churn"] = 0
    raw["id"] = [4, 2, 3, 4, 5, 6, 7]
    raw["start_date"] = np.arange(7)
    raw["split"] = ["train", "held_out", "held_out", "held_out", None, "train", "held_out"]
    raw.loc[6, "X_policy_premium"] = np.nan
    raw["U"] = [.1, -.2, .4, .1, .1, .1, .1]
    frame, overlap = _select_cohort(raw, {"exclude_training_ids":exclude,"expected_rows":len(expected)})
    assert frame.index.tolist() == expected
    assert overlap.index.tolist() == [3]
    assert frame.U.iloc[:2].tolist() == [-.2, .4]  # Preserve logged tails.


class QuadraticResponse:
    def __init__(self):
        self.queries = []

    def evaluate(self, u):
        self.queries.append(np.array(u, copy=True))
        return {"acceptance": .9-.2*u, "nominal": 2+3*u-2*u*u}


def test_native_stein_profit_and_constraint_match_independent_chain_rule():
    X = np.array([[-1., .5], [0., 2.], [1., -2.], [.4, .1]])
    config = {"action_bounds":[-.1,.2], "optimizer":{"n_grad_samples":37,"sigma":.05,"perturbation_space":"u"}}
    response = QuadraticResponse()
    objective = _NaiveObjective(response, X, config, .87, np.random.default_rng(92))
    theta = np.array([3., .1, -.2])
    optimizer = Optimization(objective, X, SteinDifferenceGradient(), t_steps=1,
        n_grad_samples=37, sigma=.05, perturbation_space="u", gradient_rng=np.random.default_rng(91))
    actual = optimizer.gradient.theta_grad(optimizer,theta,optimizer._full_indices)
    augmented = np.column_stack([np.ones(len(X)),X])
    sigmoid = 1/(1+np.exp(-(augmented@theta)))
    action = -.1+.3*sigmoid
    jacobian = .3*(sigmoid*(1-sigmoid))[:,None]*augmented
    expected = np.mean((-(3-4*action))[:,None]*jacobian,axis=0)
    expected *= np.mean(np.random.default_rng(91).normal(size=37)**2)
    np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-14)
    constraint = -.2*jacobian.mean(axis=0)*np.mean(np.random.default_rng(92).normal(size=37)**2)
    np.testing.assert_allclose(objective.mean_acceptance_grad(theta,X),constraint,rtol=1e-12,atol=1e-14)
    np.testing.assert_allclose(objective.value(theta,X),-np.mean(2+3*action-2*action**2))
    assert max(float(u.max()) for u in response.queries) > .2
    assert np.all(action < .2)
    with pytest.raises(ValueError,match="full ordered"):
        objective.value(theta,X[::-1])


def test_cropped_historical_histogram_retains_full_population_denominator():
    edges = np.array([-.1, 0., .1, .2])
    values = np.array([-.2, -.05, .05, .15, .3])
    assert np.sum(_density(values,edges)*np.diff(edges)) == pytest.approx(3/5)


def test_saturated_sigmoid_endpoint_is_retained_in_histogram():
    X = np.array([[1.], [2.]])
    config = {"action_bounds":[-.1,.2], "optimizer":{"n_grad_samples":3,"sigma":.05,"perturbation_space":"u"}}
    objective = _NaiveObjective(QuadraticResponse(),X,config,.8,np.random.default_rng(7))
    actions = objective.parts(np.array([100.,0.]),X)["actions"]
    np.testing.assert_array_equal(actions,[.2,.2])
    edges = np.linspace(-.1,.2,31)
    assert np.sum(_density(actions,edges)*np.diff(edges)) == pytest.approx(1.)
