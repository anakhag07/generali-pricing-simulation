import numpy as np
import pytest
from scipy.sparse import diags

from optimization import Optimization, FirstOrderGradient


class Allocation:
    acceptance_floor = .6
    def __init__(self):
        self.target = np.array([.7,.8,.9,.6])
    def value(self,a,x):
        return np.mean((a-self.target)**2)
    def grad(self,a,x):
        return 2*(a-self.target)/len(a)
    def mean_acceptance(self,a,x):
        return 1.-a.mean()
    def mean_acceptance_grad(self,a,x):
        return -np.ones(len(a))/len(a)
    def hess(self,a):
        return diags(np.full(len(a),2./len(a)),format='csr')
    def acceptance_hess(self,a,v):
        return diags(np.zeros(len(a)),format='csr')


def test_joint_actions_with_portfolio_constraint_and_bounds():
    objective=Allocation()
    optimizer=Optimization(objective,np.zeros((4,1)),FirstOrderGradient(),algorithm='trust-constr',
        t_steps=150,n_grad_samples=1,sigma=.01,grad_norm_tol=1e-10,
        parameter_bounds=(0.,.9),objective_hess=objective.hess,
        acceptance_hess=objective.acceptance_hess,sparse_constraint_jacobian=True)
    actions,trace=optimizer.solve(np.full(4,.2))
    # Interior KKT solution for this convex fixture, independently derived.
    expected=objective.target-(objective.target.mean()-.4)
    np.testing.assert_allclose(actions,expected,atol=2e-5)
    assert objective.mean_acceptance(actions,None)>=.6-1e-10
    assert trace.optimizer_success
    assert trace.optimizer_optimality<1e-8


def test_infeasible_direct_initialization_rejected():
    objective=Allocation()
    optimizer=Optimization(objective,np.zeros((4,1)),FirstOrderGradient(),algorithm='trust-constr',
        t_steps=2,n_grad_samples=1,sigma=.01,parameter_bounds=(0.,.9))
    with pytest.raises(ValueError,match='bounds'):
        optimizer.solve(np.full(4,1.))
