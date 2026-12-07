import numpy as np

from optimization import Optimization, SteinDifferenceGradient
from scratch.generali_phi128_optimization import DirectActions, SteinDirectObjective, tasks


def test_all_twelve_maps_share_exactly_one_naive_per_estimator():
    config=dict(phis=[f'phi-{i}' for i in range(12)],estimators=['first_order','stein'])
    selected=tasks(config)
    assert len(selected)==50
    assert len({t['name'] for t in selected})==50
    assert sum(t['head'] is None for t in selected)==2


def test_direct_stein_matches_independent_coordinate_formula_and_constraint_stream():
    n=13
    x=np.zeros((n,2));a=np.linspace(-.1,.2,n)
    scales=np.linspace(1.,2.,n)
    class Response:
        def evaluate_many(self,u):
            return dict(nominal=scales*u*u+u,acceptance=.9-.1*u*u)
        def evaluate(self,u):
            return self.evaluate_many(u)
    settings=dict(sigma=.005,n_grad_samples=17)
    obj=SteinDirectObjective(Response(),None,x,.88,settings,np.random.default_rng(72))
    opt=Optimization(obj,x,SteinDifferenceGradient(),t_steps=1,n_grad_samples=17,sigma=.005,
                     perturbation_space='u',gradient_rng=np.random.default_rng(71))
    w=np.random.default_rng(71).normal(size=17)
    expected=-(2*scales*a+1)*np.mean(w*w)/n
    actual=opt.gradient.theta_grad(opt,a,opt._full_indices)
    np.testing.assert_allclose(actual,expected,atol=1e-14)
    wc=np.random.default_rng(72).normal(size=17)
    np.testing.assert_allclose(obj.mean_acceptance_grad(a,x),-.2*a*np.mean(wc*wc)/n,atol=1e-14)
    np.testing.assert_array_equal(DirectActions().weighted_grad(a,x,scales),scales)
    assert obj.hess(a).nnz==0 and obj.acceptance_hess(a,[1.]).nnz==0


def test_direct_stein_does_not_query_derivatives():
    n=4;x=np.zeros((n,1));a=np.full(n,.08)
    class Response:
        def evaluate_many(self,u):
            return dict(nominal=100*u,acceptance=.95-.2*u)
        def evaluate(self,u):return self.evaluate_many(u)
        def action_derivatives(self,u):raise AssertionError('No derivative access in Stein solve')
    obj=SteinDirectObjective(Response(),None,x,.88,dict(sigma=.005,n_grad_samples=5),np.random.default_rng(2))
    opt=Optimization(obj,x,SteinDifferenceGradient(),algorithm='trust-constr',t_steps=3,n_grad_samples=5,
        sigma=.005,perturbation_space='u',gradient_rng=np.random.default_rng(1),parameter_bounds=(-.1,.2),
        objective_hess=obj.hess,acceptance_hess=obj.acceptance_hess,sparse_constraint_jacobian=True)
    result,trace=opt.solve(a)
    assert len(trace.theta_values)>1
    assert np.all((result>=-.1)&(result<=.2))
