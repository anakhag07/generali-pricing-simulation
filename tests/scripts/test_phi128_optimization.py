import numpy as np
from scipy.interpolate import PchipInterpolator

from objective.policy import SoftmaxPolicy
from scratch.generali_phi128_optimization import SplineResponses, tasks
from scratch.generali_naive_optimization import _NaiveObjective
from scratch.generali_manuscript_mlp import _LowerObjective
from scratch.generali_phi128_optimization import DirectActionObjective


def test_cached_spline_matches_independent_pchip_and_both_tails():
    grid = np.array([0., .04, .08, .12, .16])
    curves = [PchipInterpolator(grid, [.01,.04,.12,.2,.3]), PchipInterpolator(grid, [.1,.1,.2,.4,.5])]
    arrays = dict(grid=grid, values=np.stack([c(grid) for c in curves]),
                  derivatives=np.stack([c.derivative()(grid) for c in curves]), slopes=np.array([2.,3.]))
    response = SplineResponses(arrays, [200.,300.], [50.,80.])
    for a in ([-.1,.3], [.031,.118], [.16,.16], [1.,.0]):
        expected = np.array([1.-(c(0.) if u<0 else np.clip(c(.16)+s*(u-.16),0,1) if u>.16 else c(u))
                             for c,s,u in zip(curves,arrays['slopes'],a)])
        actual = response.evaluate(a)
        np.testing.assert_allclose(actual['acceptance'],expected,atol=1e-14)
        np.testing.assert_allclose(actual['nominal'],expected*((1+np.array(a))*[200,300]-[50,80]))
    a=np.array([.031,.118]); step=1e-6
    dq,ddq,df,ddf=response.action_derivatives(a)
    upper=response.evaluate(a+step); lower=response.evaluate(a-step)
    np.testing.assert_allclose(dq,(upper['acceptance']-lower['acceptance'])/(2*step),atol=1e-8)
    np.testing.assert_allclose(df,(upper['nominal']-lower['nominal'])/(2*step),atol=1e-6)
    dup=response.action_derivatives(a+step); dlow=response.action_derivatives(a-step)
    np.testing.assert_allclose(ddq,(dup[0]-dlow[0])/(2*step),atol=1e-7)
    np.testing.assert_allclose(ddf,(dup[2]-dlow[2])/(2*step),atol=1e-5)
    x=np.zeros((2,1)); objective=DirectActionObjective(response,None,x,.88)
    np.testing.assert_array_equal(objective.parts(a,x)['actions'],a)
    np.testing.assert_allclose(objective.grad(a,x),-df/2)
    np.testing.assert_allclose(objective.hess(a).diagonal(),-ddf/2)


def test_requested_arms_share_policy_and_asymmetric_transfer_without_phi_in_naive():
    selected = tasks({'include_corrected_naive':False})
    assert [t['name'] for t in selected] == ['naive','lower-ols','lower-wls-kappa-1.5']
    class Response:
        def evaluate(self,a):
            return dict(acceptance=np.full(3,.9), nominal=np.full(3,100.))
    class Band:
        def components(self,a):
            fitted=np.array([-8.,2.,20.]); width=np.full(3,5.)
            return dict(residual_fit=fitted,width=width,radius_lower=np.maximum(0,width-fitted),
                        radius_upper=np.maximum(0,width+fitted))
    x=np.zeros((3,2)); config=dict(action_bounds=[-.1,.2],optimizer=dict(n_grad_samples=2,sigma=.01,perturbation_space='u'))
    base=_NaiveObjective(Response(),x,config,.88,np.random.default_rng(1))
    lower=_LowerObjective(Response(),Band(),x,config,.88,np.random.default_rng(1))
    theta=np.zeros(3)
    assert isinstance(base.policy,SoftmaxPolicy) and type(base.policy) is type(lower.policy)
    np.testing.assert_array_equal(base.parts(theta,x)['actions'],lower.parts(theta,x)['actions'])
    assert 'residual_fit' not in base.parts(theta,x)
    np.testing.assert_array_equal(lower.parts(theta,x)['lower'],[87.,97.,100.])
