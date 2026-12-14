import numpy as np
import pytest
from scratch.semisynthetic_core import BETA, Functions, BandObjective, TargetSupremum, dual_bound, features
from scratch.semisynthetic_target_supremum import polynomial_coverage_audit


def fixture():
    rng=np.random.default_rng(128)
    premium=rng.uniform(100,400,12)
    hinge=rng.uniform(.06,.10,12)
    fun=Functions(premium,rng.uniform(50,150,12),rng.uniform(2,4,12),rng.uniform(3,14,12),hinge)
    cp=rng.uniform(100,500,200)
    ct=rng.uniform(.06,.10,200)
    ca=rng.uniform(-.13,.3,200)
    phi=features(cp,ct,ca)
    R=np.linalg.qr(phi,mode='reduced')[1]
    return rng,fun,R


def test_feature_identity_and_zero():
    rng,fun,R=fixture()
    a=rng.uniform(-.15,.4,fun.n)
    residual=features(fun.premium,fun.hinge,a)@BETA
    expected=-fun.premium*(.1*a+.025*np.maximum(a-fun.hinge,0))
    np.testing.assert_allclose(residual,expected,atol=1e-14)
    np.testing.assert_array_equal(features(fun.premium,fun.hinge,np.zeros(fun.n))@BETA,0)


def test_ratio_extrema_against_polynomial_roots_and_grid():
    rng,fun,R=fixture()
    errors=rng.normal(size=(17,4))*.01
    target=TargetSupremum(fun.premium,fun.hinge,R)
    assert target.audit(errors,draws=17,customers=12)['max_absolute_error']<1e-8
    exact=target.statistics(errors)
    grid=np.linspace(-.1,.2,10001)
    inverse=np.linalg.inv(R)
    for b in range(17):
        value=-np.inf
        for i in range(fun.n):
            phi=features(np.full(len(grid),fun.premium[i]),np.full(len(grid),fun.hinge[i]),grid)
            value=max(value,float(np.max(np.abs(phi@errors[b])/np.linalg.norm(phi@inverse,axis=1))))
        assert exact[b]>=value-1e-10
        assert exact[b]-value<1e-4
    np.testing.assert_array_equal(target.statistics(np.zeros((1,4))),0)


@pytest.mark.parametrize('kind',['truth','nominal','lower'])
def test_acceptance_coordinate_derivatives(kind):
    rng,fun,R=fixture()
    obj=BandObjective(fun,kind,BETA+np.array([.01,.002,.003,-.001]),R,1.5)
    actions=np.full(fun.n,.04)
    q=fun.acceptance(actions)
    eps=1e-6
    numeric=np.empty(fun.n)
    for i in range(fun.n):
        d=np.zeros(fun.n); d[i]=eps
        numeric[i]=(obj.value(q+d,None)-obj.value(q-d,None))/(2*eps)
    np.testing.assert_allclose(obj.grad(q,None),numeric,rtol=1e-7,atol=1e-6)
    second=(obj.grad(q+eps,None)-obj.grad(q-eps,None))/(2*eps)
    np.testing.assert_allclose(obj.hess(q).diagonal(),second,rtol=1e-6,atol=1e-4)


@pytest.mark.parametrize('kind',['truth','nominal','lower'])
@pytest.mark.parametrize('eta',[0.,200.,1000.])
def test_interval_dual_bound_dominates_dense_evaluations(kind,eta):
    rng,fun,R=fixture()
    obj=BandObjective(fun,kind,BETA+np.array([.03,.005,-.004,.002]),R,2.)
    result=dual_bound(obj,eta,tolerance=1e-7)
    grid=np.linspace(-.1,.2,10001)
    means=[]
    for i in range(fun.n):
        parts=obj.components(grid,np.full(len(grid),i))
        means.append(np.max(parts['objective']+eta*parts['q']))
    grid_lower=float(np.mean(means)-.88*eta)
    assert result['upper_bound']>=grid_lower-1e-7
    assert result['upper_bound']-grid_lower<1e-3
    assert result['max_fiber_interval_gap']<1e-6


def test_transferred_coverage_quadratic_and_ratio_checks_agree():
    rng,fun,R=fixture()
    target=TargetSupremum(fun.premium,fun.hinge,R)
    for _ in range(30):
        error=rng.normal(size=4)*.01
        critical=rng.uniform(.1,5)
        statistic=max(target.statistics(-error,absolute=False,segments=(0,))[0],
                      target.statistics(error,absolute=False,segments=(1,2))[0])
        audit=polynomial_coverage_audit(target,error,critical)
        assert audit['covered']==(statistic<=critical)
