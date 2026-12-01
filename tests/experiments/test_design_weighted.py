import json
from pathlib import Path

import numpy as np
import pytest

from experiments.envelopes.wild import WildLinearDesign, central_design_weights
from experiments.envelopes.design_weighted_study import evaluate_fit, _query_geometry
from experiments.envelopes.wild_study import load_manifest, build_launch_plan


def test_outside_noise_continuation_preserves_central_errors_and_pairing():
    from experiments.envelopes.design_weighted_study import _noise_scales, _conditions
    from types import SimpleNamespace
    sigma = np.linspace(.3, .9, 31)
    innovations = np.random.default_rng(941).normal(size=31)
    snapshot = {"sigma": sigma.copy()}
    for factor in (1., 2., 5., 10.):
        scales = _noise_scales(snapshot, 7, factor)
        others = np.arange(31) != 7
        np.testing.assert_array_equal(scales[others]*innovations[others], sigma[others]*innovations[others])
        assert scales[7] == sigma[7]*factor
    np.testing.assert_array_equal(snapshot["sigma"], sigma)
    conditions = _conditions(SimpleNamespace(payload={"outside_noise_multipliers": [1., 2.]}), ["a", "b"])
    assert conditions == [("a", 1.), ("a", 2.), ("b", 1.), ("b", 2.)]


def sample():
    rng = np.random.default_rng(714)
    x, actions = rng.normal(size=(35, 2)), rng.normal(size=35)
    actions[0] = 40.
    return rng, x, actions


def test_weighted_bootstrap_matches_independent_refits_and_sandwich():
    rng, x, a = sample()
    ordinary = WildLinearDesign(x, a)
    trusted = np.arange(len(a)) != 0
    cap = central_design_weights(ordinary.design, trusted)
    design = WildLinearDesign(x, a, weights=cap['weights'])
    y, predictor = rng.normal(size=len(a)), np.sin(a)+x[:, 0]**2
    signs = 2*rng.integers(0, 2, size=(17, len(a)))-1
    beta, errors = design.bootstrap_errors(y, signs, predictor=predictor)
    p, sqrtw = design.design, np.sqrt(cap['weights'])
    expected = np.linalg.lstsq(sqrtw[:, None]*p, sqrtw*(y-predictor), rcond=None)[0]
    np.testing.assert_allclose(beta, expected, atol=1e-12)
    residual = y-predictor-p@beta
    refits = np.array([np.linalg.lstsq(sqrtw[:, None]*p, sqrtw*(p@beta+residual*s), rcond=None)[0]
                      for s in signs])
    np.testing.assert_allclose(errors, refits-beta, atol=1e-12)
    sigma2 = np.linspace(.2, 1., len(a))
    influence = design.covariance @ (p.T*cap['weights'])
    sandwich = design.covariance @ (p.T*(cap['weights']**2*sigma2)) @ p @ design.covariance
    np.testing.assert_allclose((influence*sigma2)@influence.T, sandwich, atol=1e-12)


def test_unit_weights_preserve_existing_fit_statistics_and_geometry():
    rng, x, a = sample()
    unweighted, weighted = WildLinearDesign(x, a), WildLinearDesign(x, a, weights=np.ones(len(a)))
    y, signs = rng.normal(size=len(a)), 2*rng.integers(0, 2, size=(9, len(a)))-1
    for u, w in zip(unweighted.bootstrap_errors(y, signs), weighted.bootstrap_errors(y, signs)):
        np.testing.assert_array_equal(u, w)
    np.testing.assert_array_equal(unweighted.covariance, weighted.covariance)
    errors = unweighted.bootstrap_errors(y, signs)[1]
    np.testing.assert_array_equal(unweighted.statistics(errors), weighted.statistics(errors))


def test_trusted_weights_and_cap_across_extreme_locations():
    _, x, a = sample()
    trusted = np.arange(len(a)) != 0
    taus = []
    for action in [3., 10., 100., 1000.]:
        a[0] = action
        ordinary = WildLinearDesign(x, a)
        cap = central_design_weights(ordinary.design, trusted)
        np.testing.assert_array_equal(cap['weights'][trusted], 1.)
        weighted = WildLinearDesign(x, a, weights=cap['weights'])
        assert weighted.leverage.max() <= cap['tau']+1e-12
        assert cap['weights'][0]*cap['central_relative_leverage'][0] <= cap['tau']+1e-12
        assert np.linalg.eigvalsh(weighted.covariance-ordinary.covariance).min() > -1e-12
        taus.append(cap['tau'])
    np.testing.assert_array_equal(taus, np.full(4, taus[0]))


def test_exact_affine_residual_requires_no_linearity_of_truth_or_predictor():
    rng, x, a = sample()
    design = WildLinearDesign(x, a, weights=np.r_[.002, np.ones(len(a)-1)])
    g = np.array([-.2, .2, -.1, .3])
    predictor = np.sin(a)+x[:, 0]**2
    truth = predictor+design.design@g
    beta, errors = design.bootstrap_errors(truth, np.ones((3,len(a))), predictor=predictor)
    np.testing.assert_allclose(beta, g, atol=1e-13)
    np.testing.assert_allclose(errors, 0., atol=1e-13)


def test_symmetric_residual_transfer_and_logged_metrics():
    _, x, a = sample()
    design = WildLinearDesign(x, a)
    trusted = np.arange(len(a)) != 0
    truth = np.array([1., 0., 0., 0.])
    fitted = -2*truth
    assert not design.auxiliary_contains(fitted, truth, 0.)
    assert design.symmetric_residual_contains(fitted, truth, 0.)
    query = _query_geometry(design, {'X': x, 'actions': a, 'actions_grid': np.linspace(-2,2,7)}, trusted)
    result = evaluate_fit(design, fitted, truth, 0., trusted, 0, query)
    assert result['residual_joint'] == 0 and result['symmetric_joint'] == 1
    assert result['central_window_full_width'] == 4.
    assert result['central_logged_full_width'] == 4.
    assert result['outside_full_width'] == 4.


@pytest.mark.parametrize('weights', [np.zeros(35), -np.ones(35), np.full(35,2.), np.full(35,np.nan)])
def test_invalid_weights_fail(weights):
    _, x, a = sample()
    with pytest.raises(ValueError):
        WildLinearDesign(x,a,weights=weights)


def test_manifest_dispatch_and_invalid_tau(tmp_path):
    path = Path(__file__).parents[2]/'manifests/residual-design-weighted.json'
    manifest = load_manifest(path)
    plan = build_launch_plan(manifest)
    assert plan.task_count == 6 and not plan.requires_jax
    with pytest.raises(ValueError, match='--force'):
        build_launch_plan(manifest, force=True)
    p = json.loads(path.read_text())
    p['tau_multipliers'] = [.5]
    invalid = tmp_path/'invalid.json'
    invalid.write_text(json.dumps(p))
    with pytest.raises(ValueError, match='multipliers'):
        load_manifest(invalid)


def test_companion_gradient_and_gap_certificate_without_linear_truth_assumption():
    from experiments.envelopes.design_weighted_companion import QuadraticCompanionLCB
    rng, x, a = sample()
    design = WildLinearDesign(x, a)
    config = {'truth_context':[1.,-.5], 'truth_action':[0.,.5,-.5]}
    beta, g = np.array([-.2,.1,.05,.3]), np.array([-.1,.2,-.1,.25])
    objective = QuadraticCompanionLCB(config,design,beta,g,1.5)
    actions = np.full(len(x),1.2)
    direction = rng.normal(size=len(x))
    h = 1e-6
    fd = (objective.value(actions+h*direction,x)-objective.value(actions-h*direction,x))/(2*h)
    np.testing.assert_allclose(fd,objective.grad(actions,x)@direction,rtol=1e-8,atol=1e-10)
    bounds = objective.gap_bounds(actions)
    # Every tested comparison is bounded; no grid chooses a reported optimum.
    for candidate in [-2.,-.2,0.,.4,1.,3.]:
        improvement = objective.losses(actions,x)-objective.losses(np.full(len(x),candidate),x)
        assert np.all(improvement <= bounds+1e-12)


def test_saved_source_pairing_checkpoint_and_collect(tmp_path, monkeypatch):
    from experiments.envelopes import wild_study, wild_reporting, design_weighted_study as study
    root = Path(__file__).parents[2]
    original = json.loads((root/'manifests/residual-leverage-fixed-noise-outlier-3.json').read_text())
    original.update(n_values=[25], B_values=[19], deltas=[.1], repetitions=3,
                    baseline={'n':25,'B':19,'delta':.1}, repetitions_per_task=1)
    original['diagnostics']['actions']['count'] = 5
    monkeypatch.setattr(wild_reporting,'write_reports',lambda *a,**k: [])
    monkeypatch.setattr(wild_reporting,'write_design_weighted_report',lambda *a,**k: [])
    names = []
    for action in [3.,40.]:
        original['name'] = f'source-{action:g}'
        original['design']['action_override']['value'] = action
        path = tmp_path/f'{original["name"]}.json'
        path.write_text(json.dumps(original))
        source = load_manifest(path)
        for rep in range(3):
            wild_study.run_repetition(source,rep,tmp_path)
        wild_study.collect(source,tmp_path)
        names.append(original['name'])
    payload = json.loads((root/'manifests/residual-design-weighted.json').read_text())
    payload.update(source_projects=names,tau_multipliers=[1.],repetitions=3,checkpoint_every=1)
    path = tmp_path/'weighted.json'
    path.write_text(json.dumps(payload))
    manifest = load_manifest(path)
    for i in range(2):
        study.run_weighted_condition(manifest,i,tmp_path)
    summary = study.collect_weighted(manifest,tmp_path)
    assert len(summary['metrics']) == 4 and summary['unavailable'] == 0
    assert all(c['max_ols_beta_absdiff'] == 0. for c in summary['conditions'])
    def forbidden(*args,**kwargs):
        raise AssertionError('Completed replay must not refit or sample')
    monkeypatch.setattr(WildLinearDesign,'bootstrap_errors',forbidden)
    monkeypatch.setattr(study,'repetition_draws',forbidden)
    study.run_weighted_condition(manifest,0,tmp_path)
    study.collect_weighted(manifest,tmp_path)
    saved = tmp_path/names[0]/'environment.npz'
    saved.write_bytes(saved.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='Saved artifact changed'):
        study.collect_weighted(manifest,tmp_path)
