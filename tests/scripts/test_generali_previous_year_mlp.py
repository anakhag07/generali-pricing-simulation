import numpy as np
import pandas as pd
import pytest

from scratch.generali_previous_year_mlp import (
    CATEGORICAL, NUMERIC, GPULoss, _partition, fit_heads, fit_preprocessing,
    frozen_features, initialize, metrics, transform,
)


def test_partition_preserves_outer_membership_and_independent_validation_seed():
    labels = np.array(["train"]*90+["test"]*25)
    first = _partition(labels, 99, .1)
    second = _partition(labels, 100, .1)
    np.testing.assert_array_equal(first["test"], np.arange(90, 115))
    np.testing.assert_array_equal(first["test"], second["test"])
    assert not np.array_equal(first["validation"], second["validation"])
    np.testing.assert_array_equal(np.sort(np.r_[first["fit"], first["validation"]]), first["train"])
    assert not np.intersect1d(first["fit"], first["validation"]).size


def test_preprocessor_does_not_learn_test_values_or_categories():
    train = pd.DataFrame({**{c: [1., 2., 3.] for c in NUMERIC},
                          **{c: [" A", "B", " A"] for c in CATEGORICAL}})
    state = fit_preprocessing(train)
    test = pd.DataFrame({**{c: [1000.] for c in NUMERIC}, **{c: ["UNSEEN"] for c in CATEGORICAL}})
    X = transform(test, state)
    assert X[0, 0] > 100
    assert state["categories"][CATEGORICAL[0]] == [" A", "B"]
    for block in X[0, len(NUMERIC):].reshape(len(CATEGORICAL), 3):
        np.testing.assert_array_equal(block, [0, 0, 1])
    assert state == fit_preprocessing(train)


@pytest.mark.parametrize("widths", [[3, 2], [4, 3, 2]])
def test_jax_gradient_matches_finite_differences_and_numpy_features(widths):
    rng = np.random.default_rng(7)
    X, y = rng.normal(size=(31, 4)), rng.normal(size=31)
    theta = initialize(4, widths, 42)
    objective = GPULoss(X, y, widths, .002, require_gpu=False)
    gradient = objective.grad(theta, X)
    direction = rng.normal(size=len(theta)); direction /= np.linalg.norm(direction)
    h = 1e-5
    finite_difference = (objective.value(theta+h*direction, X)-objective.value(theta-h*direction, X))/(2*h)
    np.testing.assert_allclose(gradient@direction, finite_difference, rtol=1e-6, atol=1e-8)
    features = frozen_features(theta, X, widths)
    head = theta[-(widths[-1]+1):]
    beta = np.r_[head[-1], head[:-1]]
    np.testing.assert_allclose(features@beta, np.asarray(objective.predict(theta, X)), atol=1e-12)
    changed = X.copy(); changed[:, -1] += .5
    assert not np.allclose(frozen_features(theta, changed, widths), features)


def test_heads_never_use_test_responses_and_match_independent_least_squares():
    rng = np.random.default_rng(13)
    phi = np.column_stack((np.ones(101), rng.normal(size=(101, 6))))
    target = rng.normal(size=101)
    train = np.arange(80)
    normalized, heads, diagnostics, mean, scale = fit_heads(phi, target, train, 1.5)
    poisoned = target.copy(); poisoned[80:] += 100000
    other = fit_heads(phi, poisoned, train, 1.5)
    for name in heads:
        np.testing.assert_array_equal(heads[name], other[1][name])
    np.testing.assert_allclose(heads['ols'], np.linalg.lstsq(normalized[train], target[train], rcond=None)[0], atol=1e-12)
    assert diagnostics['wls']['max_leverage'] <= diagnostics['wls']['weighted_leverage_bound']+1e-12
    assert diagnostics['ols']['head_fit_rows'] == 80


def test_error_metrics_have_defined_sign_and_common_denominators():
    actual = np.array([0., 2., 4.])
    result = metrics(actual, actual+1)
    assert result['rmse'] == 1 and result['mae'] == 1 and result['bias'] == 1
    assert result['r2'] == pytest.approx(1-3/8)


def test_complete_repository_fit_and_checkpoint_use_validation_only(tmp_path):
    from optimization.solvers import run_first_order_minimize
    from scratch.generali_previous_year_mlp import _Checkpoint
    rng = np.random.default_rng(81)
    X = rng.normal(size=(40, 2)); y = np.tanh(X[:, 0])
    obj = GPULoss(X[:30], y[:30], [4, 2], 1e-4, require_gpu=False)
    theta = initialize(2, [4, 2], 42)
    settings = {'validation_interval': 1, 'minimum_validation_improvement': 1e-9,
                'patience_checks': 100, 'wall_seconds': 120}
    checkpoint = _Checkpoint(obj, X[30:], y[30:], settings, tmp_path/'checkpoint.npz')
    end, trace = run_first_order_minimize(theta, X[:30], obj, t_steps=6, n_grad_samples=1,
        sigma=0, algorithm='l-bfgs-b', step_reporter=checkpoint)
    assert trace.objective_values[-1] < trace.objective_values[0]
    assert checkpoint.best_theta is not None
    assert any(np.array_equal(checkpoint.best_theta, value) for value in trace.theta_values)
    np.testing.assert_allclose(checkpoint.best_mse,
        np.mean((np.asarray(obj.predict(checkpoint.best_theta, X[30:]))-y[30:])**2))


def test_training_artifact_replay_and_report_without_refitting(tmp_path, monkeypatch):
    import json
    import scratch.generali_previous_year_mlp as study
    from experiments.provenance import file_record, save_arrays_atomic, write_json_atomic
    rng = np.random.default_rng(80)
    X = rng.normal(size=(100, 4))
    y = np.tanh(X[:, 0])+0.2*rng.normal(size=100)
    partitions = _partition(np.array(['train']*80+['test']*20), 7, .1)
    save_arrays_atomic(tmp_path/'prepared.npz', X=X, target=y, source_row_index=np.arange(100), **partitions)
    write_json_atomic(tmp_path/'preprocessing.json', {})
    config = {'architectures': [[3, 2], [4, 2], [5, 2], [5, 3, 2]], 'replicates': [0, 1],
              'seed_root': 50, 'kappa': 1.5, 'loss_provenance': 'synthetic test fixture',
              'training': {'max_steps': 3, 'weight_decay': 1e-4, 'algorithm': 'l-bfgs-b',
                  'validation_interval': 1, 'patience_checks': 100, 'minimum_validation_improvement': 1e-9,
                  'wall_seconds': 120, 'grad_norm_tol': 1e-6, 'ftol': 1e-10}}
    write_json_atomic(tmp_path/'contract.json', {'config': config, 'sources': [],
        'prepared': file_record(tmp_path/'prepared.npz'), 'preprocessing': file_record(tmp_path/'preprocessing.json'),
        'training_only_target_mean': float(y[partitions['fit']].mean()),
        'training_only_target_scale': float(y[partitions['fit']].std()),
        'counts': {k:len(v) for k,v in partitions.items()}, 'data_separation': 'synthetic fixture',
        'test_use': 'test fixture, not a scientific result'})
    for widths, seed in study._tasks(config):
        study.train(tmp_path, widths, seed, require_gpu=False)
    # The reporter is allowed only to replay saved arrays, not train or fit heads.
    monkeypatch.setattr(study, 'train', lambda *a, **kw: pytest.fail('Report attempted training'))
    monkeypatch.setattr(study, 'fit_heads', lambda *a, **kw: pytest.fail('Report attempted head fitting'))
    study.report(tmp_path)
    summary = json.loads((tmp_path/'report/summary.json').read_text())
    assert len(summary['ranking']) == 4
    assert len(summary['solver']) == 8
    assert (tmp_path/'report/test_residual_errors_by_architecture.pdf').read_bytes().startswith(b'%PDF')
    with pytest.raises(FileExistsError):
        study.report(tmp_path)
