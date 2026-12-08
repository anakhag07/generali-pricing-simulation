"""Validation gate and saved-artifact collection for the semisynthetic experiment.

This companion does not modify the frozen numerical driver or its contract.
Coverage failures are scientific observations; only numerical failures gate launch.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import runpy
import time

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import t as student_t

from experiments.provenance import file_record, write_json_atomic
from scratch.semisynthetic_core import BETA, BandObjective, TargetSupremum, dual_bound
from scratch.semisynthetic_target_supremum import (
    ROOT, DEFAULT_CONFIG, METHODS, checked, load, read, polynomial_coverage_audit,
)

WORKSPACE = ROOT.parent.parent
AUDIT_SOURCE = WORKSPACE/'outputs/semisynthetic-pilot-audit.py'
independent_statistic = runpy.run_path(str(AUDIT_SOURCE))['independent_statistic']


def operations_check(output):
    path = output.parent/'launch/production-contract.json'
    record = read(path)
    checked(record['numerical_contract'])
    for source in record['operational_sources']:
        checked(source)
    return file_record(path)


def require_gate(output):
    operation = operations_check(output)
    gate = read(output.parent/'launch/validation-gate.json')
    assert gate['status'] == 'passed', 'Semisynthetic validation gate has not passed'
    assert gate['operations_contract']['sha256'] == operation['sha256']
    assert gate['numerical_contract']['sha256'] == file_record(output/'contract.json')['sha256']
    assert gate['included_repetitions'] == list(range(5))
    print('Semisynthetic validation gate and frozen operational sources passed.', flush=True)


def mean_interval(values):
    values = np.asarray(values, float)
    mean = float(values.mean())
    radius = (float(student_t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values)))
              if len(values)>1 else 0.)
    return {'mean': mean, 'ci_low': mean-radius, 'ci_high': mean+radius,
            'mc_interval_available': len(values)>1}


def wilson(success, total):
    z = 1.959963984540054
    rate = success/total
    denominator = 1+z*z/total
    center = (rate+z*z/(2*total))/denominator
    radius = z*np.sqrt(rate*(1-rate)/total+z*z/(4*total*total))/denominator
    return max(0., center-radius), min(1., center+radius)


def coverage_summary(events):
    # Unknown events stay in the repetition denominator, as in the synthetic run.
    events = np.asarray(events, int)
    assert np.isin(events, [-1, 0, 1]).all() and len(events)
    total, successes, unknown = len(events), int(np.sum(events == 1)), int(np.sum(events < 0))
    return {'estimate': successes/total if not unknown else None,
            'full_lower': successes/total, 'full_upper': (successes+unknown)/total,
            'ci_low': wilson(successes, total)[0], 'ci_high': wilson(successes+unknown, total)[1],
            'successes': successes, 'unresolved': unknown, 'denominator': total}


def audit_references(config, output, fun):
    references = {}
    for kind in ['truth', 'nominal']:
        saved = read(output/'references'/kind/'summary.json')
        with np.load(checked(saved['allocation']), allow_pickle=False) as z:
            actions = z['selected_actions']
        parts = fun.evaluate(actions)
        assert actions.shape == (config['N'],)
        assert actions.min() >= -.1-1e-12 and actions.max() <= .2+1e-12
        assert parts['q'].mean() >= .88
        np.testing.assert_allclose(parts[kind].mean(), saved['selected_objective'], atol=1e-10, rtol=0)
        certificate = dual_bound(BandObjective(fun, kind), saved['certificate']['eta'],
                                 tolerance=config['certificate']['fiber_tolerance'],
                                 max_rounds=config['certificate']['max_rounds'])
        np.testing.assert_allclose(certificate['upper_bound'], saved['certificate']['upper_bound'], atol=1e-9, rtol=0)
        references[kind] = saved
    assert references['truth']['global_gap_upper_bound'] <= config['optimizer']['global_gap_tolerance']
    return references


def audit_repetition(config, output, state, fun, repetition, references):
    started = time.perf_counter()
    folder = output/'repetitions'/f'{repetition:06d}'
    summary = read(folder/'summary.json')
    assert summary['repetition'] == repetition
    assert summary['contract']['sha256'] == file_record(output/'contract.json')['sha256']
    assert len(summary['arms']) == 15
    expected_pairs = {(n, m) for n in config['noise_settings'] for m in METHODS}
    assert {(a['noise'], a['method']) for a in summary['arms']} == expected_pairs
    with np.load(folder/'responses.npz', allow_pickle=False) as z:
        responses = dict(z)
    innovation = np.random.default_rng(np.random.SeedSequence(
        [config['seeds']['observations'], repetition])).standard_normal(config['n'])
    np.testing.assert_array_equal(innovation, responses['innovation'])
    expected_response = state['calibration_truth'][None, :]+state['noise_sd']*innovation
    np.testing.assert_array_equal(expected_response, responses['responses'])
    signs = 2*np.random.default_rng(np.random.SeedSequence(
        [config['seeds']['multipliers'], repetition])).integers(
            0, 2, size=(config['bootstrap']['B'], config['n']), dtype=np.int8).astype(float)-1
    assert hashlib.sha256(signs.tobytes()).hexdigest() == str(responses['multiplier_sha256'])
    X = state['phi']
    rows = []
    maxima = dict(beta=0., bootstrap_refit=0., continuous_statistic=0., allocation=0., certificate=0.)
    for arm in summary['arms']:
        cal = arm['calibration']
        with np.load(checked(cal['band']), allow_pickle=False) as z:
            band = dict(z)
        method = arm['method']
        kappa = None if method == 'ols' else float(method.removeprefix('wls-kappa-'))
        expected_weights = (np.ones(config['n']) if kappa is None else
                            np.minimum(1., kappa*config['p']/config['n']/state['leverage']))
        np.testing.assert_array_equal(band['weights'], expected_weights)
        w, sqrtw = band['weights'], np.sqrt(band['weights'])
        response = expected_response[config['noise_settings'].index(arm['noise'])]-state['calibration_nominal']
        beta = np.linalg.lstsq(sqrtw[:, None]*X, sqrtw*response, rcond=None)[0]
        covariance = np.linalg.inv(X.T@(w[:, None]*X))
        maxima['beta'] = max(maxima['beta'], float(np.max(np.abs(beta-band['beta']))))
        statistics = band['bootstrap_statistics']
        assert len(statistics) == config['bootstrap']['B'] and np.isfinite(statistics).all()
        critical_index = int(np.argsort(statistics)[config['bootstrap']['order_statistic']-1])
        assert float(band['critical']) == statistics[critical_index]
        fitted = X@beta
        for b in sorted({0, len(signs)//2, len(signs)-1, critical_index}):
            refit = np.linalg.lstsq(sqrtw[:, None]*X,
                sqrtw*(fitted+(response-fitted)*signs[b]), rcond=None)[0]
            error = refit-beta
            maxima['bootstrap_refit'] = max(maxima['bootstrap_refit'],
                float(np.max(np.abs(error-band['bootstrap_coefficient_errors'][b]))))
            statistic = independent_statistic(fun.premium, fun.hinge, covariance, error)
            maxima['continuous_statistic'] = max(maxima['continuous_statistic'], abs(statistic-statistics[b]))
        target = TargetSupremum(fun.premium, fun.hinge, band['triangular'])
        polynomial = polynomial_coverage_audit(target, band['beta']-BETA, float(band['critical']))
        covered = cal['transferred_coverage']
        if covered is not None and abs(polynomial['maximum_quadratic_violation']) > 1e-10:
            assert covered == polynomial['covered']
        residual_statistic = independent_statistic(fun.premium, fun.hinge, covariance, band['beta']-BETA)
        if abs(residual_statistic-float(band['critical'])) > 1e-8:
            assert bool(residual_statistic <= float(band['critical'])) == cal['residual_coverage']
        with np.load(checked(arm['allocation']), allow_pickle=False) as z:
            actions = z['selected_actions']
        assert actions.shape == (config['N'],) and np.isfinite(actions).all()
        assert actions.min() >= -.1-1e-12 and actions.max() <= .2+1e-12
        p, t = fun.premium, fun.hinge
        q = expit(fun.intercept-fun.slope*actions)
        truth = q*(p*(1+actions)-fun.loss)
        nominal = truth+p*(.1*actions+.025*np.maximum(actions-t, 0))
        design = np.column_stack([np.ones(len(actions)), p*np.maximum(actions, 0),
                                  p*np.maximum(-actions, 0), p*np.maximum(actions-t, 0)])
        scale = np.sqrt(np.einsum('ij,ij->i', design@covariance, design))
        lower = nominal+np.minimum(0., design@band['beta']-float(band['critical'])*scale)
        discrepancy = max(abs(float(lower.mean())-arm['selected_objective']),
                          abs(float(truth.mean())-arm['selected_true_profit']),
                          abs(float(q.mean())-arm['selected_acceptance']))
        maxima['allocation'] = max(maxima['allocation'], discrepancy)
        assert q.mean() >= .88
        obj = BandObjective(fun, 'lower', band['beta'], band['triangular'], band['critical'])
        certificate = dual_bound(obj, arm['certificate']['eta'],
            tolerance=config['certificate']['fiber_tolerance'], max_rounds=config['certificate']['max_rounds'])
        maxima['certificate'] = max(maxima['certificate'],
            abs(certificate['upper_bound']-arm['certificate']['upper_bound']))
        assert certificate['upper_bound'] >= lower.mean()-1e-7
        gap = max(0., certificate['upper_bound']-float(lower.mean()))
        np.testing.assert_allclose(gap, arm['global_gap_upper_bound'], atol=1e-9, rtol=0)
        gap_pass = bool(gap <= config['optimizer']['global_gap_tolerance'])
        assert gap_pass == arm['global_gap_pass']
        regret = max(0., references['truth']['selected_true_profit']-float(truth.mean()))
        np.testing.assert_allclose(regret, arm['regret_interval'][0], atol=1e-10, rtol=0)
        if covered:
            assert arm['regret_interval'][1] <= arm['width_plus_gaps']+1e-6
        rows.append(dict(repetition=repetition, noise=arm['noise'], method=method, kappa=kappa,
            transferred_coverage=-1 if covered is None else int(covered),
            residual_coverage=int(cal['residual_coverage']), regret=regret,
            regret_upper=arm['regret_interval'][1], full_width=arm['reference_full_width'],
            regret_bound=arm['width_plus_gaps'], gap_upper=gap, gap_pass=gap_pass,
            feasible=True, mean_acceptance=float(q.mean()), mean_price=float(actions.mean()),
            mean_true_profit=float(truth.mean()), solver_termination=arm['solver']['message'],
            iterations=arm['solver']['steps'], calibration_seconds=cal['seconds'],
            optimization_seconds=arm['optimization_seconds'], certificate_seconds=arm['certificate_seconds'],
            minimum_information_retention=cal['minimum_information_retention'],
            fraction_clipped=cal['fraction_clipped'], critical=cal['critical']))
    for metric, tolerance in [('beta', 1e-10), ('bootstrap_refit', 1e-10),
                              ('continuous_statistic', 1e-8), ('allocation', 1e-8), ('certificate', 1e-9)]:
        assert maxima[metric] < tolerance, (metric, maxima[metric])
    audit = dict(repetition=repetition, status='passed', maxima=maxima,
                 summary=file_record(folder/'summary.json'), audit_seconds=time.perf_counter()-started,
                 calibrated_gap_failures=sum(not r['gap_pass'] for r in rows),
                 unresolved_coverage=sum(r['transferred_coverage']<0 for r in rows),
                 recorded_stage_seconds=sum(summary[k] for k in
                    ['calibration_seconds', 'optimization_seconds', 'certificate_seconds']))
    return rows, audit


def aggregate(rows, references):
    data = pd.DataFrame(rows)
    summaries, comparisons = [], []
    for (noise, method), group in data.groupby(['noise', 'method'], sort=False):
        coverage = coverage_summary(group.transferred_coverage)
        residual = coverage_summary(group.residual_coverage)
        regret = mean_interval(group.regret)
        summaries.append(dict(noise=noise, method=method, kappa=group.kappa.iloc[0],
            **{f'coverage_{k}': v for k,v in coverage.items()},
            **{f'residual_coverage_{k}': v for k,v in residual.items()},
            **{f'regret_{k}': v for k,v in regret.items()},
            regret_numerical_upper_mean=float(group.regret_upper.mean()),
            regret_ci_high_including_oracle_gap=regret['ci_high']+references['truth']['global_gap_upper_bound'],
            maximum_gap=float(group.gap_upper.max()), unresolved_gaps=int((~group.gap_pass).sum()),
            mean_full_width=float(group.full_width.mean()),
            mean_solve_seconds=float(group.optimization_seconds.mean())))
        if method != 'ols':
            baseline = data[(data.noise == noise)&(data.method == 'ols')]
            paired = group.merge(baseline, on='repetition', suffixes=('_wls', '_ols'), validate='one_to_one')
            comparisons.append(dict(noise=noise, method=method, kappa=group.kappa.iloc[0],
                repetitions=len(paired), contrast='WLS minus OLS', **mean_interval(paired.regret_wls-paired.regret_ols)))
    return data, pd.DataFrame(summaries), pd.DataFrame(comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['gate', 'require-gate', 'collect', 'preview'], required=True)
    parser.add_argument('--destination', type=Path)
    args = parser.parse_args()
    config = read(DEFAULT_CONFIG)
    output = Path(config['output'])
    if args.stage == 'require-gate':
        require_gate(output)
        return
    started = time.perf_counter()
    operations = None if args.stage == 'preview' else operations_check(output)
    contract, state, fun = load(config, output)
    checked(contract['calibration_input']); checked(contract['optimization_input'])
    np.testing.assert_allclose(np.mean(state['noise_sd']**2, axis=1), .0595, atol=1e-15, rtol=0)
    assert np.linalg.matrix_rank(state['phi']) == config['p']
    references = audit_references(config, output, fun)
    expected = list(range(1 if args.stage == 'preview' else 5 if args.stage == 'gate' else config['repetitions']))
    destination = args.destination or (output.parent/'launch' if args.stage == 'gate' else output.parent/'report')
    destination.mkdir(parents=True, exist_ok=True)
    audits, rows, missing, failures = [], [], [], []
    for repetition in expected:
        if not (output/'repetitions'/f'{repetition:06d}'/'summary.json').exists():
            missing.append(repetition)
            continue
        try:
            records, audit = audit_repetition(config, output, state, fun, repetition, references)
            rows.extend(records); audits.append(audit)
            print(f'Semisynthetic audit: repetition {repetition}, {audit["audit_seconds"]:.1f}s, '
                  f'gap failures={audit["calibrated_gap_failures"]}', flush=True)
        except Exception as error:
            failures.append({'repetition': repetition, 'exception': repr(error)})
    gap_failures = sum(a['calibrated_gap_failures'] for a in audits)
    unknown = sum(a['unresolved_coverage'] for a in audits)
    status = 'passed' if not (missing or failures or gap_failures or unknown) else 'unresolved'
    payload = dict(experiment='Semisynthetic experiment', stage=args.stage, status=status,
        numerical_contract=file_record(output/'contract.json'), operations_contract=operations,
        included_repetitions=[a['repetition'] for a in audits], expected_repetitions=expected,
        missing_repetitions=missing, audit_failures=failures, audits=audits,
        calibrated_gap_failures=gap_failures, unresolved_coverage=unknown,
        nominal_reference_gap=references['nominal']['global_gap_upper_bound'],
        nominal_reference_note='Feasible repository reference; 1e-6 global-gap target remains unresolved.',
        true_reference_gap=references['truth']['global_gap_upper_bound'],
        seconds=time.perf_counter()-started, source=file_record(__file__))
    if args.stage == 'gate':
        assert expected == list(range(5))
        payload['resume_check'] = read(output.parent/'launch/resume-verification.json')
        assert payload['resume_check']['status'] == 'passed'
        timings = [a['recorded_stage_seconds'] for a in audits]
        if timings:
            payload['projection'] = dict(workers=16, bulk_repetitions=195,
                slowest_validation_repetition_seconds=max(timings),
                bulk_compute_hours_from_slowest_validation=float(np.ceil(195/16)*max(timings)/3600),
                allowance_fraction=.3, excludes='Queue, preemption, and final collection')
        write_json_atomic(destination/'validation-gate.json', payload)
    else:
        if rows:
            data, summary, comparisons = aggregate(rows, references)
            data.to_csv(destination/'per_repetition_metrics.csv', index=False)
            summary.to_csv(destination/'summary.csv', index=False)
            comparisons.to_csv(destination/'paired_regret_comparisons.csv', index=False)
            from scratch.semisynthetic_reporting import render
            render(config, output, destination, summary, references, len(audits), preview=args.stage == 'preview')
        payload['planned_repetitions'] = config['repetitions']
        payload['complete'] = args.stage == 'collect' and len(audits) == config['repetitions'] and not failures
        write_json_atomic(destination/'verification.json', payload)
        write_json_atomic(destination/'summary.json', payload)
        (destination/'RESULTS.txt').write_text(
            f'Semisynthetic experiment: {len(audits)}/{config["repetitions"]} repetitions audited.\n'
            f'Numerical status: {status}. Missing repetitions: {missing}; audit failures: {failures}.\n'
            f'Calibrated gaps above 1e-6: {gap_failures}; unresolved coverage events: {unknown}.\n'
            f'Nominal reference remains feasible with gap bound {payload["nominal_reference_gap"]:.6g}.\n'
            'Coverage unknowns remain in the repetition denominator. Paired regret uses common innovations.\n'
            'The three main figures are coverage, true regret, and representative calibration bands.\n')
    print({k: payload[k] for k in ['experiment', 'status', 'missing_repetitions', 'audit_failures',
                                  'calibrated_gap_failures', 'unresolved_coverage', 'seconds']}, flush=True)
    if status != 'passed':
        raise RuntimeError('Semisynthetic numerical checks unresolved; inspect saved audit. Scientific failures are retained.')


if __name__ == '__main__':
    main()
