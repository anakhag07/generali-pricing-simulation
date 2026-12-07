"""Audit saved quartic outputs and a small exhaustive-bootstrap reference."""

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT)]

import numpy as np
from experiments.provenance import file_record, read_json, write_json_atomic
from experiments.envelopes.contextual_polynomial import evaluate_fibers, _poly
from experiments.envelopes.feature_wild import WildFeatureDesign
from experiments.envelopes.target_supremum import PolynomialTargetSupremum
from experiments.offline_bootstrap_math import strict_conjunction_empty


def verify(project, *, pilot=False):
    project = Path(project)
    started = time.perf_counter()
    contract = read_json(project/'contract.json')
    p = contract['contract']['manifest']
    for artifact in [contract['inputs'], *contract['artifacts'], *contract['source_snapshots']]:
        if file_record(artifact['path']) != artifact:
            raise ValueError('Artifact checksum changed.')
    with np.load(project/'inputs.npz', allow_pickle=False) as saved:
        state = dict(saved)
    with np.load(project/'geometry.npz', allow_pickle=False) as saved:
        geometry = dict(saved)
    max_gap, actions, exact_checks, unresolved = 0., 0, 0, 0
    timings, calibration, pruning = [], [], []
    for index in range(1 if pilot else p['repetitions']):
        record = read_json(project/'repetitions'/f'rep-{index:03d}.json')
        if record['contract_sha256'] != contract['sha256'] or file_record(record['arrays']['path']) != record['arrays']:
            raise ValueError('Repetition checksum changed.')
        timings.append(record['seconds'])
        with np.load(record['arrays']['path'], allow_pickle=False) as rep:
            for row in record['rows']:
                key = f'{row["noise"]}_{row["method"]}'
                r, gap = rep[f'{key}_r'], rep[f'{key}_gap_upper']
                regret = r*r+6.25*r**4
                np.testing.assert_allclose(regret.mean(), row['regret'], atol=1e-13)
                _, _, low, high = evaluate_fibers(rep[f'{key}_fitted'], rep[f'{key}_squared'], np.zeros(len(r)))
                np.testing.assert_allclose(rep[f'{key}_width_truth'], low+high, atol=1e-12)
                np.testing.assert_allclose(rep[f'{key}_bound'], low+high+gap, atol=1e-12)
                events = rep[f'{key}_events']
                for col, name in enumerate(('residual_global', 'transferred_global', 'residual_support', 'transferred_support')):
                    expected = 0 if np.any(events[:, col] == 0) else (-1 if np.any(events[:, col] < 0) else 1)
                    assert row[name] == expected
                stats = rep[f'{key}_statistics']
                np.testing.assert_allclose(np.partition(stats, int(np.ceil(.95*len(stats)))-1)[int(np.ceil(.95*len(stats)))-1], row['critical'])
                if row['transferred_global'] == 1 and np.isfinite(gap).all():
                    assert np.all(regret <= low+high+gap+1e-8)
                unresolved += int(np.sum(~np.isfinite(gap)))+int(np.sum(events < 0))
                max_gap = max(max_gap, float(np.nanmax(gap)))
                actions += len(r)
                info = record['solver'][key]['calibration']
                calibration.append(info['seconds'])
                pruning.append(1-info['fibers_checked']/info['fibers_total'])
                if index == 0:
                    # Independent exact-rational level-set check at one saved action.
                    j = 0
                    fh = -(r[j]-.2)**2-6.25*(r[j]-.2)**4+.05
                    value = fh-evaluate_fibers(rep[f'{key}_fitted'][j:j+1], rep[f'{key}_squared'][j:j+1], r[j:j+1])[2][0]
                    first = np.array([-value-gap[j], .6, -2.5, 5., -6.25])
                    second = np.polynomial.polynomial.polyadd(first, rep[f'{key}_fitted'][j])
                    third = np.polynomial.polynomial.polysub(np.polynomial.polynomial.polymul(second, second), rep[f'{key}_squared'][j])
                    assert strict_conjunction_empty([_poly(first), _poly(second), _poly(third)])
                    exact_checks += 1
            if index == 0:
                for label in ('ols', 'wls-1.5'):
                    design = WildFeatureDesign(state['features'], weights=geometry[f'{label}_weights'])
                    key = f'high_leverage_variance_{label}'
                    y = rep['high_leverage_variance_residual_observations']
                    residual = y-design.design@rep[f'{key}_beta']
                    errors, _ = design.bootstrap_errors(residual, rep['multipliers'][:3])
                    query = PolynomialTargetSupremum(state['mapping'], design.triangular)
                    full, _ = query.statistics(errors, prune=False)
                    np.testing.assert_allclose(full, rep[f'{key}_statistics'][:3], rtol=1e-9, atol=1e-10)
    report = {'status': 'passed', 'scope': 'first full-size repetition' if pilot else 'all repetitions',
        'contract': file_record(project/'contract.json'), 'selected_actions': actions,
        'max_global_gap': max_gap, 'unresolved_checks': unresolved, 'exact_gap_checks': exact_checks,
        'exhaustive_bootstrap_fibers': 6*p['evaluation_contexts'],
        'mean_calibration_pruned_fraction': float(np.mean(pruning)),
        'repetition_seconds': timings, 'calibration_seconds_sum': float(sum(calibration)),
        'audit_seconds': time.perf_counter()-started,
        'numerics': 'Exact rational checks concern saved floating coefficients; fitting roundoff is not enclosed.'}
    if unresolved or max_gap > p['optimizer']['global_gap_tolerance']*(1+1e-12):
        report['status'] = 'unresolved'
    write_json_atomic(project/('pilot_verification.json' if pilot else 'verification.json'), report)
    if report['status'] != 'passed':
        raise RuntimeError('Unresolved checks or excessive solver gaps; inspect verification.')
    print(report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    verify(args.project, pilot=args.pilot)
