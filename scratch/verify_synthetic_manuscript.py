"""Independently audit saved contextual outputs; never refit or optimize."""

import json
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.linalg import solve_triangular
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from experiments.provenance import file_record, read_json, write_json_atomic
from experiments.envelopes.contextual_polynomial import synthetic_parameters, _poly
from experiments.envelopes.polynomial import polynomial_containment
from experiments.offline_bootstrap_math import strict_conjunction_empty


def verify(project):
    project = Path(project)
    contract = read_json(project/'contract.json')
    config = contract['contract']['manifest']
    for rec in [contract['inputs'], *contract['artifacts'], *contract['source_snapshots']]:
        assert file_record(rec['path']) == rec
    with np.load(project/'inputs.npz', allow_pickle=False) as saved:
        state = dict(saved)
    with np.load(project/'geometry.npz', allow_pickle=False) as saved:
        geometry = dict(saved)
    assert len(state['x']) == config['n']
    assert len(state['evaluation_x']) == config['evaluation_contexts']
    assert not np.array_equal(state['x'][:len(state['evaluation_x'])], state['evaluation_x'])
    np.testing.assert_allclose(np.mean(state['sigma_homoskedastic']**2), np.mean(state['sigma_heteroskedastic']**2), atol=1e-15)
    assert np.sum(state['tails'] > 0) == np.sum(state['tails'] < 0) == 25
    assert state['features'].shape[1] == 35
    mu, b = synthetic_parameters(state['evaluation_x'])
    np.testing.assert_allclose(geometry['oracle_r'], 0, atol=1e-8)
    np.testing.assert_allclose(geometry['nominal_r'], b/1.6, atol=1e-8)
    exact_checks = grid_checks = 0
    max_geometry_error = max_width_quadrature_error = 0.
    all_gap, all_failures = [], []
    audited_repetitions = sorted(set([0, config['repetitions']//2, config['repetitions']-1]))
    for index in range(config['repetitions']):
        record = read_json(project/'repetitions'/f'rep-{index:03d}.json')
        assert record['contract_sha256'] == contract['sha256']
        assert file_record(record['arrays']['path']) == record['arrays']
        with np.load(record['arrays']['path'], allow_pickle=False) as rep:
            for row in record['rows']:
                key = f'{row["noise"]}_{row["method"]}'
                r, gap = rep[f'{key}_r'], rep[f'{key}_gap_upper']
                np.testing.assert_allclose(np.mean(r*r), row['regret'], atol=1e-15)
                np.testing.assert_allclose(np.mean(rep[f'{key}_width_truth']), row['width_at_truth'], atol=1e-15)
                np.testing.assert_allclose(np.mean(rep[f'{key}_bound']), row['mean_regret_bound'], atol=1e-15)
                stats = np.sort(rep[f'{key}_statistics'])
                np.testing.assert_equal(rep[f'{key}_critical'], stats[int(np.ceil(.95*len(stats)))-1])
                all_gap.extend(gap)
                all_failures.extend(~rep[f'{key}_solver_success'])
                ev = rep[f'{key}_events']
                # Independently confirm a rational-polynomial witness for every
                # reported global failure, including repetitions outside the grid audit.
                witnesses = set()
                for column in (0, 1):
                    failed = np.flatnonzero(ev[:, column] == 0)
                    if len(failed):
                        witnesses.add(int(failed[0]))
                for i in witnesses:
                    aux, trans = polynomial_containment(_poly([0., -b[i], -.2]),
                        _poly(rep[f'{key}_fitted'][i]), _poly(rep[f'{key}_squared'][i]))
                    np.testing.assert_array_equal([aux, trans], ev[i, :2])
                    exact_checks += 1
                if index not in audited_repetitions:
                    continue
                h, v = rep[f'{key}_fitted'], rep[f'{key}_squared']
                grid = np.linspace(-8, 8, 4001)[:, None]
                gh = pol.polyval(grid, h.T, tensor=False)
                variance = pol.polyval(grid, v.T, tensor=False)
                assert np.all(variance > 0)
                g = -.2*grid**2-b*grid
                residual = np.all(abs(g-gh) <= np.sqrt(variance)+1e-10, axis=0)
                transferred = np.all((g >= -np.maximum(0, np.sqrt(variance)-gh)-1e-10)
                                     & (g <= np.maximum(0, np.sqrt(variance)+gh)+1e-10), axis=0)
                ev = rep[f'{key}_events']
                assert np.all(residual[ev[:, 0] == 1])
                assert np.all(transferred[ev[:, 1] == 1])
                grid_checks += len(b)
                for i in [0, len(b)//4, len(b)//2, 3*len(b)//4, len(b)-1]:
                    aux, trans = polynomial_containment(_poly([0., -b[i], -.2]), _poly(h[i]), _poly(v[i]))
                    np.testing.assert_array_equal([aux, trans], ev[i, :2])
                    val = -.8*r[i]**2+b[i]*r[i]-max(0., np.sqrt(pol.polyval(r[i], v[i]))-pol.polyval(r[i], h[i]))
                    first = pol.polysub([0., b[i], -.8], [val+gap[i]+1e-12])
                    second = pol.polyadd(first, h[i])
                    assert strict_conjunction_empty([_poly(first), _poly(second), _poly(pol.polysub(pol.polymul(second, second), v[i]))])
                    exact_checks += 1
                points, weights = np.polynomial.legendre.leggauss(128)
                offsets = np.mean(state['support'])+np.diff(state['support'])[0]/2*points
                hh = pol.polyval(offsets[:, None], h.T, tensor=False)
                vv = pol.polyval(offsets[:, None], v.T, tensor=False)
                total = np.maximum(0, np.sqrt(vv)-hh)+np.maximum(0, np.sqrt(vv)+hh)
                difference = abs(float(weights@np.mean(total, axis=1)/2)-row['mean_support_width'])
                max_width_quadrature_error = max(max_width_quadrature_error, difference)
                for offset in (-1., 0., 1.):
                    phi = np.einsum('npj,j->np', state['mapping'], offset**np.arange(config['degree']+1))
                    direct = rep[f'{key}_critical']**2*np.sum(solve_triangular(
                        geometry[f'{row["method"]}_triangular'].T, phi.T, lower=True)**2, axis=0)
                    actual = pol.polyval(offset, v.T)
                    max_geometry_error = max(max_geometry_error, float(np.max(abs(actual-direct)/(1+abs(direct)))))
    pdfs = []
    # Font ascent/descent boxes can exceed visible ink; inspect normalized glyph
    # heights and complement this geometric check with rendered visual inspection.
    pymupdf.TOOLS.set_small_glyph_heights(True)
    for path in sorted((project/'figures').glob('*.pdf')):
        doc = pymupdf.open(path)
        assert len(doc) == 1 and len(doc[0].get_text()) > 30
        assert not doc[0].get_images(full=True), 'Expected a vector-only figure.'
        outside = []
        for block in doc[0].get_text('dict')['blocks']:
            for line in block.get('lines', []):
                for span in line['spans']:
                    box = pymupdf.Rect(span['bbox'])
                    if not (doc[0].rect+pymupdf.Rect(-1, -1, 1, 1)).contains(box):
                        outside.append(span['text'])
        assert not outside, (path, outside)
        pdfs.append(file_record(path))
    assert len(pdfs) == 8, 'The first-round report must contain all eight vector figures.'
    result = {'status': 'passed', 'contract': file_record(project/'contract.json'),
              'exact_rational_coverage_and_gap_checks': exact_checks, 'dense_grid_context_checks': grid_checks,
              'audited_repetitions': audited_repetitions, 'all_repetitions_hashes_verified': config['repetitions'],
              'max_gap_upper': float(np.max(all_gap)), 'unresolved_gaps': int(np.sum(~np.isfinite(all_gap))),
              'selected_solver_failure_count': int(np.sum(all_failures)),
              'max_relative_geometry_error': max_geometry_error,
              'max_64_vs_128_quadrature_width_difference': max_width_quadrature_error,
              'vector_pdfs': pdfs, 'source': file_record(__file__)}
    write_json_atomic(project/'verification.json', result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('vector_pdfs','source','contract')}, indent=2))


if __name__ == '__main__':
    verify(sys.argv[1])
