"""Fixed-design contextual protocol of the polynomial wild-envelope family."""

from dataclasses import replace
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

from experiments.launch import LaunchPlan
from experiments.provenance import file_record, read_json, save_arrays_atomic, write_json_atomic
from experiments.seeds import derive_seed
from experiments.slurm import CPU_PROFILE
from .feature_wild import WildFeatureDesign, full_design_weights
from .target_supremum import PolynomialTargetSupremum
from .contextual_polynomial import (TotalDegreeBasis, synthetic_parameters, synthetic_values,
    fiber_geometry, evaluate_fibers, fiber_coverage, FiberObjective, solve_fibers, optimize_lower)


def load_contextual_manifest(path, payload):
    """Validate the new protocol while leaving historical manifests unchanged."""
    from .wild_study import WildEnvelopeManifest
    p = payload
    if p.get('protocol') == 'thesis_target_supremum':
        return _load_target_manifest(path, payload)
    if p['functions'] != {'mu': [.1, .2, -.15, .1], 'b': [.8, .15, .1],
                          'truth_curvature': -1., 'predictor_curvature': -.8}:
        raise ValueError('The scientific protocol freezes the supplied objective functions.')
    if p['target'] != {'contexts': 'independent_fixed', 'actions': 'real_line'}:
        raise ValueError('Require independent fixed contexts and unrestricted actions.')
    if p['band_target'] != 'residual' or p['transfer'] != 'asymmetric':
        raise ValueError('Require asymmetric residual transfer.')
    if p['bootstrap'] != {'B': p['bootstrap']['B'], 'delta': .05, 'multipliers': 'rademacher',
                          'residuals': 'raw', 'calibration': 'coefficient_ellipsoid'}:
        raise ValueError('Require fixed-feature 95% raw Rademacher coefficient calibration.')
    for key in ('n', 'evaluation_contexts', 'repetitions', 'repetitions_per_task'):
        if type(p[key]) is not int or p[key] < 1:
            raise ValueError(f'Invalid {key}.')
    if type(p['degree']) is not int or not 0 <= p['degree'] <= 5:
        raise ValueError('Require degree 0..5.')
    if p['n'] < 3 or p['bootstrap']['B'] < 2:
        raise ValueError('Insufficient observations or draws.')
    if p['design']['tail_fraction'] not in (0., .05) or p['design']['offset'] not in (0., .25, .5, .75):
        raise ValueError('Invalid declared design.')
    if p['design']['jitter_sd'] != .2 or p['design']['tail_shift'] != 1.25:
        raise ValueError('Require the specified logging mixture scales.')
    if p['noise'] != {'central_sd': .1, 'outside_sd': 1., 'central_distance': .6,
                      'homoskedastic': 'match_design_average_variance'}:
        raise ValueError('Require the specified variance-matched noise.')
    if p['noise_settings'] != ['homoskedastic', 'heteroskedastic']:
        raise ValueError('Require the paired variance-matched noise settings.')
    if not p['kappas'] or any(not np.isfinite(k) or k <= 0 for k in p['kappas']):
        raise ValueError('Invalid leverage thresholds.')
    if p['optimizer']['method'] != 'first_order' or p['optimizer']['step_rule'] != 'l-bfgs-b':
        raise ValueError('Require repository first-order L-BFGS-B.')
    if set(p['seeds']) != {'contexts', 'actions', 'profile', 'observations', 'method'}:
        raise ValueError('Require existing named seed ownership.')
    if len(set(p['seeds'].values())) != 5 or any(type(v) is not int or v < 0 for v in p['seeds'].values()):
        raise ValueError('Require distinct nonnegative seed roots.')
    if not p['name'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in p['name']):
        raise ValueError('Unsafe result name.')
    return WildEnvelopeManifest(p, Path(path).resolve(), SimpleNamespace(**p['launch']))


def _load_target_manifest(path, p):
    """Validate the explicit quartic revision without relaxing the old protocol."""
    from .wild_study import WildEnvelopeManifest
    required = {
        'functions': {'model': 'shifted_quartic', 'shift': .2, 'quartic_coefficient': 6.25, 'predictor_offset': .05},
        'design': {'logging': 'gaussian', 'jitter_sd': .2},
        'noise': {'central_sd': .1, 'outside_sd': 1., 'high_fraction': .05, 'homoskedastic': 'match_design_average_variance'},
        'noise_settings': ['homoskedastic', 'random_high_variance', 'high_leverage_variance'],
        'target': {'contexts': 'independent_fixed', 'actions': 'real_line'},
        'degree': 3, 'band_target': 'residual', 'transfer': 'asymmetric',
    }
    for key, value in required.items():
        if p[key] != value:
            raise ValueError(f'Invalid target-supremum protocol field: {key}.')
    bootstrap = p['bootstrap']
    if {k: v for k, v in bootstrap.items() if k != 'B'} != {
            'delta': .05, 'multipliers': 'rademacher', 'residuals': 'raw', 'calibration': 'target_supremum'}:
        raise ValueError('Require raw-residual target-supremum calibration.')
    for key in ('n', 'evaluation_contexts', 'repetitions', 'repetitions_per_task'):
        if type(p[key]) is not int or p[key] < 1:
            raise ValueError(f'Invalid {key}.')
    if p['n'] <= 35 or p['n'] % 20 or type(bootstrap['B']) is not int or bootstrap['B'] < 2:
        raise ValueError('Require n > 35 divisible by 20 and at least two bootstrap draws.')
    if p['kappas'] != [1, 1.5, 2, 3]:
        raise ValueError('Require the four prespecified leverage thresholds.')
    for key in ('contexts', 'actions', 'profile', 'observations', 'method'):
        if type(p['seeds'][key]) is not int or p['seeds'][key] < 0:
            raise ValueError('Require separate named nonnegative seed roots.')
    o = p['optimizer']
    if o['method'] != 'first_order' or o['step_rule'] != 'l-bfgs-b' or not o['starts']:
        raise ValueError('Require repository first-order optimization.')
    if min(o['t_steps'], o['gradient_tolerance'], o['ftol'], o['global_gap_tolerance']) <= 0:
        raise ValueError('Invalid optimizer settings.')
    if not p['name'] or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in p['name']):
        raise ValueError('Unsafe result name.')
    return WildEnvelopeManifest(p, Path(path).resolve(), SimpleNamespace(**p['launch']))


def _target_environment(p):
    """Freeze Gaussian logging, independent targets, and outcome-free noise groups."""
    n, seeds = p['n'], p['seeds']
    x = np.random.default_rng(seeds['contexts']).normal(size=(n, 3))
    evaluation_seed = derive_seed(seeds['contexts'], 'independent_optimization_contexts')
    evaluation_x = np.random.default_rng(evaluation_seed).normal(size=(p['evaluation_contexts'], 3))
    jitter = np.random.default_rng(seeds['actions']).normal(size=n)
    actions = x[:, 0]+.2*jitter
    basis = TotalDegreeBasis(x, actions, 3, quartic=True)
    phi = basis.evaluate(x, actions)
    leverage = WildFeatureDesign(phi).leverage
    count = n//20
    random_group = np.random.default_rng(seeds['profile']).permutation(n)[:count]
    high_group = np.lexsort((np.arange(n), -leverage))[:count]
    examples = np.array([np.argmin(abs(leverage-np.quantile(leverage, q))) for q in (.5, .99)])
    random_sd, high_sd = np.full(n, .1), np.full(n, .1)
    random_sd[random_group], high_sd[high_group] = 1., 1.
    return dict(x=x, actions=actions, evaluation_x=evaluation_x, jitter=jitter, tails=np.zeros(n),
        sigma_homoskedastic=np.full(n, np.sqrt(.0595)), sigma_random_high_variance=random_sd,
        sigma_high_leverage_variance=high_sd, sigma_heteroskedastic=high_sd,
        features=phi, mapping=basis.fibers(evaluation_x), powers=basis.powers,
        center=basis.center, scale=basis.scale, support=np.quantile(.2*jitter, [.05, .95]),
        evaluation_seed=np.array(evaluation_seed), random_high_rows=random_group, high_leverage_rows=high_group,
        example_indices=examples, example_mapping=basis.fibers(x[examples]), full_leverage=leverage)


def _environment(p):
    if p.get('protocol') == 'thesis_target_supremum':
        return _target_environment(p)
    n, seeds = p['n'], p['seeds']
    x = np.random.default_rng(seeds['contexts']).normal(size=(n, 3))
    evaluation_seed = derive_seed(seeds['contexts'], 'independent_optimization_contexts')
    evaluation_x = np.random.default_rng(evaluation_seed).normal(size=(p['evaluation_contexts'], 3))
    jitter = np.random.default_rng(seeds['actions']).normal(size=n)
    assignment = np.random.default_rng(seeds['profile']).permutation(n)
    count = int(round(n*p['design']['tail_fraction']))
    tails = np.zeros(n)
    tails[assignment[:count//2]] = p['design']['tail_shift']
    tails[assignment[count//2:count]] = -p['design']['tail_shift']
    mu, _ = synthetic_parameters(x)
    r = p['design']['offset']+p['design']['jitter_sd']*jitter+tails
    actions = mu+r
    sigma = np.where(abs(r-p['design']['offset']) <= p['noise']['central_distance'],
                     p['noise']['central_sd'], p['noise']['outside_sd'])
    hom = float(np.sqrt(np.mean(sigma**2)))
    basis = TotalDegreeBasis(x, actions, p['degree'])
    phi, mapping = basis.evaluate(x, actions), basis.fibers(evaluation_x)
    return dict(x=x, actions=actions, evaluation_x=evaluation_x, jitter=jitter, tails=tails,
                sigma_heteroskedastic=sigma, sigma_homoskedastic=np.full(n, hom),
                features=phi, mapping=mapping, powers=basis.powers, center=basis.center, scale=basis.scale,
                support=np.quantile(r, [.05, .95]), evaluation_seed=np.array(evaluation_seed))


def _sources():
    root = Path(__file__).resolve().parents[3]
    names = ['src/experiments/envelopes/contextual_study.py', 'src/experiments/envelopes/contextual_polynomial.py',
             'src/experiments/envelopes/feature_wild.py', 'src/experiments/envelopes/quadratic.py',
             'src/experiments/envelopes/target_supremum.py', 'src/experiments/envelopes/polynomial_study.py',
             'src/experiments/offline_bootstrap_math.py', 'src/experiments/seeds/streams.py',
             'src/experiments/provenance.py', 'src/experiments/policy_utils.py', 'src/objective/base.py',
             'src/objective/utils.py', 'src/experiments/results.py', 'MATH.md']
    names += [str(q.relative_to(root)) for q in (root/'src/optimization').rglob('*.py')]
    return root, [root/n for n in names]


def _designs(p, state):
    phi = state['features']
    base = WildFeatureDesign(phi)
    designs, metadata = {}, {}
    for label, kappa in [('ols', None), *[(f'wls-{k:g}', k) for k in p['kappas']]]:
        weights, diag = (np.ones(len(phi)), {'tau': None, 'kappa': None, 'information_retention': 1.,
                          'downweighted_rows': 0}) if kappa is None else full_design_weights(phi, kappa)
        design = WildFeatureDesign(phi, weights=weights)
        designs[label] = (design, fiber_geometry(state['mapping'], design.triangular))
        if p.get('protocol') == 'thesis_target_supremum':
            design.target_supremum = PolynomialTargetSupremum(state['mapping'], design.triangular)
        sigma2 = state['sigma_heteroskedastic']**2
        diag.update(n=len(phi), p=phi.shape[1], rank=phi.shape[1], condition_number=design.condition_number,
                    max_full_leverage=float(base.leverage.max()), max_weighted_leverage=float(design.leverage.max()),
                    downweighted_fraction=float(np.mean(weights < 1)),
                    noise_leverage_pearson=float(np.corrcoef(base.leverage, sigma2)[0, 1]),
                    noise_leverage_spearman=float(spearmanr(base.leverage, sigma2).statistic),
                    tail_mean_leverage=float(np.mean(base.leverage[state['tails'] != 0])) if np.any(state['tails']) else None,
                    central_mean_leverage=float(np.mean(base.leverage[state['tails'] == 0])),
                    high_noise_rows=int(np.sum(state['sigma_heteroskedastic'] == 1)))
        metadata[label] = diag
    return designs, metadata


def prepare_contextual(manifest, runs_root):
    """Create or verify immutable inputs and numerical-source provenance."""
    p = manifest.payload
    project = Path(runs_root)/manifest.name
    project.mkdir(parents=True, exist_ok=True)
    root, sources = _sources()
    payload = {'manifest': p, 'sources': [file_record(s) for s in sources],
               'packages': {n: version(n) for n in ('numpy', 'scipy', 'sympy')}}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    with (project/'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (project/'contract.json').exists():
            saved = read_json(project/'contract.json')
            if saved['sha256'] != digest or saved['inputs'] != file_record(project/'inputs.npz'):
                raise ValueError('Changed source/input contract; preserve completed outputs and choose a fresh location.')
            for record in saved['artifacts']:
                if record != file_record(record['path']):
                    raise ValueError('Corrupt prepared artifact.')
            with np.load(project/'inputs.npz', allow_pickle=False) as data:
                state = dict(data)
        else:
            state = _environment(p)
            try:
                designs, metadata = _designs(p, state)
            except ValueError as exc:
                write_json_atomic(project/'skipped.json', {'reason': str(exc), 'config': p})
                raise
            arrays = {}
            for label, (design, squared) in designs.items():
                arrays.update({f'{label}_weights': design.weights, f'{label}_leverage': design.leverage,
                               f'{label}_triangular': design.triangular, f'{label}_squared': squared})
            quartic = p.get('protocol') == 'thesis_target_supremum'
            _, b = synthetic_parameters(state['evaluation_x'], quartic=quartic)
            reference = {}
            for label in ('nominal', 'oracle'):
                obj = FiberObjective(b, oracle=label == 'oracle', quartic=quartic)
                actions, trace = solve_fibers(obj, np.full(len(b), .25), p['optimizer'])
                analytical = (np.full(len(b), .2) if quartic else b/1.6) if label == 'nominal' else np.zeros(len(b))
                np.testing.assert_allclose(actions, analytical, atol=1e-8, rtol=1e-8)
                arrays[f'{label}_r'] = actions
                reference[label] = {'solver': trace, 'max_analytical_error': float(np.max(abs(actions-analytical))),
                                    'mean_regret': float(np.mean(actions**2+(6.25*actions**4 if quartic else 0)))}
            save_arrays_atomic(project/'inputs.npz', **state)
            save_arrays_atomic(project/'geometry.npz', **arrays)
            write_json_atomic(project/'design.json', metadata)
            write_json_atomic(project/'reference.json', reference)
            write_json_atomic(project/'resolved_config.json', p)
            snapshots = []
            for source in sources:
                destination = project/'sources'/source.relative_to(root)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
                snapshots.append(file_record(destination))
            guide = 'synthetic_target_supremum.md' if quartic else 'synthetic_manuscript.md'
            shutil.copy2(root/'docs'/guide, project/'EXPERIMENT.md')
            saved = {'sha256': digest, 'contract': payload, 'inputs': file_record(project/'inputs.npz'),
                     'artifacts': [file_record(project/name) for name in ('geometry.npz', 'design.json', 'reference.json')],
                     'source_snapshots': snapshots, 'source_root': str(root),
                     'repository_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()}
            write_json_atomic(project/'contract.json', saved)
    designs, _ = _designs(p, state)
    return project, digest, state, designs


def run_contextual_repetition(p, index, project, digest, state, designs):
    """Save one paired response/bootstrap/optimization repetition across methods."""
    stem = project/'repetitions'/f'rep-{index:03d}'
    if stem.with_suffix('.json').exists():
        record = read_json(stem.with_suffix('.json'))
        if record['contract_sha256'] != digest or record['arrays'] != file_record(stem.with_suffix('.npz')):
            raise ValueError('Changed completed repetition.')
        return record
    started = time.perf_counter()
    quartic = p.get('protocol') == 'thesis_target_supremum'
    seeds = {k: derive_seed(p['seeds'][k], f'repetition:{index}') for k in ('observations', 'method')}
    z = np.random.default_rng(seeds['observations']).normal(size=p['n'])
    signs = 2*np.random.default_rng(seeds['method']).integers(0, 2, size=(p['bootstrap']['B'], p['n']), dtype=np.int8)-1
    truth_residual = synthetic_values(state['x'], state['actions'], quartic=quartic)[2]
    _, b = synthetic_parameters(state['evaluation_x'], quartic=quartic)
    arrays, rows, solver = {'innovations': z, 'multipliers': signs}, [], {}
    quad_x, quad_w = np.polynomial.legendre.leggauss(p['reporting']['quadrature_points'])
    support_points = (state['support'][0]+state['support'][1])/2+np.diff(state['support'])[0]/2*quad_x
    for noise in p['noise_settings']:
        y = truth_residual+state[f'sigma_{noise}']*z
        arrays[f'{noise}_residual_observations'] = y
        for label, (design, norm_squared) in designs.items():
            key = f'{noise}_{label}'
            method_started = time.perf_counter()
            beta = design.fit(y)
            residuals = y-design.design@beta
            errors, statistics = design.bootstrap_errors(residuals, signs)
            calibration_timing = {}
            if quartic:
                statistics, calibration_timing = design.target_supremum.statistics(errors)
            order = math.ceil(len(signs)*(1-p['bootstrap']['delta']))-1
            critical = float(np.partition(statistics, order)[order])
            if index == 0:
                for j in (0, len(signs)-1):
                    refit = np.linalg.lstsq(design.sqrt_weights[:, None]*design.design,
                        design.sqrt_weights*(design.design@beta+residuals*signs[j]), rcond=None)[0]
                    np.testing.assert_allclose(refit-beta, errors[j], atol=1e-9, rtol=1e-8)
            fitted = np.einsum('npj,p->nj', state['mapping'], beta)
            squared = critical**2*norm_squared
            events, refinements, failures = [], 0, []
            for j in range(len(b)):
                try:
                    event, refined = fiber_coverage(b[j], fitted[j], squared[j], state['support'], quartic=quartic)
                    refinements += refined
                except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
                    event = np.full(4, -1, dtype=np.int8)
                    failures.append({'context': j, 'reason': str(exc)})
                events.append(event)
            events = np.asarray(events)
            r, gap, intervals, success, diagnostics = optimize_lower(b, fitted, squared, p['optimizer'], quartic=quartic)
            _, _, lower0, upper0 = evaluate_fibers(fitted, squared, np.zeros(len(b)))
            h, width, low, high = evaluate_fibers(fitted, squared, support_points[:, None])
            truth_grid = (-.6*support_points[:, None]+1.5*support_points[:, None]**2-5*support_points[:, None]**3
                          if quartic else -.2*support_points[:, None]**2-b*support_points[:, None])
            support_width = float(quad_w@np.mean(low+high, axis=1)/2)
            mse = float(quad_w@np.mean((h-truth_grid)**2, axis=1)/2)
            projection_beta = design.fit(truth_residual)
            projection = np.einsum('npj,p->nj', state['mapping'], projection_beta)
            projection_grid = np.polynomial.polynomial.polyval(support_points[:, None], projection.T, tensor=False)
            approximation = float(quad_w@np.mean((projection_grid-truth_grid)**2, axis=1)/2)
            estimation = float(quad_w@np.mean((h-projection_grid)**2, axis=1)/2)
            joint = [0 if np.any(events[:, j] == 0) else (-1 if np.any(events[:, j] < 0) else 1) for j in range(4)]
            regret = r*r+(6.25*r**4 if quartic else 0.)
            bound = lower0+upper0+gap
            row = {'repetition': index, 'noise': noise, 'method': label, 'kappa': None if label == 'ols' else float(label[4:]),
                   'residual_global': joint[0], 'transferred_global': joint[1],
                   'residual_support': joint[2], 'transferred_support': joint[3],
                   'regret': float(np.mean(regret)), 'width_at_truth': float(np.mean(lower0+upper0)),
                   'mean_support_width': support_width, 'residual_rmse': float(np.sqrt(mse)),
                   'oracle_representation_rmse': float(np.sqrt(approximation)),
                   'residual_estimation_rmse': float(np.sqrt(estimation)),
                   'critical': critical, 'max_gap_upper': float(np.nanmax(gap)) if np.isfinite(gap).any() else None,
                   'mean_gap_upper': float(np.mean(gap)) if np.isfinite(gap).all() else None,
                   'unresolved_gaps': int(np.sum(~np.isfinite(gap))), 'solver_success_fraction': float(success.mean()),
                   'optimism': float(np.mean(.6*r-1.5*r*r+5*r**3 if quartic else .2*r*r+b*r)),
                   'mean_regret_bound': float(np.mean(bound)) if np.isfinite(bound).all() else None,
                   'bound_empirically_holds': bool(np.all(regret <= bound+1e-8)),
                   'bound_assumptions_verified': bool(joint[1] == 1 and np.isfinite(gap).all()),
                   'coverage_exact_refinements': int(refinements), 'unresolved_coverage_contexts': len(failures)}
            if quartic and index == 0:
                ef = np.einsum('npj,p->nj', state['example_mapping'], beta)
                ev = critical**2*fiber_geometry(state['example_mapping'], design.triangular)
                er, egap, _, _, ediag = optimize_lower(np.zeros(len(ef)), ef, ev, p['optimizer'], quartic=True)
                arrays.update({f'{key}_example_fitted': ef, f'{key}_example_squared': ev,
                               f'{key}_example_r': er, f'{key}_example_gap': egap})
                diagnostics['illustrative_examples'] = ediag
            row.update(seconds=time.perf_counter()-method_started, calibration_seconds=calibration_timing.get('seconds', 0.))
            if row['bound_assumptions_verified'] and not row['bound_empirically_holds']:
                raise AssertionError('Covered regret bound failed.')
            rows.append(row)
            if quartic:
                print(f'Repetition {index}: {key}: {row["seconds"]:.1f}s; calibration {row["calibration_seconds"]:.1f}s', flush=True)
            diagnostics['calibration'] = calibration_timing
            solver[key] = {**diagnostics, 'coverage_failures': failures}
            arrays.update({f'{key}_{name}': value for name, value in dict(beta=beta, statistics=statistics,
                critical=np.array(critical), fitted=fitted, squared=squared, r=r, gap_upper=gap,
                reference_intervals=intervals, events=events, width_truth=lower0+upper0, bound=bound,
                solver_success=success).items()})
    save_arrays_atomic(stem.with_suffix('.npz'), **arrays)
    record = {'contract_sha256': digest, 'seeds': seeds, 'rows': rows, 'solver': solver,
              'arrays': file_record(stem.with_suffix('.npz')), 'seconds': time.perf_counter()-started}
    write_json_atomic(stem.with_suffix('.json'), record)
    print(f'Repetition {index+1}/{p["repetitions"]}: {record["seconds"]:.1f}s, '+
          f'max gap {max(r["max_gap_upper"] or 0 for r in rows):.3g}', flush=True)
    return record


def build_contextual_launch_plan(manifest, *, runs_root=None, force=False):
    """Reuse the shared checkpointed launcher for the first weighting round."""
    if force:
        raise ValueError('Never overwrite completed contextual experiments.')
    p = manifest.payload
    count = math.ceil(p['repetitions']/p['repetitions_per_task'])
    def task(index, context):
        if not 0 <= index < count:
            raise IndexError(index)
        project, digest, state, designs = prepare_contextual(manifest, context.runs_root)
        indices = list(range(index*p['repetitions_per_task'], min((index+1)*p['repetitions_per_task'], p['repetitions'])))
        for i in indices:
            run_contextual_repetition(p, i, project, digest, state, designs)
        return {'repetitions': indices}
    def collect(context):
        if p.get('protocol') == 'thesis_target_supremum':
            from .target_reporting import collect_target
            return collect_target(Path(context.runs_root)/manifest.name)
        from .contextual_reporting import collect_contextual
        return collect_contextual(Path(context.runs_root)/manifest.name)
    def run_all(context):
        project, digest, state, designs = prepare_contextual(manifest, context.runs_root)
        for i in range(p['repetitions']):
            run_contextual_repetition(p, i, project, digest, state, designs)
        return collect(context)
    return LaunchPlan(name=manifest.name, task_count=count, requires_jax=False,
        run_task=task, run_all=run_all, collect=collect, runs_root=runs_root,
        default_launch=manifest.launch.mode, default_array=manifest.launch.array == 'repetition',
        slurm_profile=replace(CPU_PROFILE, partition=p['launch']['partition'],
                              cpus_per_task=p['launch'].get('cpus_per_task', 1),
                              memory=p['launch'].get('memory', '4G'), time=p['launch'].get('time', '00:30:00')))
