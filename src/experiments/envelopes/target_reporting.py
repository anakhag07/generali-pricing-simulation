"""Saved-array reports for the quartic synthetic optimization-cohort study."""

from pathlib import Path
import numpy as np
import pandas as pd

from experiments.provenance import file_record, read_json, write_json_atomic
from .core import wilson_interval
from .contextual_reporting import _interval, _paired_interval, _json_finite
from .contextual_polynomial import evaluate_fibers

OLS_COLOR, WLS_COLOR, REFERENCE_COLOR = 'C0', '#86002d', '#737373'
NOISE_TITLES = {'homoskedastic': 'Homoskedastic',
    'random_high_variance': 'High variance\nat random rows',
    'high_leverage_variance': 'High variance\nat high leverage'}


def coverage_summary(events):
    """Retain unknowns in the denominator and enclose their Wilson intervals."""
    events = np.asarray(events)
    if not len(events) or not np.isin(events, [-1, 0, 1]).all():
        raise ValueError('Require nonempty success/failure/unknown indicators.')
    success, unknown, total = int(np.sum(events == 1)), int(np.sum(events < 0)), len(events)
    return {'estimate': success/total if not unknown else np.nan,
            'full_lower': success/total, 'full_upper': (success+unknown)/total,
            'ci_low': wilson_interval(success, total)[0],
            'ci_high': wilson_interval(success+unknown, total)[1],
            'unresolved': unknown, 'successes': success, 'denominator': total}


def collect_target(project):
    """Verify immutable artifacts, aggregate repetitions, and render three PDFs."""
    project = Path(project)
    contract = read_json(project/'contract.json')
    for rec in [contract['inputs'], *contract['artifacts'], *contract['source_snapshots']]:
        if file_record(rec['path']) != rec:
            raise ValueError('Corrupt prepared input or numerical snapshot.')
    p = contract['contract']['manifest']
    rows, records = [], []
    for index in range(p['repetitions']):
        path = project/'repetitions'/f'rep-{index:03d}.json'
        record = read_json(path)
        if record['contract_sha256'] != contract['sha256'] or record['arrays'] != file_record(record['arrays']['path']):
            raise ValueError('Corrupt or incompatible repetition.')
        if len(record['rows']) != len(p['noise_settings'])*(len(p['kappas'])+1):
            raise ValueError('Incomplete paired repetition.')
        rows.extend(record['rows'])
        records.append(file_record(path))
    data = pd.DataFrame(rows)
    if data.duplicated(['repetition', 'noise', 'method']).any():
        raise ValueError('Duplicate method/repetition record.')
    data.to_csv(project/'per_repetition_metrics.csv', index=False)
    metrics = ['regret', 'width_at_truth', 'critical', 'mean_gap_upper', 'max_gap_upper',
               'mean_regret_bound', 'solver_success_fraction', 'seconds', 'calibration_seconds']
    events = ['transferred_global', 'residual_global']
    summary, paired = [], []
    for (noise, method), group in data.groupby(['noise', 'method'], sort=False):
        if set(group.repetition) != set(range(p['repetitions'])):
            raise ValueError('Missing repetition in a comparison.')
        row = {'noise': noise, 'method': method, 'kappa': None if method == 'ols' else float(method[4:]),
               'repetitions': len(group)}
        for metric in metrics:
            for key, value in zip(('mean', 'ci_low', 'ci_high'), _interval(group[metric])):
                row[f'{metric}_{key}'] = value
        for event in events:
            row.update({f'{event}_{key}': value for key, value in coverage_summary(group[event]).items()})
        row.update(unresolved_gaps=int(group.unresolved_gaps.sum()),
                   unresolved_coverage_contexts=int(group.unresolved_coverage_contexts.sum()),
                   bound_verified_repetitions=int(group.bound_assumptions_verified.sum()),
                   covered_bound_failures=int(np.sum(group.bound_assumptions_verified & ~group.bound_empirically_holds)))
        summary.append(row)
        if method != 'ols':
            baseline = data[(data.noise == noise) & (data.method == 'ols')].set_index('repetition')
            delta = group.set_index('repetition')
            comparison = {'contrast': 'WLS minus OLS', 'noise': noise, 'method': method}
            for metric in metrics+events:
                a, b = delta[metric], baseline[metric]
                if metric in events:
                    a, b = a.where(a >= 0), b.where(b >= 0)
                for key, value in zip(('mean', 'ci_low', 'ci_high'), _paired_interval(a-b, metric in events)):
                    comparison[f'{metric}_{key}'] = value
            paired.append(comparison)
    for method in data.method.unique():
        aligned = data[(data.noise == 'high_leverage_variance') & (data.method == method)].set_index('repetition')
        random = data[(data.noise == 'random_high_variance') & (data.method == method)].set_index('repetition')
        comparison = {'contrast': 'high-leverage minus random high variance', 'noise': 'paired', 'method': method}
        for key, value in zip(('mean', 'ci_low', 'ci_high'), _interval(aligned.regret-random.regret)):
            comparison[f'regret_{key}'] = value
        paired.append(comparison)
    summary = pd.DataFrame(summary)
    comparisons = pd.DataFrame(paired)
    summary.to_csv(project/'summary.csv', index=False)
    comparisons.to_csv(project/'paired_comparisons.csv', index=False)
    payload = {'config': p, 'rows': summary.to_dict('records'), 'repetition_records': records,
        'source_contract': file_record(project/'contract.json'),
        'coverage_domain': f'All {p["evaluation_contexts"]} independent fixed optimization covariates and all real actions.',
        'uncertainty': 'One joint indicator per repetition; Wilson intervals, retaining unresolved events in the denominator. Student-t intervals use repetition means; paired contrasts use shared innovations and signs.',
        'numerics': 'Polynomial roots, tails and sign cells with rational fallback for saved floating coefficients; all QR roundoff is not enclosed.',
        'total_selected_actions': len(data)*p['evaluation_contexts'],
        'max_global_gap': float(data.max_gap_upper.max()),
        'unresolved_gaps': int(data.unresolved_gaps.sum()),
        'unresolved_coverage_contexts': int(data.unresolved_coverage_contexts.sum()),
        'covered_bound_failures': int(summary.covered_bound_failures.sum())}
    write_json_atomic(project/'summary.json', _json_finite(payload))
    render_target(project, summary)
    lines = [f'Completed {p["repetitions"]} paired repetitions; conditional on the fixed calibration and optimization cohorts.',
        f'Maximum certified global-gap upper bound: {payload["max_global_gap"]:.8g}.',
        f'Unresolved gaps: {payload["unresolved_gaps"]}; unresolved coverage contexts: {payload["unresolved_coverage_contexts"]}.',
        f'Covered regret-bound failures: {payload["covered_bound_failures"]}.',
        'Nominal regret: 0.05; oracle regret: 0 (repository outputs independently checked).']
    for noise in p['noise_settings']:
        row = comparisons[(comparisons.contrast == 'WLS minus OLS') & (comparisons.noise == noise)
                          & (comparisons.method == 'wls-1.5')].iloc[0]
        lines.append(f'{noise}: paired WLS-minus-OLS regret at kappa=1.5: {row.regret_mean:.8g}, '
                     f'95% MC interval [{row.regret_ci_low:.8g}, {row.regret_ci_high:.8g}].')
    lines.append('Coverage estimates assess this design and these prespecified thresholds; they do not establish exact finite-sample or population-covariate coverage.')
    (project/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    return payload


def render_target(project, summary=None):
    """Replay saved metrics, calibrated curves and repository actions only."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from . import contextual_polynomial
    project = Path(project)
    contract = read_json(project/'contract.json')
    expected = next(r for r in contract['contract']['sources'] if r['path'].endswith('/contextual_polynomial.py'))
    if file_record(contextual_polynomial.__file__)['sha256'] != expected['sha256']:
        raise ValueError('Restore the pinned query source before rendering.')
    p = contract['contract']['manifest']
    summary = pd.read_csv(project/'summary.csv') if summary is None else summary
    out = project/'figures'
    out.mkdir(exist_ok=True)
    plots = []
    with plt.rc_context({'figure.titlesize': 16, 'axes.titlesize': 14, 'axes.labelsize': 12,
        'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10}):
        for metric, ylabel, filename in [
                ('transferred_global', 'Simultaneous coverage', 'simultaneous_coverage_vs_kappa.pdf'),
                ('regret', 'Mean true regret', 'true_regret_vs_kappa.pdf')]:
            fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True, constrained_layout=True)
            for ax, noise in zip(axes, p['noise_settings']):
                group = summary[summary.noise == noise]
                wls = group[group.method != 'ols'].sort_values('kappa')
                ols = group[group.method == 'ols'].iloc[0]
                suffix = 'estimate' if metric == 'transferred_global' else 'mean'
                values = wls[f'{metric}_{suffix}'].to_numpy(float)
                baseline = float(ols[f'{metric}_{suffix}'])
                ax.axhspan(ols[f'{metric}_ci_low'], ols[f'{metric}_ci_high'], color=OLS_COLOR, alpha=.12)
                if np.isfinite(baseline):
                    ax.axhline(baseline, color=OLS_COLOR, linestyle='--', label='OLS')
                else:
                    ax.axhspan(ols[f'{metric}_full_lower'], ols[f'{metric}_full_upper'],
                               color=OLS_COLOR, alpha=.3, label='OLS unresolved')
                ax.errorbar(wls.kappa, values, yerr=np.vstack((values-wls[f'{metric}_ci_low'],
                    wls[f'{metric}_ci_high']-values)), color=WLS_COLOR, marker='s', markersize=4, label='WLS')
                if metric == 'transferred_global':
                    for _, row in wls[wls.transferred_global_unresolved > 0].iterrows():
                        ax.plot([row.kappa, row.kappa], [row.transferred_global_full_lower,
                            row.transferred_global_full_upper], color=WLS_COLOR, linewidth=3, label='Unresolved range')
                    ax.axhline(.95, color=REFERENCE_COLOR, linestyle=':', label='Nominal 95%')
                    ax.set_ylim(0, 1.02)
                else:
                    ax.axhline(0, color=REFERENCE_COLOR, linestyle=':', label='Oracle')
                ax.set(xlabel=r'Leverage threshold $\kappa$', ylabel=ylabel, title=NOISE_TITLES[noise], xticks=p['kappas'])
            axes[0].legend()
            if metric == 'regret':
                fig.suptitle('Nominal regret = 0.05')
            fig.savefig(out/filename, format='pdf')
            plt.close(fig)
            plots.append(file_record(out/filename))

        with np.load(project/'inputs.npz', allow_pickle=False) as saved:
            state = dict(saved)
        with np.load(project/'geometry.npz', allow_pickle=False) as saved:
            reference = dict(saved)
        with np.load(project/'repetitions/rep-000.npz', allow_pickle=False) as saved:
            rep = dict(saved)
        grid = np.linspace(-.5, .6, 451)
        truth = -grid**2-6.25*grid**4
        predictor = -(grid-.2)**2-6.25*(grid-.2)**4+.05
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, constrained_layout=True)
        coordinates, actions = [], []
        for j, (ax, index) in enumerate(zip(axes, state['example_indices'])):
            ax.plot(grid, truth, color='black', label='Truth')
            ax.plot(grid, predictor, color=REFERENCE_COLOR, linestyle='--', label='Fixed predictor')
            logged = state['actions'][index]-state['x'][index, 0]
            ax.axvline(logged, color=REFERENCE_COLOR, linestyle=':', label='Logged action')
            for label, color, title in [('ols', OLS_COLOR, 'OLS'), ('wls-1.5', WLS_COLOR, 'WLS')]:
                key = f'high_leverage_variance_{label}'
                fitted = rep[f'{key}_example_fitted'][j:j+1]
                squared = rep[f'{key}_example_squared'][j:j+1]
                _, _, lower, upper = evaluate_fibers(fitted, squared, grid[:, None])
                lower, upper = predictor-lower[:, 0], predictor+upper[:, 0]
                ax.fill_between(grid, lower, upper, color=color, alpha=.15)
                ax.plot(grid, lower, color=color, label=f'{title} lower envelope')
                action = float(rep[f'{key}_example_r'][j])
                prediction = -(action-.2)**2-6.25*(action-.2)**4+.05
                adjusted = prediction-evaluate_fibers(fitted, squared, np.array([action]))[2][0]
                ax.scatter([action], [adjusted], color=color, marker='o', s=30, zorder=5, label=f'{title} maximizer')
                actions.append({'example': j, 'calibration_row': int(index), 'method': label,
                    'centered_action': action, 'lower_value': adjusted, 'global_gap': rep[f'{key}_example_gap'][j]})
                coordinates.extend({'example': j, 'calibration_row': int(index), 'method': label,
                    'centered_action': a, 'truth': f, 'predictor': fh, 'lower': l, 'upper': u}
                    for a, f, fh, l, u in zip(grid, truth, predictor, lower, upper))
            # Both reward functions depend only on r: replay the saved repository
            # reference actions in these identical centered scalar objectives.
            oracle, nominal = reference['oracle_r'][0], reference['nominal_r'][0]
            ax.scatter([oracle], [-oracle**2-6.25*oracle**4], color='black', marker='*', s=55, label='Oracle', zorder=6)
            ax.scatter([nominal], [-(nominal-.2)**2-6.25*(nominal-.2)**4+.05], color=REFERENCE_COLOR,
                       marker='D', s=30, label='Nominal', zorder=6)
            ax.set(xlabel=r'Centered action $a-x_1$', ylabel='Mean reward',
                   title=('Median leverage' if j == 0 else '99th-percentile leverage'))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=3)
        path = out/'representative_bands.pdf'
        fig.savefig(path, format='pdf')
        plt.close(fig)
        plots.append(file_record(path))
    pd.DataFrame(coordinates).to_csv(project/'representative_band_coordinates.csv', index=False)
    pd.DataFrame(actions).to_csv(project/'representative_saved_actions.csv', index=False)
    summary.to_csv(project/'main_panel_data.csv', index=False)
    write_json_atomic(project/'figure_provenance.json', {'figures': plots,
        'source': file_record(__file__), 'contract': file_record(project/'contract.json'),
        'style': 'Compact Generali style, OLS C0 blue, WLS #86002d, gray references; vector PDFs only.',
        'examples': 'Repetition 0, high variance at high leverage, kappa=1.5; calibration covariates are illustrative, outside the coverage target.'})


__all__ = ['collect_target', 'render_target', 'coverage_summary']
