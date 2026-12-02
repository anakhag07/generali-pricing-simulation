"""Saved-array reports for the first contextual synthetic weighting sweep."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

from experiments.provenance import file_record, read_json, write_json_atomic
from .core import wilson_interval
from .contextual_polynomial import synthetic_parameters, evaluate_fibers


def _interval(values):
    values = np.asarray(values, float)
    if not np.isfinite(values).all():
        return np.nan, np.nan, np.nan
    mean = float(values.mean())
    error = float(t.ppf(.975, len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.
    return mean, mean-error, mean+error


def _paired_interval(values, binary):
    values = np.asarray(values, float)
    if not binary or not np.isfinite(values).all():
        return _interval(values)
    plus = wilson_interval(int(np.sum(values == 1)), len(values), confidence=.975)
    minus = wilson_interval(int(np.sum(values == -1)), len(values), confidence=.975)
    return float(values.mean()), plus[0]-minus[1], plus[1]-minus[0]


def _json_finite(value):
    if isinstance(value, dict):
        return {k: _json_finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_finite(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def collect_contextual(project):
    """Aggregate complete paired repetitions and render vector PDFs without refitting."""
    project = Path(project)
    contract = read_json(project/'contract.json')
    p = contract['contract']['manifest']
    records, rows = [], []
    for i in range(p['repetitions']):
        path = project/'repetitions'/f'rep-{i:03d}.json'
        record = read_json(path)
        if record['contract_sha256'] != contract['sha256'] or record['arrays'] != file_record(record['arrays']['path']):
            raise ValueError('Corrupt or incompatible repetition.')
        rows.extend(record['rows'])
        records.append(file_record(path))
    data = pd.DataFrame(rows)
    data.to_csv(project/'per_repetition_metrics.csv', index=False)
    metrics = ['regret', 'width_at_truth', 'mean_support_width', 'residual_rmse',
               'oracle_representation_rmse', 'residual_estimation_rmse', 'critical', 'mean_gap_upper', 'max_gap_upper',
               'optimism', 'mean_regret_bound', 'solver_success_fraction']
    events = ['residual_global', 'transferred_global', 'residual_support', 'transferred_support']
    summary, comparisons = [], []
    for (noise, method), group in data.groupby(['noise', 'method'], sort=False):
        row = {'noise': noise, 'method': method, 'kappa': None if method == 'ols' else float(method[4:]),
               'repetitions': len(group)}
        for metric in metrics:
            for name, value in zip(('mean', 'ci_low', 'ci_high'), _interval(group[metric])):
                row[f'{metric}_{name}'] = value
        for event in events:
            valid = group[event] >= 0
            count, denominator = int(group.loc[valid, event].sum()), int(valid.sum())
            low, high = wilson_interval(count, denominator) if denominator else (np.nan, np.nan)
            row.update({event: count/denominator if denominator else None,
                        f'{event}_ci_low': low, f'{event}_ci_high': high,
                        f'{event}_available': denominator, f'{event}_unavailable': len(group)-denominator,
                        f'{event}_full_lower': count/len(group),
                        f'{event}_full_upper': (count+len(group)-denominator)/len(group)})
        row['unresolved_gaps'] = int(group.unresolved_gaps.sum())
        row['bound_verified_repetitions'] = int(group.bound_assumptions_verified.sum())
        row['bound_holds_repetitions'] = int(group.bound_empirically_holds.sum())
        summary.append(row)
        if method != 'ols':
            base = data[(data.noise == noise) & (data.method == 'ols')].set_index('repetition')
            comparison = {'contrast': 'WLS minus OLS', 'noise': noise, 'method': method}
            for metric in metrics+events:
                left, right = group.set_index('repetition')[metric], base[metric]
                if metric in events:
                    left, right = left.where(left >= 0), right.where(right >= 0)
                paired = left-right
                for name, value in zip(('mean', 'ci_low', 'ci_high'), _paired_interval(paired, metric in events)):
                    comparison[f'{metric}_{name}'] = value
            comparisons.append(comparison)
    for method in data.method.unique():
        hom = data[(data.noise == 'homoskedastic') & (data.method == method)].set_index('repetition')
        het = data[(data.noise == 'heteroskedastic') & (data.method == method)].set_index('repetition')
        row = {'contrast': 'heteroskedastic minus homoskedastic', 'noise': 'paired', 'method': method}
        for metric in metrics+events:
            left, right = het[metric], hom[metric]
            if metric in events:
                left, right = left.where(left >= 0), right.where(right >= 0)
            for name, value in zip(('mean', 'ci_low', 'ci_high'), _paired_interval(left-right, metric in events)):
                row[f'{metric}_{name}'] = value
        comparisons.append(row)
    aggregate = pd.DataFrame(summary)
    aggregate.to_csv(project/'summary.csv', index=False)
    pd.DataFrame(comparisons).to_csv(project/'paired_comparisons.csv', index=False)
    payload = {'config': p, 'rows': summary, 'repetition_records': records,
               'nominal_oracle': read_json(project/'reference.json'), 'design': read_json(project/'design.json'),
               'coverage_domain': f'All {p["evaluation_contexts"]} independent fixed evaluation contexts and all real actions.',
               'uncertainty': '95% Wilson coverage intervals; paired t intervals for continuous means; conservative Bonferroni-Wilson discordance intervals for paired coverage differences. Conditional on fixed design.',
               'numerics': 'Continuous polynomial stationary/sign-cell/tail checks with rational fallback; floating coefficient roundoff is not enclosed.',
               'source_contract': file_record(project/'contract.json')}
    write_json_atomic(project/'summary.json', _json_finite(payload))
    render_contextual(project, aggregate)
    return payload


def render_contextual(project, summary=None):
    """Replay saved metrics and first-repetition curves into standard Matplotlib PDFs."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    project = Path(project)
    summary = pd.read_csv(project/'summary.csv') if summary is None else summary
    p = read_json(project/'resolved_config.json')
    out = project/'figures'
    out.mkdir(exist_ok=True)
    plots = []
    with plt.rc_context({'axes.titlesize': 14, 'axes.labelsize': 12, 'xtick.labelsize': 10,
                         'ytick.labelsize': 10, 'legend.fontsize': 10, 'figure.titlesize': 16}):
        for metric, label, name in [
            ('regret', 'Mean true regret', 'true_regret_vs_kappa.pdf'),
            ('width_at_truth', 'Mean full width at true optimum', 'width_at_true_optimum_vs_kappa.pdf')]:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True, constrained_layout=True)
            for ax, noise in zip(axes, p['noise_settings']):
                subset = summary[summary.noise == noise]
                wls = subset[subset.method != 'ols'].sort_values('kappa')
                ols = subset[subset.method == 'ols'].iloc[0]
                ax.axhline(ols[f'{metric}_mean'], color='C0', linestyle='--', label='OLS')
                ax.axhspan(ols[f'{metric}_ci_low'], ols[f'{metric}_ci_high'], color='C0', alpha=.12)
                ax.errorbar(wls.kappa, wls[f'{metric}_mean'],
                    yerr=np.vstack((wls[f'{metric}_mean']-wls[f'{metric}_ci_low'],
                                    wls[f'{metric}_ci_high']-wls[f'{metric}_mean'])), color='C1', marker='o', label='WLS')
                if metric == 'regret':
                    ax.axhline(read_json(project/'reference.json')['nominal']['mean_regret'], color='C2', linestyle=':', label='Nominal')
                    ax.axhline(0, color='C3', linestyle=':', label='Oracle')
                ax.set(xlabel=r'Leverage threshold $\kappa$', ylabel=label, title=noise.capitalize())
                ax.legend()
            fig.savefig(out/name, format='pdf')
            plt.close(fig)
            plots.append(file_record(out/name))

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True, constrained_layout=True)
        for ax, noise in zip(axes, p['noise_settings']):
            subset = summary[summary.noise == noise]
            wls = subset[subset.method != 'ols'].sort_values('kappa')
            ols = subset[subset.method == 'ols'].iloc[0]
            for event, style, label in [('residual_global', '-', 'Residual interval'), ('transferred_global', '--', 'Transferred band')]:
                ax.errorbar(wls.kappa, wls[event], yerr=np.vstack((wls[event]-wls[f'{event}_ci_low'],
                    wls[f'{event}_ci_high']-wls[event])), marker='o', linestyle=style, label=f'WLS: {label}')
                ax.axhline(ols[event], linestyle=':', label=f'OLS: {label}')
            ax.axhline(.95, color='0.5', linestyle='-.', label='Nominal 95%')
            ax.set(xlabel=r'Leverage threshold $\kappa$', ylabel='Simultaneous coverage probability',
                   title=noise.capitalize(), ylim=(0, 1.03))
            ax.legend(loc='lower left')
        name = 'continuous_simultaneous_coverage_vs_kappa.pdf'
        fig.savefig(out/name, format='pdf'); plt.close(fig); plots.append(file_record(out/name))

        design = read_json(project/'design.json')
        wls = [design[f'wls-{k:g}'] for k in p['kappas']]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
        for ax, metric, label in zip(axes, ['max_weighted_leverage', 'information_retention'],
                                   ['Maximum weighted leverage', r'Information retention $c_n$']):
            ax.plot(p['kappas'], [d[metric] for d in wls], marker='o', color='C1', label='WLS')
            ax.axhline(design['ols'][metric], color='C0', linestyle='--', label='OLS')
            ax.set(xlabel=r'Leverage threshold $\kappa$', ylabel=label)
            ax.legend()
        name = 'leverage_and_information_retention.pdf'
        fig.savefig(out/name, format='pdf'); plt.close(fig); plots.append(file_record(out/name))

        with np.load(project/'inputs.npz', allow_pickle=False) as saved:
            state = dict(saved)
        with np.load(project/'geometry.npz', allow_pickle=False) as saved:
            geometry = dict(saved)
        with np.load(project/'repetitions/rep-000.npz', allow_pickle=False) as saved:
            rep = dict(saved)
        fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        tail = state['tails'] != 0
        for mask, label in [(~tail, 'Central mixture'), (tail, 'Injected tails')]:
            ax.scatter(geometry['ols_leverage'][mask], state['sigma_heteroskedastic'][mask]**2,
                       s=18, alpha=.6, label=label)
        ax.set(xlabel='Full-design leverage', ylabel='Conditional noise variance')
        ax.legend()
        name = 'leverage_and_noise_variance.pdf'
        fig.savefig(out/name, format='pdf'); plt.close(fig); plots.append(file_record(out/name))

        _, b = synthetic_parameters(state['evaluation_x'])
        representatives = [int(np.argmin(abs(b-np.quantile(b, q)))) for q in (.1, .5, .9)]
        grid = np.linspace(-1, 1.25, 451)
        for noise in p['noise_settings']:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), sharex=True, sharey=True, constrained_layout=True)
            for ax, i in zip(axes, representatives):
                truth, nominal = -grid**2, -.8*grid**2+b[i]*grid
                ax.plot(grid, truth, color='C2', label='Truth')
                ax.plot(grid, nominal, color='C3', linestyle=':', label='Fixed black box')
                for label, color, title in [('ols', 'C0', 'OLS'), ('wls-1.5', 'C1', r'WLS ($\kappa=1.5$)')]:
                    if f'{noise}_{label}_fitted' not in rep:
                        continue
                    key = f'{noise}_{label}'
                    _, _, low, high = evaluate_fibers(rep[f'{key}_fitted'][i:i+1], rep[f'{key}_squared'][i:i+1], grid[:, None])
                    ax.fill_between(grid, nominal-low[:, 0], nominal+high[:, 0], alpha=.12, color=color)
                    ax.plot(grid, nominal-low[:, 0], color=color, label=title+' lower')
                    r = rep[f'{key}_r'][i]
                    val = -.8*r*r+b[i]*r-evaluate_fibers(rep[f'{key}_fitted'][i:i+1], rep[f'{key}_squared'][i:i+1], [r])[2][0]
                    ax.scatter([r], [val], color=color, zorder=5)
                ax.scatter([geometry['oracle_r'][i]], [-geometry['oracle_r'][i]**2], color='C2', zorder=5)
                rnom = geometry['nominal_r'][i]
                ax.scatter([rnom], [-.8*rnom*rnom+b[i]*rnom], color='C3', zorder=5)
                ax.axvspan(*state['support'], color='0.8', alpha=.15)
                ax.set(xlabel=r'Action offset $a-\mu(x)$', ylabel='Objective value', title=f'Context {i}; b={b[i]:.2f}')
                ax.legend(loc='lower left')
            name = f'representative_functions_and_actions_{noise}.pdf'
            fig.savefig(out/name, format='pdf'); plt.close(fig); plots.append(file_record(out/name))
    write_json_atomic(project/'report_provenance.json', {'figures': plots, 'source': file_record(__file__),
        'summary': file_record(project/'summary.csv'), 'representatives': representatives,
        'representative_rule': 'Nearest fixed b to its 10th/50th/90th percentiles; repetition 0.',
        'figure_scope': 'Weighting sweep only; support shading is descriptive, action domain is R.'})
