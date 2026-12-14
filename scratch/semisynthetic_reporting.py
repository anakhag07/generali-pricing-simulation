"""Three explicitly labeled semisynthetic figures and their source coordinates."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.provenance import file_record, write_json_atomic
from optimization import Optimization, FirstOrderGradient
from scratch.semisynthetic_core import BandObjective, dual_bound
from scratch.semisynthetic_target_supremum import data, checked, read

# Preserve the approved synthetic/Generali comparison colors and compact layout.
OLS_COLOR, WLS_COLOR, REFERENCE_COLOR = 'C0', '#86002d', '#737373'
TITLES = {'homoskedastic': 'Homoskedastic',
          'random_high_variance': 'High variance\nat random rows',
          'high_leverage_variance': 'High variance\nat high leverage'}


def example_solve(objective, settings):
    """Repository solve of an explicitly illustrative, single-customer box problem."""
    fun = objective.functions
    assert fun.n == 1
    objective.acceptance_floor = 0.  # No portfolio constraint applies to this illustration.
    q0 = fun.acceptance(np.full(1, settings['start_price']))
    optimizer = Optimization(objective, np.zeros((1, 1)), FirstOrderGradient(),
        algorithm='trust-constr', t_steps=settings['max_steps'], n_grad_samples=1, sigma=.005,
        grad_norm_tol=settings['gtol'], initial_constr_penalty=1.,
        parameter_bounds=(fun.acceptance(np.full(1, .2)), fun.acceptance(np.full(1, -.1))),
        objective_hess=objective.hess, acceptance_hess=objective.acceptance_hess,
        sparse_constraint_jacobian=True)
    original = optimizer._minimize_fn
    def configured(*args, **kwargs):
        for key in ['xtol', 'barrier_tol', 'initial_barrier_parameter', 'initial_barrier_tolerance']:
            kwargs['options'][key] = settings[key]
        # These one-dimensional illustrations have a different objective scale
        # from the 20,000-variable mean. Keep their bound-active barrier error small.
        kwargs['options']['initial_barrier_parameter'] = 1e-9
        kwargs['options']['initial_barrier_tolerance'] = 1e-9
        return original(*args, **kwargs)
    optimizer._minimize_fn = configured
    _, trace = optimizer.solve(q0)
    eligible = [i for i, q in enumerate(trace.theta_values)
                if np.all((fun.actions(q) >= -.1-1e-12)&(fun.actions(q) <= .2+1e-12))]
    step = min(eligible, key=lambda i: trace.objective_values[i])
    action = float(fun.actions(np.asarray(trace.theta_values[step]))[0])
    value = float(objective.components(np.array([action]))['objective'][0])
    # eta=0 bounds the box-only objective; this never selects an action from a grid.
    certificate = dual_bound(objective, 0.)
    assert certificate['upper_bound'] >= value-1e-7
    return dict(action=action, value=value, gap_upper=max(0., certificate['upper_bound']-value),
                selected_step=int(step), iterations=len(trace.steps)-1,
                termination=trace.optimizer_message, certificate=certificate,
                initial_barrier_parameter=1e-9, initial_barrier_tolerance=1e-9,
                domain='Single calibration customer, price box only; not a portfolio allocation')


def render(config, output, destination, summary, references, completed, *, preview=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output, destination = Path(output), Path(destination)
    out = destination/'figures'
    out.mkdir(parents=True, exist_ok=True)
    label = 'Semisynthetic experiment'
    if preview:
        label += ' · Pilot preview (1/200)'
    elif completed != config['repetitions']:
        label += f' · Partial ({completed}/200)'
    nominal_regret = max(0., references['truth']['selected_true_profit']-
                         references['nominal']['selected_true_profit'])
    plots = []
    with plt.rc_context({'figure.titlesize': 16, 'axes.titlesize': 14, 'axes.labelsize': 12,
                         'xtick.labelsize': 10, 'ytick.labelsize': 10, 'legend.fontsize': 10}):
        for metric, ylabel, filename in [
                ('coverage', 'Simultaneous coverage', 'semisynthetic_simultaneous_coverage_vs_kappa.pdf'),
                ('regret', 'True regret (€/customer)', 'semisynthetic_true_regret_vs_kappa.pdf')]:
            fig, axes = plt.subplots(1, 3, figsize=(10, 4.6 if metric == 'regret' else 3.8),
                                     sharey=True, constrained_layout=True)
            for ax, noise in zip(axes, config['noise_settings']):
                group = summary[summary.noise == noise]
                if group.empty:
                    ax.set(xlabel=r'Leverage threshold $\kappa$', ylabel=ylabel, title=TITLES[noise])
                    continue
                ols = group[group.method == 'ols'].iloc[0]
                wls = group[group.method != 'ols'].sort_values('kappa')
                field = 'estimate' if metric == 'coverage' else 'mean'
                values = wls[f'{metric}_{field}'].to_numpy(float)
                baseline = float(ols[f'{metric}_{field}'])
                ax.axhspan(float(ols[f'{metric}_ci_low']), float(ols[f'{metric}_ci_high']),
                           color=OLS_COLOR, alpha=.12)
                if np.isfinite(baseline):
                    ax.axhline(baseline, color=OLS_COLOR, linestyle='--', label='OLS')
                else:
                    ax.axhspan(ols.coverage_full_lower, ols.coverage_full_upper,
                               color=OLS_COLOR, alpha=.3, label='OLS unresolved')
                ax.errorbar(wls.kappa, values, yerr=np.vstack([
                    np.maximum(0., values-wls[f'{metric}_ci_low'].to_numpy(float)),
                    np.maximum(0., wls[f'{metric}_ci_high'].to_numpy(float)-values)]),
                    marker='s', markersize=4, color=WLS_COLOR, label='WLS')
                if metric == 'coverage':
                    for _, row in wls[wls.coverage_unresolved > 0].iterrows():
                        ax.plot([row.kappa, row.kappa], [row.coverage_full_lower, row.coverage_full_upper],
                                color=WLS_COLOR, linewidth=3, label='Unresolved range')
                    ax.axhline(.95, color=REFERENCE_COLOR, linestyle=':', label='Nominal 95%')
                    ax.set_ylim(0, 1.02)
                else:
                    ax.axhline(0., color=REFERENCE_COLOR, linestyle=':', label='Oracle')
                    # Avoid shared-axis scientific-offset title displacement in
                    # the installed Matplotlib version; retain automatic layout.
                    ax.ticklabel_format(axis='y', style='plain', useOffset=False)
                ax.set(xlabel=r'Leverage threshold $\kappa$', ylabel=ylabel, title=TITLES[noise],
                       xticks=config['kappas'])
            axes[0].legend()
            fig.suptitle(label if metric == 'coverage' else
                         label+f'\nNominal regret = {nominal_regret:.4f} €/customer')
            fig.savefig(out/filename, format='pdf')
            plt.close(fig)
            plots.append(file_record(out/filename))

        # Same prespecified illustrative rows as the plan: median and 99th percentile
        # of logged full-design calibration leverage, with source-row tie breaking.
        _, _, cal, _, calfun = data(config)
        with np.load(output/'prepared.npz', allow_pickle=False) as z:
            leverage, source_rows = z['leverage'], z['calibration_rows']
        order = np.lexsort((source_rows, leverage))
        indices = [int(order[int(np.floor(q*(len(order)-1)))]) for q in [.5, .99]]
        bands = {}
        for method in ['ols', 'wls-kappa-1.5']:
            folder = output/'repetitions/000000'/f'high_leverage_variance__{method}'
            with np.load(checked(read(folder/'calibration.json')['band']), allow_pickle=False) as z:
                bands[method] = dict(z)
        grid = np.linspace(-.1, .2, 451)
        coordinates, saved_actions = [], []
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.0), constrained_layout=True)
        fig.suptitle(label+'\nIllustrative calibration customers; solutions use the price box only')
        for j, (ax, index) in enumerate(zip(axes, indices)):
            fun = calfun.subset(np.array([index]))
            repeated = np.zeros(len(grid), dtype=int)
            values = fun.evaluate(grid, repeated)
            ax.plot(grid, values['truth'], color='black', label='Truth')
            ax.plot(grid, values['nominal'], color=REFERENCE_COLOR, linestyle='--', label='Fixed predictor')
            logged = float(cal.U.iloc[index])
            if -.1 <= logged <= .2:
                ax.axvline(logged, color=REFERENCE_COLOR, linestyle=':', label='Logged action')
            for kind, marker, color, title in [('truth', '*', 'black', 'Truth box solution'),
                                              ('nominal', 'D', REFERENCE_COLOR, 'Nominal box solution')]:
                solution = example_solve(BandObjective(fun, kind), config['optimizer'])
                ax.scatter([solution['action']], [solution['value']], color=color, marker=marker,
                           s=40, zorder=6, label=title)
                saved_actions.append(dict(example=j, calibration_source_row=int(source_rows[index]),
                                          method=kind, **solution))
            for method, color, title in [('ols', OLS_COLOR, 'OLS'), ('wls-kappa-1.5', WLS_COLOR, 'WLS')]:
                band = bands[method]
                obj = BandObjective(fun, 'lower', band['beta'], band['triangular'], band['critical'])
                parts = obj.components(grid, repeated)
                ax.fill_between(grid, parts['objective'], parts['upper'], color=color, alpha=.15)
                ax.plot(grid, parts['objective'], color=color, label=f'{title} lower envelope')
                solution = example_solve(obj, config['optimizer'])
                ax.scatter([solution['action']], [solution['value']], color=color, marker='o',
                           s=30, zorder=5, label=f'{title} box solution')
                saved_actions.append(dict(example=j, calibration_source_row=int(source_rows[index]),
                                          method=method, **solution))
                coordinates.extend(dict(example=j, calibration_source_row=int(source_rows[index]),
                    method=method, price_change=float(a), truth=float(f), nominal=float(nom),
                    lower=float(lo), upper=float(hi)) for a,f,nom,lo,hi in zip(
                        grid, parts['truth'], parts['nominal'], parts['objective'], parts['upper']))
            ax.set(xlabel=r'Price change $a$', ylabel='Expected profit (€)',
                   title='Median leverage' if j == 0 else '99th-percentile leverage')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=3)
        path = out/'semisynthetic_representative_bands.pdf'
        fig.savefig(path, format='pdf')
        plt.close(fig)
        plots.append(file_record(path))
    pd.DataFrame(coordinates).to_csv(destination/'representative_band_coordinates.csv', index=False)
    write_json_atomic(destination/'representative_box_solutions.json', dict(
        domain='Illustrative calibration covariates outside the coverage target; box-only solutions',
        optimality_note='Saved repository solutions, with individual gap bounds recorded below. '
                        'A plotted marker does not assert the portfolio 1e-6 gap target.',
        indices=indices, solutions=saved_actions, source=file_record(__file__)))
    write_json_atomic(destination/'figure_provenance.json', dict(experiment='Semisynthetic experiment',
        figures=plots, source=file_record(__file__), contract=file_record(output/'contract.json'),
        uncertainty='Wilson coverage intervals; Student-t Monte Carlo intervals over repetition means. '
                    'A one-repetition preview has no estimated Monte Carlo interval. '
                    'Oracle numerical uncertainty is separately bounded in summary.csv.',
        examples='Repetition 0; high variance at high leverage; WLS kappa=1.5; '
                 'median/99th-percentile calibration leverage with source-row ties.',
        style='Existing compact synthetic/Generali style and colors; vector PDFs only.'))
