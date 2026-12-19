"""Violins of the error on S(r) at the best fit of each model (eta = -0.44).

The models are
    sigma          quenched frequencies only
    bond_redraw    quenched frequencies + bond strengths re-drawn at every time step
    bond_quenched  quenched frequencies + quenched bond strengths
    freq_noise     quenched frequencies + spatio-temporal frequency noise
at the parameters given by --fits (found with scripts/fit_stage2_components.py and
scripts/fit_stage2_more_samples.py). Because each best fit was picked as the lowest
of many noisy scores, its score in the scan is biased low; here each model gets
--n (100) fresh realisations (quenched_draws(seed0=1), noise seed 100, used
nowhere in the scans), and the violin is the bootstrap distribution, over those
realisations, of the error of their mean S(r).

A second figure (Figures/fit_best_structure_<tag>) shows S(r) of the same realisations
against the data, and a third (Figures/fit_best_profiles_<tag>) the phase profiles of the
data next to --show (10) of the phase profiles of each model.

The profiles are kept in Sims/fit_best_violins_<tag>.npz and reused.

Run (from any folder):
      python scripts/fit_best_violins.py --fits sigma:0.11:0,bond_redraw:0.11:2,bond_quenched:0.11:0.7,freq_noise:0.11:0.525
             [--eta -0.44] [--g 1.3] [--T 5e3] [--n 100]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


T = float(arg('--T', 5e3))
n_real = int(arg('--n', 100))
grad = float(arg('--g', 1.3))
eta = float(arg('--eta', -0.44))
n_show = int(arg('--show', 10))
fits = [(m, round(float(s), 4), round(float(e), 4)) for m, s, e in
        (f.split(':') for f in arg('--fits', 'sigma:0.11:0,bond_redraw:0.11:1,bond_quenched:0.11:0.7,'
                                             'freq_noise:0.11:0.525').split(','))]
# fit_disorder_models reads its own options from argv: hide ours while it is imported, then put
# them back, because the worker processes read this script's options from argv again
argv, sys.argv = sys.argv, sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402
sys.argv = argv

labels = {'sigma': 'quenched $\\omega$\nonly',
          'bond_redraw': 'quenched $\\omega$ +\nre-drawn bonds',
          'bond_quenched': 'quenched $\\omega$ +\nquenched bonds',
          'freq_noise': 'quenched $\\omega$ +\nspatio-temporal\n$\\omega$ noise'}
extra_label = {'bond_redraw': r'$\sigma_\epsilon$', 'bond_quenched': r'$\sigma_\epsilon$', 'freq_noise': r'$\sigma_d$'}
tag = f'g={grad:g}_eta={eta:g}_T={int(T)}_n={n_real}'
sim_file = f'Sims/fit_best_violins_{tag}.npz'


def run(job):
    name, sg, ex = job
    return fdm.simulate(name, sg, ex, n=n_real, T=T, snapshots=(), seed=100,
                        z=fdm.quenched_draws(n_real, seed0=1), eta=eta, grad=grad)[-1].astype(np.float32)


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    done = {}
    if os.path.exists(sim_file):
        f = np.load(sim_file)
        done = {(str(m), round(float(s), 4), round(float(e), 4)): p
                for m, s, e, p in zip(f['names'], f['sigmas'], f['extras'], f['profiles'])}
    todo = [j for j in fits if j not in done]
    print(f'{len(fits)} best fits, {len(todo)} to simulate ({n_real} fresh realisations each)', flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            for j, p in zip(todo, pool.map(run, todo)):
                done[j] = p
        keys = list(done)
        np.savez_compressed(sim_file, profiles=np.array([done[k] for k in keys]), names=[k[0] for k in keys],
                            sigmas=[k[1] for k in keys], extras=[k[2] for k in keys])

    rng = np.random.default_rng(1)
    boots, errs = [], []
    print(f'\ng = {grad:g}, eta = {eta:g}, T = {T:g}: error on S(r) of {n_real} fresh realisations')
    print(f'{"model":>14s} {"sigma":>6s} {"extra":>6s} {"error":>8s}   bootstrap median (16-84%)')
    for j in fits:
        with np.errstate(all='ignore'):
            S = fdm.structure(done[j].astype(float))
            idx = rng.integers(0, len(S), (4000, len(S)))
            boots.append(np.array([fdm.structure_error(S[i].mean(0), data_S, data_err) for i in idx]))
            errs.append(float(fdm.structure_error(S.mean(0), data_S, data_err)))
        print(f'{j[0]:>14s} {j[1]:6g} {j[2]:6g} {errs[-1]:8.1f}   {np.median(boots[-1]):7.1f} '
              f'({np.percentile(boots[-1], 16):.1f} - {np.percentile(boots[-1], 84):.1f})')

    # how the nearest-neighbour phase differences are distributed: the share of S(1) carried by the
    # largest 2% of the steps, and their kurtosis (3 for a normal distribution)
    def steps(profiles):
        d = np.concatenate([np.diff(np.asarray(p, dtype=float)) for p in profiles])
        a = np.sort(d ** 2)[::-1]
        return a[:max(int(round(0.02 * len(a))), 1)].sum() / a.sum(), np.mean(d ** 4) / np.mean(d ** 2) ** 2

    print('\nnearest-neighbour phase differences: share of S(1) in the largest 2% of steps, kurtosis')
    segments = fdm.segment_phases()
    boot_share = [steps([segments[i] for i in rng.integers(0, len(segments), len(segments))])[0] for _ in range(1000)]
    print(f'{"data":>14s} {steps(segments)[0]:6.3f} (bootstrap over tubules, 16-84%: {np.percentile(boot_share, 16):.3f} - '
          f'{np.percentile(boot_share, 84):.3f}) {steps(segments)[1]:6.2f}')
    for j in fits:
        print(f'{j[0]:>14s} {steps(done[j])[0]:6.3f} {steps(done[j])[1]:6.2f}')

    plt.rc('font', size=13, family='serif')
    plt.rc('mathtext', fontset='cm')
    colors = {'sigma': '#7f7f7f', 'bond_redraw': '#e08a2c', 'bond_quenched': '#3a9a4b', 'freq_noise': '#2f6fb7'}
    names = {'sigma': 'quenched\nfrequencies only', 'bond_redraw': '+ re-drawn\nbonds',
             'bond_quenched': '+ quenched\nbonds', 'freq_noise': '+ frequency\nnoise'}
    # the errors of the models differ by more than an order of magnitude: the axis is broken at the
    # largest gap between them, with a linear scale on either side, so that every violin keeps its shape
    order = np.argsort(errs)
    ratios = [errs[order[k + 1]] / errs[order[k]] for k in range(len(errs) - 1)]
    k = int(np.argmax(ratios)) if ratios and max(ratios) > 3 else None
    groups = [list(range(len(fits)))] if k is None else [[i for i in order[k + 1:]], [i for i in order[:k + 1]]]
    fig, axes = plt.subplots(len(groups), 1, sharex=True, figsize=(1.45 * len(fits) + 1.3, 4.7),
                             gridspec_kw=dict(height_ratios=[1, 1.9][:len(groups)] if len(groups) > 1 else [1],
                                              hspace=0.08, left=0.17, right=0.98, top=0.97, bottom=0.29))
    axes = np.atleast_1d(axes)
    for ax, group in zip(axes, groups):
        lo = min(np.percentile(boots[i], 0.5) for i in group)
        hi = max(np.percentile(boots[i], 99.5) for i in group)
        pad = 0.22 * (hi - lo)
        ax.set_ylim(max(lo - pad, 0) if ax is not axes[-1] else 0, hi + 1.6 * pad)
        for i in group:
            c = colors[fits[i][0]]
            b = boots[i][(boots[i] >= np.percentile(boots[i], 0.5)) & (boots[i] <= np.percentile(boots[i], 99.5))]
            body = ax.violinplot([b], positions=[i], widths=0.62, showextrema=False)['bodies'][0]
            body.set(facecolor=c, edgecolor=c, alpha=0.35, linewidth=1)
            ax.plot([i, i], np.percentile(boots[i], [16, 84]), color=c, lw=3.2, solid_capstyle='round', zorder=3)
            ax.plot(i, errs[i], 'o', ms=6.5, mfc='white', mec=c, mew=1.8, zorder=4)
            ax.annotate(f'{errs[i]:.0f}', (i, b.max()), xytext=(0, 5), textcoords='offset points',
                        ha='center', va='bottom', fontsize=12)
        ax.grid(axis='y', color='0.9', lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(axis='y', labelsize=11)
    if len(axes) > 1:                                # the break
        axes[0].spines['bottom'].set_visible(False)
        axes[0].tick_params(axis='x', length=0)
        mark = dict(marker=[(-1, -0.6), (1, 0.6)], markersize=8, linestyle='none', color='k', mec='k', mew=1, clip_on=False)
        axes[0].plot([0], [0], transform=axes[0].transAxes, **mark)
        axes[1].plot([0], [1], transform=axes[1].transAxes, **mark)
    axes[-1].set_xticks(range(len(fits)), [names[j[0]] for j in fits], fontsize=11.5)
    for i, j in enumerate(fits):                     # the parameter values, under the names
        axes[-1].annotate(rf'$\sigma = {j[1]:g}$' + (f'\n{extra_label[j[0]]}$\\, = {j[2]:g}$' if j[0] in extra_label else ''),
                          (i, 0), xycoords=('data', 'axes fraction'), xytext=(0, -44), textcoords='offset points',
                          ha='center', va='top', fontsize=10.5, color='0.35', linespacing=1.3)
    axes[-1].set_xlim(-0.55, len(fits) - 0.45)
    fig.supylabel(r'deviation of $S(r)$ from data', fontsize=13, x=0.015)
    fig_file = f'Figures/fit_best_violins_{tag}'
    fig.savefig(fig_file + '.png', dpi=200)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.png')

    # S(r) of each best fit against the data
    dx = 0.66
    r = fdm.r_values * dx
    styles = {'sigma': '-', 'bond_redraw': '--', 'bond_quenched': '-', 'freq_noise': '-'}
    fig, ax = plt.subplots(figsize=(5.6, 4.7), gridspec_kw=dict(left=0.17, right=0.97, top=0.97, bottom=0.15))
    ax.fill_between(r, data_S * np.exp(-2 * data_err), data_S * np.exp(2 * data_err), color='0.8', label=r'data $\pm 2$ s.e.')
    ax.plot(r, data_S, color='k', lw=2, label='data')
    for j in fits:
        with np.errstate(all='ignore'):
            S = fdm.structure(done[j].astype(float)).mean(0)
        ax.plot(r, S, color=colors[j[0]], ls=styles[j[0]], lw=1.8, label=names[j[0]].replace('\n', ' '))
    ax.set(xscale='log', yscale='log', xlabel=r'$r$ / mm', ylabel=r'$S(r)$')
    ax.legend(fontsize=10, frameon=False, loc='lower right', handlelength=1.5, labelspacing=0.35)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=11)
    fig_file = f'Figures/fit_best_structure_{tag}'
    fig.savefig(fig_file + '.png', dpi=200)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.png')

    # example profiles: the data in the first column, the models in a grid next to it
    short = {'sigma': 'quenched frequencies only', 'bond_redraw': '+ re-drawn bonds',
             'bond_quenched': '+ quenched bonds', 'freq_noise': '+ frequency noise'}
    n_rows = 2
    n_cols = (len(fits) + 1) // 2
    fig = plt.figure(figsize=(3.9 * (n_cols + 1) + 0.5, 3.5 * n_rows + 0.6))
    gs = fig.add_gridspec(n_rows, n_cols + 1, left=0.07, right=0.985, top=0.9, bottom=0.1, hspace=0.42, wspace=0.12,
                          width_ratios=[1.12] + [1] * n_cols)
    grid = [fig.add_subplot(gs[k // n_cols, 1 + k % n_cols]) for k in range(len(fits))]
    top, bottom = gs[0, 0].get_position(fig), gs[n_rows - 1, 0].get_position(fig)   # the data panel: as large as
    width = grid[0].get_position().width                                           # the others, half-way up
    ax_data = fig.add_axes([top.x0, (top.y1 + bottom.y0 - top.height) / 2, width, top.height])
    for th in fdm.segment_phases():
        ax_data.plot(np.arange(len(th)) * dx, th - th[0], color='k', lw=0.9, alpha=0.75)
    ax_data.set_title('data (9 tubules)', fontsize=13)
    for ax, j in zip(grid, fits):
        for th in done[j][:n_show].astype(float):
            ax.plot(np.arange(len(th)) * dx, th - th[0], color=colors[j[0]], lw=0.9, alpha=0.8)
        ax.set_title(short[j[0]] + '\n' + rf'$\sigma = {j[1]:g}$'
                     + (f', {extra_label[j[0]]}$\\, = {j[2]:g}$' if j[0] in extra_label else ''), fontsize=13)
    panels = [ax_data] + grid
    lim = max(abs(v) for ax in panels for v in ax.get_ylim())
    for k, ax in enumerate(panels):
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set(ylim=(-lim, lim), xlim=(0, 190))
        ax.tick_params(labelsize=11)
        if k == 0 or k > len(fits) - n_cols:
            ax.set_xlabel(r'$x$ / mm')
        else:
            ax.tick_params(labelbottom=False)
        if k == 0:
            ax.set_ylabel(r'$\theta - \theta(0)$')
        elif (k - 1) % n_cols:
            ax.tick_params(labelleft=False)
    fig_file = f'Figures/fit_best_profiles_{tag}'
    fig.savefig(fig_file + '.png', dpi=200)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.png')
