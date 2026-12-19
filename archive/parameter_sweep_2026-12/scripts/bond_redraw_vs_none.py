"""Bond strengths re-drawn at every time step against no variation in bond strength.

Reads the saved scans Sims/fit_stage2_g=..._eta=..._T=..._n=....npz of
scripts/fit_stage2_components.py and, for every eta that has 'bond_redraw'
points, plots the error on S(r) of each (sigma, sigma_eps) point against the error of
the model without bond variation ('sigma') at the same sigma, and their ratio. Nothing is
simulated. The table of errors is printed.

Run (from any folder):
      python scripts/bond_redraw_vs_none.py [--T 5e3] [--n 50] [--g 1.3] [--etas -1,-0.7,-0.44]
"""
import glob
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


T = float(arg('--T', 5e3))
n_real = int(arg('--n', 50))
grad = float(arg('--g', 1.3))
only_etas = arg('--etas', None)
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    errors = {}                        # eta -> {sigma_eps: {sigma: error}}, sigma_eps = 0 is the 'sigma' model
    for fn in glob.glob(f'Sims/fit_stage2_g={grad:g}_eta=*_T={int(T)}_n={n_real}.npz'):
        eta = float(re.search(r'eta=([-\d.]+)_T', fn).group(1))
        if only_etas is not None and eta not in [float(e) for e in only_etas.split(',')]:
            continue
        f = np.load(fn)
        if 'bond_redraw' not in f['names']:
            continue
        errors[eta] = {}
        for m, sg, ex, p in zip(f['names'], f['sigmas'], f['extras'], f['profiles']):
            if m in ('sigma', 'bond_redraw'):
                with np.errstate(all='ignore'):
                    e = float(fdm.structure_error(fdm.structure(p[-1].astype(float)).mean(0), data_S, data_err))
                errors[eta].setdefault(float(ex), {})[float(sg)] = e

    etas = sorted(errors)
    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    all_eps = sorted({ex for eta in etas for ex in errors[eta] if ex > 0})
    colours = dict(zip(all_eps, plt.get_cmap('Blues')(np.linspace(0.4, 1, len(all_eps)))))
    markers = dict(zip(etas, ['o', 's', '^', 'D', 'v', 'P', 'X']))
    ratios = {ex: [] for ex in all_eps}
    for eta in etas:
        none = errors[eta][0.0]
        cols = sorted(errors[eta])
        redrawn = sorted({sg for ex in cols if ex > 0 for sg in errors[eta][ex]})
        print(f'\neta = {eta:g}: error on S(r); rows sigma, columns sigma_eps')
        print('   sigma ' + ''.join(f'{ex:>9g}' for ex in cols))
        for sg in redrawn:
            print(f'  {sg:6g} ' + ''.join(f'{errors[eta][ex][sg]:9.1f}' if sg in errors[eta][ex] else f'{"-":>9s}'
                                         for ex in cols))
        for ex in all_eps:
            pts = [(none[sg], e) for sg, e in errors[eta].get(ex, {}).items() if sg in none]
            if pts:
                a, b = np.array(pts).T
                ax.scatter(a, b, color=colours[ex], marker=markers[eta], s=42, edgecolor='white', lw=0.6, zorder=3)
                ax2.scatter(np.full(len(a), ex) + 0.04 * (etas.index(eta) - (len(etas) - 1) / 2), b / a,
                            color=colours[ex], marker=markers[eta], s=42, edgecolor='white', lw=0.6, zorder=3)
                ratios[ex] += list(b / a)
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, color='0.5', lw=1, zorder=1)
    ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim, aspect='equal',
           xlabel=r'error on $S(r)$, no variation in bond strength',
           ylabel=r'error on $S(r)$, bonds re-drawn every time step')
    ax2.axhline(1, color='0.5', lw=1, zorder=1)
    ax2.set(xlabel=r'$\sigma_\epsilon$', ylabel='ratio of the two errors', xticks=all_eps, ylim=(0.7, 1.3))
    for eta in etas:
        ax2.scatter([], [], color='0.4', marker=markers[eta], s=42, label=rf'$\eta$ = {eta:g}')
    ax2.legend(frameon=False, fontsize=10, ncol=2, loc='lower left')
    for ex in all_eps:
        r = np.array(ratios[ex])
        print(f'sigma_eps = {ex:g}: ratio re-drawn / none over {len(r)} points: median {np.median(r):.3f}, '
              f'range {r.min():.3f} to {r.max():.3f}')
    fig_file = f'Figures/bond_redraw_vs_none_g={grad:g}_T={int(T)}_n={n_real}'
    fig.savefig(fig_file + '.png', dpi=150)
    fig.savefig(fig_file + '.pdf')
    print('\nsaved', fig_file + '.{png,pdf}')
