"""Kymographs at the best-fit parameters of each disorder model.

The best fit of each model is taken from the spectral fit in
scripts/fit_disorder_models.py (run that first). Every panel uses the same
quenched frequency pattern (realisation `realisation` of the common random
draws) and the same temporal-noise seed, so panels differ only in the model.
The last `n_days` days of a run of length T are shown, in the style of
scripts/kuramoto_bond_disorder_grid.py.

Run (from any folder):
      python scripts/kymographs_best_fit.py [--realisation 0]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
realisation = int(sys.argv[sys.argv.index('--realisation') + 1]) if '--realisation' in sys.argv else 0
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

frames_per_day = 4
n_days = 100
dx = 0.66                     # mm per site
omega_extra = 2 * np.pi / 8.6 # rad/day, added back for display
fig_file = f'Figures/kymographs_best_fit_r{realisation}'
data_file = f'Sims/kymographs_best_fit_r{realisation}.npz'


def frame_times():
    """Recorded times: the last n_days of the run, ending at T."""
    return fdm.T - n_days + (np.arange(n_days * frames_per_day) + 1) / frames_per_day


def best_fits():
    js, amps, k, data_k, _ = fdm.load_fit()
    return fdm.best_fits(js, amps, data_k)


def run(job):
    name, sg, ex = job
    zo, zb = fdm.quenched_draws(realisation + 1)
    times = frame_times()
    snaps = fdm.simulate(name, sg, ex, n=1, snapshots=tuple(times[:-1]), seed=0,
                         z=(zo[realisation:realisation + 1], zb[realisation:realisation + 1]))
    return snaps[:, 0]                # (time, site)


def plot(best, kymos):
    import matplotlib.pyplot as plt
    plt.rc('font', size=14, family='serif')
    plt.rc('mathtext', fontset='cm')
    titles = {'sigma': r'quenched $\omega$ only',
              'freq_noise': r'+ spatio-temporal $\omega$ noise',
              'bond_quenched': r'+ quenched bonds',
              'bond_redraw': r'+ bonds re-drawn every $dt$'}
    n = len(best)
    fig, axes = plt.subplots(1, n, sharey=True, figsize=(3.8 * n + 1.2, 5.2),
                             constrained_layout=True)
    N = kymos.shape[1]
    ts = frame_times() / fdm.epsilon   # days
    extent = [0, fdm.L * dx, ts[-1], ts[0]]
    for ax, (name, sg, ex), ky in zip(axes, best, kymos):
        phases = ky + ts[:, None] * omega_extra
        im = ax.imshow(phases % (2 * np.pi), cmap='twilight', interpolation='none',
                       vmin=0, vmax=2 * np.pi, extent=extent, aspect='auto')
        par = r'$\sigma={:g}$'.format(sg)
        if name != 'sigma':
            par += ', ' + fdm.models[name][0][:-1] + '={:g}$'.format(ex)
        ax.set_title(titles[name] + '\n' + par, fontsize=13)
        ax.set_xlabel(r'$x$ / mm')
    axes[0].set_ylabel(r'$t$ / days')
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_ticks([0, 2 * np.pi])
    cbar.set_ticklabels([r'$0$', r'$2\pi$'])
    cbar.set_label(r'$\theta$')
    fig.savefig(fig_file + '.png', dpi=200)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.{png,pdf}')


if __name__ == '__main__':
    best = best_fits()
    for b in best:
        print('best fit:', b)
    with ProcessPoolExecutor(max_workers=len(best)) as pool:
        kymos = np.array(list(pool.map(run, best)))
    np.savez_compressed(data_file, kymos=kymos, names=[b[0] for b in best],
                        sigmas=[b[1] for b in best], extras=[b[2] for b in best])
    plot(best, kymos)
