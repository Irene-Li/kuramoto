"""Kymographs and violin plots at the stage-2 best fits.

Reads the scan of scripts/fit_stage2_components.py (run that first, with the
same --T and --n), takes the best (sigma, extra) of each model on the
structure function S(r), and

  - simulates n_check fresh realisations (new quenched draws and noise) at each
    best fit; the violins show the bootstrap, over those realisations, of the
    error on S(r), so they are not biased by having picked the best grid point;
  - plots one kymograph per model (last n_days days), all with the same
    quenched frequency pattern and noise seed.

Run (from any folder):
      python scripts/stage2_kymographs_violins.py [--T 5e3] [--n 50] [--g 1.3] [--eta -0.44]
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
n_real = int(arg('--n', 50))
grad = float(arg('--g', 1.3))
eta = float(arg('--eta', -0.44))
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

n_check, n_chunk = 96, 24
frames_per_day, n_days = 4, 100
dx = 0.66
omega_extra = 2 * np.pi / 8.6         # rad/day, added back for display
tag = f'g={grad:g}_eta={eta:g}_T={int(T)}_n={n_real}'
scan_file = f'Sims/fit_stage2_{tag}.npz'
out_file = f'Sims/stage2_best_{tag}.npz'
fig_file = f'Figures/stage2_best_{tag}'
order = ['sigma', 'freq_noise', 'bond_quenched', 'bond_redraw']
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds', 'bond_redraw': r'+ bonds re-drawn every $dt$'}
extra_label = {'freq_noise': r'\sigma_d', 'bond_quenched': r'\sigma_\epsilon', 'bond_redraw': r'\sigma_\epsilon'}


def frame_times(T):
    return T - n_days + (np.arange(n_days * frames_per_day) + 1) / frames_per_day


def run(args):
    # everything is passed in: the worker processes do not see the command-line options
    kind, (name, sg, ex), chunk, T, eta, grad = args
    if kind == 'check':
        zo, zb = fdm.quenched_draws(n_check, seed0=1)
        sl = slice(chunk * n_chunk, (chunk + 1) * n_chunk)
        return fdm.simulate(name, sg, ex, n=n_chunk, T=T, snapshots=(), seed=100 + chunk,
                            z=(zo[sl], zb[sl]), eta=eta, grad=grad)[-1]
    zo, zb = fdm.quenched_draws(1)
    return fdm.simulate(name, sg, ex, n=1, T=T, snapshots=tuple(frame_times(T)[:-1]), seed=0,
                        z=(zo, zb), eta=eta, grad=grad)[:, 0]


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    f = np.load(scan_file)
    with np.errstate(all='ignore'):
        err = fdm.structure_error(fdm.structure(f['profiles'])[:, -1].mean(1), data_S, data_err)
    err = np.where(np.isfinite(err), err, np.inf)
    order = [m for m in order if m in set(f['names'])]     # the models this scan has (the (g, eta) map: one)
    best = {}
    for m in order:
        idx = np.where(f['names'] == m)[0]
        b = idx[np.argmin(err[idx])]
        best[m] = (m, float(f['sigmas'][b]), float(f['extras'][b]))
        print('best fit:', best[m])

    n = n_check // n_chunk
    jobs = ([('check', best[m], c, T, eta, grad) for m in order for c in range(n)]
            + [('kymo', best[m], 0, T, eta, grad) for m in order])
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        out = list(pool.map(run, jobs))
    fresh = {m: np.concatenate(out[i * n:(i + 1) * n]) for i, m in enumerate(order)}
    kymos = dict(zip(order, out[len(order) * n:]))
    np.savez_compressed(out_file, **{f'fresh_{m}': fresh[m].astype(np.float32) for m in order},
                        **{f'kymo_{m}': kymos[m].astype(np.float32) for m in order})

    # error on S(r) from the fresh realisations, with a paired bootstrap
    rng = np.random.default_rng(1)
    boots = rng.integers(0, n_check, (4000, n_check))
    score, boot = {}, {}
    print(f'\nerror on S(r) at the best fit, {n_check} fresh realisations')
    for m in order:
        S = fdm.structure(fresh[m])
        score[m] = fdm.structure_error(S.mean(0), data_S, data_err)
        boot[m] = np.array([fdm.structure_error(S[b].mean(0), data_S, data_err) for b in boots])
    for m in order:
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        print(f'{m:>14s}: {score[m]:8.1f}  [{lo:8.1f}, {hi:8.1f}]   '
              + (f'P(beats freq_noise) = {np.mean(boot[m] < boot["freq_noise"]):.3f}' if 'freq_noise' in boot else ''))

    plt.rc('font', size=13, family='serif')
    plt.rc('mathtext', fontset='cm')
    colors = dict(zip(order, plt.cm.tab10.colors))

    def label(m):
        _, sg, ex = best[m]
        return rf'$\sigma={sg:g}$' + ('' if m == 'sigma' else rf', ${extra_label[m]}={ex:g}$')

    # ---- kymographs
    fig, axes = plt.subplots(1, len(order), sharey=True, figsize=(3.8 * len(order) + 1.2, 5.2),
                             constrained_layout=True, squeeze=False)
    axes = axes[0]
    ts = frame_times(T)
    extent = [0, fdm.L * dx, ts[-1], ts[0]]
    for ax, m in zip(axes, order):
        im = ax.imshow((kymos[m] + ts[:, None] * omega_extra) % (2 * np.pi), cmap='twilight',
                       interpolation='none', vmin=0, vmax=2 * np.pi, extent=extent, aspect='auto')
        ax.set_title(titles[m] + '\n' + label(m), fontsize=13)
        ax.set_xlabel(r'$x$ / mm')
    axes[0].set_ylabel(r'$t$ / days')
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_ticks([0, 2 * np.pi])
    cbar.set_ticklabels([r'$0$', r'$2\pi$'])
    cbar.set_label(r'$\theta$')
    fig.suptitle(rf'best fits with $g={grad:g}$, $\eta={eta:g}$')
    fig.savefig(fig_file + '_kymographs.png', dpi=200)
    fig.savefig(fig_file + '_kymographs.pdf')

    # ---- violins (linear scale) and S(r) of the fresh realisations
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for i, m in enumerate(order):
        parts = ax.violinplot(boot[m], positions=[i], showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(colors[m])
        ax.plot(i, score[m], 'o', color=colors[m])
        ax.annotate(f'{score[m]:.0f}', (i, score[m]), textcoords='offset points', xytext=(12, 0), va='center')
    ax.set_xticks(range(len(order)), [titles[m] + '\n' + label(m) for m in order], rotation=15, ha='right',
                  fontsize=11)
    ax.set_ylim(bottom=0)
    ax.set(ylabel=r'error on $\log S(r)$',
           title=f'error at each best fit ({n_check} fresh realisations; violin: bootstrap)')
    r = fdm.r_values * dx
    ax2.fill_between(r, data_S * np.exp(-data_err), data_S * np.exp(data_err), color='0.8')
    ax2.plot(r, data_S, 'k', lw=2, label='data')
    for m in order:
        ax2.plot(r, fdm.structure(fresh[m]).mean(0), color=colors[m], label=titles[m])
    ax2.set(xscale='log', yscale='log', xlabel=r'$r$ / mm',
            ylabel=r'$S(r)=\langle[\theta(x+r)-\theta(x)]^2\rangle$', title='structure function at the best fits')
    ax2.legend(fontsize=10)
    fig.savefig(fig_file + '_violins.png', dpi=150)
    fig.savefig(fig_file + '_violins.pdf')
    print('saved', fig_file + '_{kymographs,violins}.{png,pdf}')
