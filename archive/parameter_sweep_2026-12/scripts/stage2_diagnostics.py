"""Diagnostics beyond the mean S(r), at the stage-2 best fits of one (g, eta).

Needs the outputs of scripts/fit_stage2_components.py and
scripts/stage2_kymographs_violins.py for the same --T, --n, --g, --eta (the
latter saves 96 fresh realisations at each model's best fit). For frequency
noise and quenched bonds, compared with the 9 data segments:

  _profiles   example phase profiles (the first 9 fresh realisations);
  _structure  S(r) of every single profile, with the mean and the median;
  _short      short scales: zoomed profiles, the distribution of the phase
              differences between neighbours, and the flatness
              F(r) = <dtheta^4> / <dtheta^2>^2 (3 for a Gaussian).

It also prints the error on S(r) and on the flatness (see stage2_summary.py).
Note: the data phases come from 12 discrete stages, the simulated ones are
continuous; this matters for the distribution at one or two sites.

Run (from any folder):
      python scripts/stage2_diagnostics.py [--T 5e3] [--n 50] [--g 1.3] [--eta -0.44]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


T = float(arg('--T', 5e3))
n_real = int(arg('--n', 50))
grad = float(arg('--g', 1.3))
eta = float(arg('--eta', -0.44))
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402
from stage2_summary import flatness, data_flatness, flatness_error, flat_r   # noqa: E402

tag = f'g={grad:g}_eta={eta:g}_T={int(T)}_n={n_real}'
dx = 0.66
shown = {'freq_noise': (r'+ spatio-temporal $\omega$ noise', r'\sigma_d', 'C1'),
         'bond_quenched': (r'+ quenched bonds', r'\sigma_\epsilon', 'C2')}


def one(p):
    return np.array([np.mean((p[k:] - p[:-k]) ** 2) for k in fdm.r_values])


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    data_F, data_F_err = data_flatness()
    segs = [np.asarray(s, float) for s in fdm.segment_phases()]
    r = fdm.r_values * dx

    # best fit of each model on S(r), as in stage2_kymographs_violins.py
    f = np.load(f'Sims/fit_stage2_{tag}.npz')
    with np.errstate(all='ignore'):
        err = fdm.structure_error(fdm.structure(f['profiles'])[:, -1].mean(1), data_S, data_err)
    err = np.where(np.isfinite(err), err, np.inf)
    fresh = np.load(f'Sims/stage2_best_{tag}.npz')
    sets = {}
    for m, (name, lab, c) in shown.items():
        if f'fresh_{m}' not in fresh.files:      # the (g, eta) map scans frequency noise only
            continue
        idx = np.where(f['names'] == m)[0]
        b = idx[np.argmin(err[idx])]
        P = fresh[f'fresh_{m}'].astype(float)
        St = fdm.structure(P)
        eS = float(fdm.structure_error(St.mean(0), data_S, data_err))
        eF = flatness_error(P, data_F, data_F_err)
        label = f'{name}\n$\\sigma={f["sigmas"][b]:g}$, ${lab}={f["extras"][b]:g}$'
        sets[m] = (label, P, St, c)
        print(f'{m:>14s}: sigma = {f["sigmas"][b]:g}, extra = {f["extras"][b]:g};  {len(P)} fresh realisations: '
              f'error on S(r) {eS:.0f}, on flatness {eF:.0f}, total {eS + eF:.0f};  '
              f'flatness at one site {flatness(P)[0]:.1f} (data {data_F[0]:.1f})')

    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    head = rf'$g={grad:g}$, $\eta={eta:g}$, $T={int(T)}$'

    # ---- example profiles
    nc = 1 + len(sets)
    fig, axes = plt.subplots(1, nc, figsize=(5 * nc, 4.8), sharex=True, sharey=True, constrained_layout=True)
    for s in segs:
        axes[0].plot(np.arange(len(s)) * dx, s - s[0], lw=1)
    axes[0].set(title='data\nthe 9 segments', ylabel=r'$\theta-\theta(0)$')
    for ax, (label, P, St, c) in zip(axes[1:], sets.values()):
        for q in P[:9]:
            ax.plot(np.arange(len(q)) * dx, q - q[0], lw=1)
        ax.set_title(label)
    for ax in axes:
        ax.set_xlabel(r'$x$ / mm')
    fig.suptitle(f'phase profiles at the best fits ({head}; 9 fresh realisations)')
    fig.savefig(f'Figures/stage2_diag_{tag}_profiles.png', dpi=130)

    # ---- S(r) of every profile
    fig, axes = plt.subplots(1, nc, figsize=(5 * nc, 5), sharex=True, sharey=True, constrained_layout=True)
    for s in segs:
        axes[0].plot(r, one(s), color='0.4', lw=0.8)
    axes[0].plot(r, data_S, 'k', lw=2.5, label='data, pooled')
    axes[0].set(title='data\nthe 9 segments', ylabel=r'$S_i(r)$')
    for ax, (label, P, St, c) in zip(axes[1:], sets.values()):
        for q in St:
            ax.plot(r, q, color=c, lw=0.5, alpha=0.35)
        ax.plot(r, data_S, 'k', lw=2.5, label='data, pooled')
        ax.plot(r, St.mean(0), color='C3', lw=2, ls='--', label=f'mean of {len(St)}')
        ax.plot(r, np.median(St, 0), color='C0', lw=2, ls=':', label=f'median of {len(St)}')
        ax.set_title(label)
    for ax in axes:
        ax.set(xscale='log', yscale='log', ylim=(0.05, 2e3), xlabel=r'$r$ / mm')
        ax.legend(fontsize=10)
    fig.suptitle(f'structure function of every profile at the best fits ({head})')
    fig.savefig(f'Figures/stage2_diag_{tag}_structure.png', dpi=130)

    # ---- short scales
    groups = [('data', segs, 'k')] + [(label, list(P), c) for label, P, St, c in sets.values()]
    fig, axes = plt.subplots(2, max(nc, 3), figsize=(5 * max(nc, 3), 8.8), constrained_layout=True)
    bins = np.linspace(-8, 8, 81)
    x = (bins[:-1] + bins[1:]) / 2
    for j, (label, P, c) in enumerate(groups):
        short = label.split('\n')[0]
        for k, p in enumerate(P[:4]):
            w = p[40:100]
            axes[0, j].plot(np.arange(len(w)) * dx, w - w.mean() + 4 * k, color=c, lw=1.2)
        axes[0, j].set(title=label, xlabel=r'$x$ / mm (a 40 mm window)', yticks=[])
        d = np.concatenate([np.diff(p) for p in P])
        h, _ = np.histogram(d / d.std(), bins=bins, density=True)
        axes[1, 0].plot(x * d.std(), h / d.std(), color=c, label=short)
        axes[1, 1].semilogy(x, np.where(h > 0, h, np.nan), 'o-', ms=3, color=c, label=short)
        axes[1, 2].loglog(flat_r * dx, flatness(P), 'o-', color=c, label=short)
    axes[1, 0].set(xlim=(-1.5, 1.5), xlabel=r'$\Delta\theta=\theta_{i+1}-\theta_i$ / rad', ylabel='density',
                   title='neighbour phase differences')
    g = np.linspace(-6, 6, 200)
    axes[1, 1].semilogy(g, np.exp(-g ** 2 / 2) / np.sqrt(2 * np.pi), ':', color='0.5', label='Gaussian')
    axes[1, 1].set(ylim=(1e-5, 1), xlabel=r'$\Delta\theta$ / rms', title='same, in units of the rms (log scale)')
    axes[1, 2].axhline(3, ls=':', color='0.5')
    axes[1, 2].set(xlabel=r'$r$ / mm', ylabel='flatness',
                   title=r'flatness $\langle\Delta\theta^4\rangle/\langle\Delta\theta^2\rangle^2$ (Gaussian: 3)')
    for ax in axes[1]:
        ax.legend(fontsize=9)
    fig.suptitle(f'short scales at the best fits ({head})')
    fig.savefig(f'Figures/stage2_diag_{tag}_short.png', dpi=130)
    print(f'saved Figures/stage2_diag_{tag}_{{profiles,structure,short}}.png')
