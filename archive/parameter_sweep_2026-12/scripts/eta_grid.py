"""Frequency noise at fixed sigma and sigma_d, on a grid of eta.

Every stage-2 best fit of the frequency-noise model picked sigma ~ 0.1 and
sigma_d ~ 0.5, so here those are fixed (g = 1.3) and only eta varies. Each eta
gets n realisations with the scan's quenched draws and noise (common random
numbers), and is scored on

  - the structure function S(r) (as in fit_stage2_components.py);
  - the flatness F(r) (as in stage2_summary.py);
  - the depth of the V: mean phase of the middle third minus the mean of the
    two ends (10 sites each), compared with the data's 9 segments.

Run (from any folder):
      python scripts/eta_grid.py [--sigma 0.1] [--sigma_d 0.5] [--g 1.3] [--eta_max 0.2] [--plot]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


sigma = float(arg('--sigma', 0.1))
sigma_d = float(arg('--sigma_d', 0.5))
grad = float(arg('--g', 1.3))
eta_max = float(arg('--eta_max', 0.2))
plot_only = '--plot' in sys.argv
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402
from stage2_summary import flatness, data_flatness, flatness_error   # noqa: E402

T, n, n_chunk = 5e3, 50, 25
etas = np.round(np.arange(-1.2, eta_max + 0.01, 0.1), 2)
tag = f'sigma={sigma:g}_sigma_d={sigma_d:g}_g={grad:g}' + ('' if eta_max == 0.2 else f'_eta<={eta_max:g}')
data_file = f'Sims/eta_grid_{tag}.npz'
fig_file = f'Figures/eta_grid_{tag}'


def run(args):
    # everything is passed in: the worker processes do not see the command-line options
    eta, chunk, sigma, sigma_d, grad = args
    zo, zb = fdm.quenched_draws(n)
    sl = slice(chunk * n_chunk, (chunk + 1) * n_chunk)
    return fdm.simulate('freq_noise', sigma, sigma_d, n=n_chunk, T=T, snapshots=(T / 2,), seed=chunk,
                        z=(zo[sl], zb[sl]), eta=eta, grad=grad).astype(np.float32)


def v_depth(P):
    P = np.asarray(P, float)
    L = P.shape[-1]
    return P[..., L // 3:2 * L // 3].mean(-1) - (P[..., :10].mean(-1) + P[..., -10:].mean(-1)) / 2


if __name__ == '__main__':
    if plot_only or os.path.exists(data_file):
        P = np.load(data_file)['profiles']
    else:
        k = n // n_chunk
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            out = list(pool.map(run, [(e, c, sigma, sigma_d, grad) for e in etas for c in range(k)]))
        P = np.stack([np.concatenate(out[i * k:(i + 1) * k], axis=1) for i in range(len(etas))])
        np.savez_compressed(data_file, profiles=P, etas=etas)
    # P: (eta, snapshot [T/2, T], realisation, L)

    data_S, data_err = fdm.data_structure()
    data_F, data_F_err = data_flatness()
    segs = [np.asarray(s, float) for s in fdm.segment_phases()]
    data_v = np.array([s[len(s) // 3:2 * len(s) // 3].mean() - (s[:10].mean() + s[-10:].mean()) / 2 for s in segs])
    S = fdm.structure(P)                                             # (eta, snapshot, realisation, r)
    with np.errstate(all='ignore'):
        eS = fdm.structure_error(S.mean(2), data_S, data_err)        # (eta, snapshot)
    eF = np.array([flatness_error(P[i, -1], data_F, data_F_err) for i in range(len(etas))])
    V = v_depth(P[:, -1])                                            # (eta, realisation)
    ratio = S[:, -1].mean(1) / data_S
    ri = [0, 4, 9, 14, len(fdm.r_values) - 1]

    print(f'sigma = {sigma}, sigma_d = {sigma_d}, g = {grad}; T = {int(T)}, {n} realisations')
    print(f'data: middle minus ends median {np.median(data_v):+.1f} (range {data_v.min():+.1f} to {data_v.max():+.1f}), V in 9 of 9')
    print(f'{"eta":>6s} {"S(r)":>7s} {"(T/2)":>7s} {"flat":>6s}  {"V depth":>8s} {"V frac":>6s}   model/data S at '
          + ', '.join(f'{fdm.r_values[i] * 0.66:.1f}' for i in ri) + ' mm')
    for i, eta in enumerate(etas):
        print(f'{eta:6.2f} {eS[i, 1]:7.1f} {eS[i, 0]:7.1f} {eF[i]:6.1f}  {np.median(V[i]):+8.1f} {np.mean(V[i] < 0):6.2f}   '
              + '  '.join(f'{x:.2f}' for x in ratio[i, ri]))

    import matplotlib.pyplot as plt
    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    dx = 0.66
    fig = plt.figure(figsize=(24, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 7)
    ax = fig.add_subplot(gs[0, :2])
    ax.plot(etas, eS[:, 1], 'o-', label='S(r), t = T')
    ax.plot(etas, eS[:, 0], 'o:', color='C0', alpha=0.5, label='S(r), t = T/2')
    ax.plot(etas, eF, 's-', label='flatness')
    ax.set(yscale='log', xlabel=r'$\eta$', ylabel='error', title=rf'$\sigma$ = {sigma:g}, $\sigma_d$ = {sigma_d:g}, $g$ = {grad:g}')
    ax.legend()
    ax = fig.add_subplot(gs[0, 2:4])
    parts = ax.violinplot(list(V), positions=etas, widths=0.08, showextrema=False)
    ax.plot(etas, np.median(V, 1), 'k.-', label='model, median')
    ax.axhspan(data_v.min(), data_v.max(), color='C3', alpha=0.15, label='data, range of 9')
    ax.axhline(np.median(data_v), color='C3', label='data, median')
    ax.axhline(0, color='0.5', lw=0.8)
    ax.set(xlabel=r'$\eta$', ylabel='middle minus ends', title='depth of the V (negative: V)')
    ax.legend(fontsize=9)
    ax = fig.add_subplot(gs[0, 4:])
    r = fdm.r_values * dx
    for i in range(0, len(etas), 2):
        ax.plot(r, ratio[i], color=plt.cm.viridis(i / (len(etas) - 1)), label=rf'$\eta$ = {etas[i]:g}')
    ax.fill_between(r, np.exp(-2 * data_err), np.exp(2 * data_err), color='0.85', label=r'data $\pm$2 s.e.')
    ax.axhline(1, color='k', lw=1)
    ax.set(xscale='log', yscale='log', xlabel=r'$r$ / mm', ylabel='model / data', title='S(r) relative to the data')
    ax.legend(fontsize=8, ncol=2)
    show = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0]
    ax0 = fig.add_subplot(gs[1, 0])
    for s in segs:
        ax0.plot(np.arange(len(s)) * dx, s - s[0], lw=1)
    ax0.set(title='data', xlabel=r'$x$ / mm', ylabel=r'$\theta-\theta(0)$', ylim=(-45, 35))
    for j, e in enumerate(show, 1):
        i = int(np.argmin(abs(etas - e)))
        ax = fig.add_subplot(gs[1, j], sharey=ax0)
        for q in P[i, -1, :9]:
            ax.plot(np.arange(len(q)) * dx, q - q[0], lw=1)
        ax.set(title=rf'$\eta$ = {etas[i]:g}: S(r) {eS[i, 1]:.0f}, V {np.median(V[i]):+.1f}', xlabel=r'$x$ / mm')
    fig.savefig(fig_file + '.png', dpi=110)
    print('saved', fig_file + '.png')
