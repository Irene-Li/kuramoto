"""How long does the quenched-bond model take to reach a steady state?

At the best quenched-bond fit (g = 1.3, eta = -0.44, sigma = 0.125,
sigma_eps = 0.7), integrate n realisations (the scan's quenched draws) up to
T = 20000 (model time units, 1/epsilon with epsilon = 1) with snapshots on a
log grid, plus every 2 time units over the last 400, and track

  - the S(r) error against the data and S(r) at r = 0.7, 6.6, 66 mm;
  - how much the profile, relative to its mean phase, still changes: the
    circular correlation |<exp(i[dtheta(x, t + tau) - dtheta(x, t)])>_x| over
    lags tau within the last 400 time units (1: frozen, ~0: unrelated).

The model has no temporal noise, so a steady state could be a frozen
(phase-locked) profile or a profile that keeps changing with steady statistics.

With --noise s, a spatio-temporal frequency noise sigma_d = s is added on
top (stage 1 used 0.02 as a noise floor), to see whether a little noise
changes how the model settles.

Run (from any folder):
      python scripts/bond_quenched_transient.py [--noise 0.02] [--plot]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
plot_only = '--plot' in sys.argv
noise = float(sys.argv[sys.argv.index('--noise') + 1]) if '--noise' in sys.argv else 0.0
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

m, eta, grad, sg, ex = 'bond_quenched', -0.44, 1.3, 0.125, 0.7
T, n, n_chunk = 2e4, 50, 5
t_log = np.unique(np.round(np.geomspace(10, T, 40)))
t_late = T - 400 + np.arange(0, 400, 2.0)
times = np.unique(np.concatenate([t_log, t_late]))
suffix = f'_noise={noise:g}' if noise else ''
data_file = f'Sims/bond_quenched_transient{suffix}.npz'
fig_file = f'Figures/bond_quenched_transient{suffix}'


def run(args):
    chunk, noise = args            # passed in: the worker processes do not see the command-line options
    zo, zb = fdm.quenched_draws(n)
    sl = slice(chunk * n_chunk, (chunk + 1) * n_chunk)
    return fdm.simulate(m, sg, ex, n=n_chunk, T=T, snapshots=tuple(times[:-1]), seed=chunk,
                        z=(zo[sl], zb[sl]), eta=eta, grad=grad, sig_d=noise).astype(np.float32)


if __name__ == '__main__':
    if plot_only or os.path.exists(data_file):
        P = np.load(data_file)['profiles']
    else:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            P = np.concatenate(list(pool.map(run, [(c, noise) for c in range(n // n_chunk)])), axis=1)
        np.savez_compressed(data_file, profiles=P, times=times)
    # P: (time, realisation, L)

    data_S, data_err = fdm.data_structure()
    S = fdm.structure(P)                                         # (time, realisation, r)
    err = fdm.structure_error(S.mean(1), data_S, data_err)
    r_show = [0, 9, len(fdm.r_values) - 1]

    def rel(p):                                                  # phase relative to its circular mean
        z = np.exp(1j * p)
        return z * np.conj(z.mean(-1, keepdims=True) / np.abs(z.mean(-1, keepdims=True)))

    late = times >= t_late[0]
    Z = rel(P[late].astype(float))                               # (time, realisation, L)
    lags = (np.arange(1, late.sum()) * 2.0)[:150]
    corr = np.array([np.abs((Z[k:] * np.conj(Z[:-k])).mean(-1)).mean() for k in range(1, len(lags) + 1)])
    # profile change from each log-grid time to the end
    Zall = rel(P.astype(float))
    to_end = np.abs((Zall * np.conj(Zall[-1])).mean(-1)).mean(-1)

    print(f'{"t":>8s} {"S(r) err":>9s}   S at r = ' + ', '.join(f'{fdm.r_values[i] * 0.66:.1f}' for i in r_show)
          + ' mm   corr with t = T')
    for i, t in enumerate(times):
        if t in t_log:
            print(f'{t:8.0f} {err[i]:9.1f}   ' + '  '.join(f'{S[i, :, j].mean():8.3f}' for j in r_show)
                  + f'   {to_end[i]:.3f}')
    print('\ncorrelation of the relative profile with itself tau later (last 400 time units)')
    for k in [0, 1, 4, 9, 24, 49, 99, 149]:
        if k < len(lags):
            print(f'  tau = {lags[k]:5.0f}: {corr[k]:.3f}')

    import matplotlib.pyplot as plt
    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    lg = np.isin(times, t_log)
    axes[0].plot(times[lg], err[lg], 'o-')
    axes[0].set(xscale='log', yscale='log', xlabel='$t$ (model units)', ylabel='S(r) error', title='fit to the data')
    for j in r_show:
        axes[1].plot(times[lg], S[lg, :, j].mean(1), 'o-', label=f'$r$ = {fdm.r_values[j] * 0.66:.1f} mm')
        axes[1].axhline(data_S[j], ls=':', color=axes[1].lines[-1].get_color())
    axes[1].set(xscale='log', yscale='log', xlabel='$t$ (model units)', ylabel='$S(r)$',
                title='structure function (dotted: data)')
    axes[1].legend(fontsize=9)
    axes[2].plot(lags, corr)
    axes[2].set(xlabel=r'lag $\tau$ (model units)', ylabel='correlation', ylim=(0, 1.02),
                title=r'relative profile, $t$ and $t+\tau$ (last 400 time units)')
    fig.suptitle(rf'quenched bonds, $\sigma$={sg}, $\sigma_\epsilon$={ex}, $\sigma_d$={noise:g}, $g$={grad}, $\eta$={eta}; {n} realisations')
    fig.savefig(fig_file + '.png', dpi=150)
    print('saved', fig_file + '.png')
