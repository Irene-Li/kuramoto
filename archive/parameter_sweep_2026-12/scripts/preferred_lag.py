"""Coupling with a preferred phase lag k* between neighbours.

    c(x) = sin(x) (cos k* - cos x) / sin^2 k*  +  eta (1 - cos x)

The odd part is repulsive at synchrony (c'(0) < 0), zero at x = 0 and +-k*,
and attractive around +-k* (normalised so that c'(k*) = 1, the stiffness of
sin x at 0). Locked stretches therefore prefer slopes |k| ~ k*, joined at
kinks (V's and Lambda's). Same chain, boundary (imaginary neighbour ahead by g
at both ends) and quenched frequency draws as fit_disorder_models.py.

Run (from any folder):
      python scripts/preferred_lag.py [--T 2000] [--n 20] [--sigma 0.1] [--sigma_d 0] [--plot]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


T = float(arg('--T', 2e3))
n = int(arg('--n', 20))
sigma = float(arg('--sigma', 0.1))
sigma_d = float(arg('--sigma_d', 0.0))
plot_only = '--plot' in sys.argv
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402

kstars = [0.15, 0.25, 0.35]
etas = [0.0, -0.3, -0.8]
grads = ['k*', 1.3]                     # boundary: imaginary neighbour ahead by k* or by 1.3
tag = f'sigma={sigma:g}_sigma_d={sigma_d:g}_T={int(T)}_n={n}'
data_file = f'Sims/preferred_lag_{tag}.npz'
fig_file = f'Figures/preferred_lag_{tag}'


def coupling(x, ks, eta):
    return np.sin(x) * (np.cos(ks) - np.cos(x)) / np.sin(ks) ** 2 + eta * (1 - np.cos(x))


def simulate(args):
    ks, eta, g, T, n, sigma, sigma_d = args
    g = ks if g == 'k*' else g
    dt = 0.005 if ks < 0.2 else 0.01                # the coupling is stiff at large x for small k*
    zo, _ = fdm.quenched_draws(n)
    om = sigma * zo
    boundary = coupling(g, ks, eta)
    rng = np.random.default_rng([7, int(ks * 100), int(round(-eta * 100)), int(g * 100)])
    th = np.zeros((n, fdm.L))
    for step in range(int(round(T / dt))):
        d = th[:, 1:] - th[:, :-1]
        rhs = om.copy()
        rhs[:, :-1] += coupling(d, ks, eta)
        rhs[:, 1:] += coupling(-d, ks, eta)
        rhs[:, 0] += boundary
        rhs[:, -1] += boundary
        th += dt * rhs
        if sigma_d:
            th += np.sqrt(dt) * sigma_d * rng.normal(size=th.shape)
        if step == int(round(T / 2 / dt)):
            half = fdm.unwrap(th.copy())
    assert np.all(np.isfinite(th)), args
    return np.stack([half, fdm.unwrap(th)]).astype(np.float32)


def kinks(P, w=7):
    """Number of turning points of the profile smoothed over w sites (slope changes sign)."""
    k = np.ones(w) / w
    s = np.array([np.convolve(p, k, mode='valid') for p in P.reshape(-1, P.shape[-1])])
    ds = np.sign(np.diff(s, axis=-1))
    return (np.abs(np.diff(ds, axis=-1)) > 0).sum(-1).reshape(P.shape[:-1])


def v_depth(P):
    L = P.shape[-1]
    return P[..., L // 3:2 * L // 3].mean(-1) - (P[..., :10].mean(-1) + P[..., -10:].mean(-1)) / 2


if __name__ == '__main__':
    combos = list(product(kstars, etas, grads))
    if plot_only or os.path.exists(data_file):
        P = np.load(data_file)['profiles']
    else:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            P = np.stack(list(pool.map(simulate, [(*c, T, n, sigma, sigma_d) for c in combos])))
        np.savez_compressed(data_file, profiles=P)
    # P: (combo, snapshot [T/2, T], realisation, L)

    data_S, data_err = fdm.data_structure()
    segs = [np.asarray(s, float) for s in fdm.segment_phases()]
    dv = np.array([v_depth(s) for s in segs])
    dk = np.array([kinks(s[None])[0] for s in segs])
    S = fdm.structure(P).mean(2)
    with np.errstate(all='ignore'):
        eS = fdm.structure_error(S, data_S, data_err)
    print(f'sigma = {sigma}, sigma_d = {sigma_d}; T = {int(T)}, {n} realisations')
    print(f'data: V depth median {np.median(dv):+.1f}; turning points (7-site smoothing) median {np.median(dk):.0f}')
    print(f'{"k*":>5s} {"eta":>5s} {"g":>4s} {"S(r) err":>9s} {"(T/2)":>8s} {"V depth":>8s} {"V frac":>6s} {"turns":>6s}'
          f' {"|slope|":>7s}  model/data S at 0.7, 9.2, 66 mm')
    ri = [0, 9, len(fdm.r_values) - 1]
    for i, (ks, eta, g) in enumerate(combos):
        V = v_depth(P[i, -1])
        sl = np.abs(np.diff(P[i, -1], axis=-1)).mean()
        print(f'{ks:5.2f} {eta:5.1f} {str(g):>4s} {eS[i, 1]:9.0f} {eS[i, 0]:8.0f} {np.median(V):+8.1f} {np.mean(V < 0):6.2f}'
              f' {np.median(kinks(P[i, -1])):6.0f} {sl:7.2f}  ' + ' '.join(f'{x:.2f}' for x in S[i, 1, ri] / data_S[ri]))

    import matplotlib.pyplot as plt
    plt.rc('font', size=11, family='serif')
    plt.rc('mathtext', fontset='cm')
    dx = 0.66
    fig, axes = plt.subplots(len(grads), len(kstars) * len(etas) + 1, figsize=(30, 7.5),
                             sharey=True, constrained_layout=True)
    for row in axes:
        for s in segs:
            row[0].plot(np.arange(len(s)) * dx, s - s[0], lw=1)
        row[0].set(title='data', ylabel=r'$\theta-\theta(0)$')
    for i, (ks, eta, g) in enumerate(combos):
        r = grads.index(g)
        col = 1 + kstars.index(ks) * len(etas) + etas.index(eta)
        ax = axes[r, col]
        for q in P[i, -1, :6]:
            ax.plot(np.arange(len(q)) * dx, q - q[0], lw=1)
        ax.set_title(rf'$k^*$={ks:g}, $\eta$={eta:g}, $g$={g}' + '\n' + rf'V {np.median(v_depth(P[i, -1])):+.1f}, S err {eS[i, 1]:.0f}',
                     fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel(r'$x$ / mm')
    axes[0, 0].set_ylim(-60, 60)
    fig.savefig(fig_file + '.png', dpi=90)
    print('saved', fig_file + '.png')
