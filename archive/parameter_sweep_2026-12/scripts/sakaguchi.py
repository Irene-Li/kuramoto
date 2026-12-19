"""The chain with the plain phase-lag coupling c(x) = sin(x - alpha).

    d theta_i / dt = omega_i + sin(theta_{i+1} - theta_i - alpha) + sin(theta_{i-1} - theta_i - alpha)

with the same ends as fit_disorder_models.py: an imaginary neighbour ahead by
g, adding sin(g - alpha). Since sin(x - a) = cos a [sin x + tan a (1 - cos x)] - sin a,
this is the model of the fits with eta = tan(alpha), coupling strength
cos(alpha) instead of 1, and all frequencies shifted by -2 sin(alpha) (the end
sites by the same amount relative to their boost). It is compared with the
eta grid (scripts/eta_grid.py) at eta = tan(alpha).

Run (from any folder):
      python scripts/sakaguchi.py [--sigma 0.1] [--g 1.3] [--plot]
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


sigma = float(arg('--sigma', 0.1))
grad = float(arg('--g', 1.3))
plot_only = '--plot' in sys.argv
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402
from stage2_summary import data_flatness, flatness_error            # noqa: E402
from eta_grid import v_depth                                         # noqa: E402

T, n, n_chunk, dt = 5e3, 50, 25, 0.01
alphas_deg = [-16.7, -31.0, -42.0, -50.2, -60.0, -70.0]   # eta = tan(alpha) = -0.3, -0.6, -0.9, -1.2, -1.73, -2.75
sigma_ds = [0.0, 0.5]
tag = f'sigma={sigma:g}_g={grad:g}'
data_file = f'Sims/sakaguchi_{tag}.npz'
fig_file = f'Figures/sakaguchi_{tag}'


def simulate(args):
    a_deg, sd, chunk, sigma, grad = args
    a = np.radians(a_deg)
    zo, _ = fdm.quenched_draws(n)
    om = sigma * zo[chunk * n_chunk:(chunk + 1) * n_chunk]
    rng = np.random.default_rng([11, chunk, int(round(-a_deg * 10)), int(round(sd * 100))])
    th = np.zeros((n_chunk, fdm.L))
    ghost = np.sin(grad - a)
    sq = np.sqrt(dt)
    out = []
    n_steps = int(round(T / dt))
    for step in range(1, n_steps + 1):
        d = th[:, 1:] - th[:, :-1]
        rhs = om.copy()
        rhs[:, :-1] += np.sin(d - a)           # on site b from site b+1
        rhs[:, 1:] += np.sin(-d - a)           # on site b+1 from site b
        rhs[:, 0] += ghost
        rhs[:, -1] += ghost
        th += dt * rhs
        if sd:
            th += sq * sd * rng.normal(size=th.shape)
        if step == n_steps // 2 or step == n_steps:
            out.append(fdm.unwrap(th.copy()))
    return np.stack(out).astype(np.float32)    # (snapshot, realisation, L)


if __name__ == '__main__':
    combos = list(product(alphas_deg, sigma_ds))
    k = n // n_chunk
    if plot_only or os.path.exists(data_file):
        P = np.load(data_file)['profiles']
    else:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            out = list(pool.map(simulate, [(a, sd, c, sigma, grad) for a, sd in combos for c in range(k)]))
        P = np.stack([np.concatenate(out[i * k:(i + 1) * k], axis=1) for i in range(len(combos))])
        np.savez_compressed(data_file, profiles=P, alphas=[c[0] for c in combos], sigma_ds=[c[1] for c in combos])
    # P: (combo, snapshot [T/2, T], realisation, L)

    data_S, data_err = fdm.data_structure()
    data_F, data_F_err = data_flatness()
    r = fdm.r_values * 0.66
    far = r > 10

    def scores(Q):
        S = fdm.structure(Q).mean(-2)           # (..., snapshot, r): mean over realisations
        with np.errstate(all='ignore'):
            e_all = np.sum(((np.log(S) - np.log(data_S)) / data_err) ** 2, -1)
            e_far = np.sum(((np.log(S[..., far]) - np.log(data_S[far])) / data_err[far]) ** 2, -1)
        return S, e_all, e_far

    S, eA, eL = scores(P)
    grids = {}
    for sd in sigma_ds:
        f = f'Sims/eta_grid_sigma={sigma:g}_sigma_d={sd:g}_g={grad:g}.npz'
        if os.path.exists(f):
            g = np.load(f)
            grids[sd] = (g['etas'], g['profiles'])
    print(f'sin(x - alpha), sigma = {sigma}, g = {grad}; T = {int(T)}, {n} realisations')
    print('compared with sin x + eta (1 - cos x) at eta = tan(alpha) (eta grid, nearest eta)')
    print(f'{"alpha":>6s} {"eta":>6s} {"cos a":>5s} {"sd":>4s} | {"S all":>7s} {"(T/2)":>7s} {"S r>10":>7s} {"flat":>6s} {"V":>6s} |'
          f' {"grid: S all":>11s} {"S r>10":>7s} {"V":>6s}')
    for i, (a, sd) in enumerate(combos):
        eta = np.tan(np.radians(a))
        eF = flatness_error(P[i, -1], data_F, data_F_err)
        line = (f'{a:6.1f} {eta:6.2f} {np.cos(np.radians(a)):5.2f} {sd:4.1f} | {eA[i, 1]:7.0f} {eA[i, 0]:7.0f} {eL[i, 1]:7.1f}'
                f' {eF:6.1f} {np.median(v_depth(P[i, -1])):+6.1f} |')
        if sd in grids:
            ge, gp = grids[sd]
            j = int(np.argmin(abs(ge - eta)))
            if abs(ge[j] - eta) < 0.05:
                _, gA, gL = scores(gp[j])
                line += f' {gA[1]:11.0f} {gL[1]:7.1f} {np.median(v_depth(gp[j, -1])):+6.1f}  (eta {ge[j]:g})'
        print(line)

    import matplotlib.pyplot as plt
    plt.rc('font', size=11, family='serif')
    plt.rc('mathtext', fontset='cm')
    dx = 0.66
    segs = [np.asarray(s, float) for s in fdm.segment_phases()]
    fig, axes = plt.subplots(len(sigma_ds), len(alphas_deg) + 1, figsize=(26, 8), sharey=True, constrained_layout=True)
    for row, sd in zip(axes, sigma_ds):
        for s in segs:
            row[0].plot(np.arange(len(s)) * dx, s - s[0], lw=1)
        row[0].set(title='data', ylabel=rf'$\sigma_d$ = {sd:g}' + '\n' + r'$\theta-\theta(0)$')
        for j, a in enumerate(alphas_deg):
            i = combos.index((a, sd))
            ax = row[j + 1]
            for q in P[i, -1, :8]:
                ax.plot(np.arange(len(q)) * dx, q - q[0], lw=1)
            ax.set_title(rf'$\alpha$ = {a:g}° ($\eta$ = {np.tan(np.radians(a)):.2f})' + '\n'
                         + rf'S {eA[i, 1]:.0f}, S($r$>10) {eL[i, 1]:.1f}, V {np.median(v_depth(P[i, -1])):+.1f}', fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel(r'$x$ / mm')
    axes[0, 0].set_ylim(-60, 60)
    fig.suptitle(rf'$c(x) = \sin(x-\alpha)$, $\sigma$ = {sigma:g}, $g$ = {grad:g}')
    fig.savefig(fig_file + '.png', dpi=95)
    print('saved', fig_file + '.png')
