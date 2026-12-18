"""Stage 1 of the two-stage fit: the baseline SK model.

Fit the quenched frequency disorder sigma, the boundary gradient g (phase
gradients -g and +g at the two ends) and the coupling asymmetry eta,
c(x) = sin(x) + eta (1 - cos(x)), to the RAW spatial spectrum of the data:
|theta_k| of the unwrapped phase with only the mean removed (k = 0 is not
used), as in notebooks/inference/matching_with_data.ipynb.

A tiny spatio-temporal frequency noise (sigma_d = noise_floor) is added so
that the runs settle. Stage 2 then fixes g and eta and adds the extra
disorder (scripts/fit_disorder_models.py).

Score: the structure function S(r) = <[theta(x + r) - theta(x)]^2>, compared
in log with each r weighted by the bootstrap error of the data over the 9
segments (see fit_disorder_models.py). Nothing is removed from the profiles.
The errors of the raw spectrum |theta_k| (log, and the paper's square error)
are reported for comparison.

Run (from any folder):
      python scripts/fit_stage1_baseline.py [--T 1e3] [--n 10]
      add --plot to refit and plot from saved data without simulating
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


T = float(arg('--T', 1e3))
n_real = int(arg('--n', 10))
plot_only = '--plot' in sys.argv
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

noise_floor = 0.02                    # tiny temporal frequency noise, for convergence
sigmas = [0.03, 0.05, 0.07, 0.09, 0.11, 0.13, 0.16, 0.2]
grads = [0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5]
etas = [-0.9, -0.75, -0.6, -0.44, -0.3, -0.15, 0.0, 0.15]
axes_def = [(r'$\sigma$', sigmas), (r'$g$', grads), (r'$\eta$', etas)]

tag = f'T={int(T)}_n={n_real}'
data_file = f'Sims/fit_stage1_{tag}.npz'
fig_file = f'Figures/fit_stage1_{tag}'


def run(args):
    # T and n_real are passed in: the worker processes do not see the command-line options
    (sg, g, eta), T, n_real = args
    return fdm.simulate('freq_noise', sg, noise_floor, n=n_real, T=T, snapshots=(T / 2,),
                        eta=eta, grad=g).astype(np.float32)        # (snapshot, realisation, L)


def run_all():
    js = list(product(sigmas, grads, etas))
    saved = {}
    if os.path.exists(data_file):
        f = np.load(data_file)
        saved = {tuple(map(float, k)): p for k, p in zip(f['jobs'], f['profiles'])}
    todo = [j for j in js if j not in saved]
    print(f'{len(js) - len(todo)} grid points reused, {len(todo)} to simulate')

    def save():
        keys = list(saved)
        os.makedirs('Sims', exist_ok=True)
        np.savez_compressed(data_file, jobs=np.array(keys), profiles=np.array([saved[k] for k in keys]))

    if todo and not plot_only:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            for i, p in enumerate(pool.map(run, [(j, T, n_real) for j in todo])):
                saved[todo[i]] = p
                if (i + 1) % 100 == 0:
                    save()
                    print(f'{i + 1}/{len(todo)}', flush=True)
        save()
    return js, np.array([saved[j] for j in js])


def report(js, amps, data_k, struct, data_S, data_err):
    shape = (len(sigmas), len(grads), len(etas))
    out = {}
    scores = [('structure', 'structure function S(r)',
               fdm.structure_error(struct[:, -1].mean(1), data_S, data_err),
               fdm.structure_error(struct[:, 0].mean(1), data_S, data_err))]
    scores += [(name, f'{name} error of the raw |theta_k|',
                err(amps[:, -1].mean(1), data_k), err(amps[:, 0].mean(1), data_k))
               for name, err in [('log', fdm.log_error), ('square', fdm.square_error)]]
    for name, label, S, S5 in scores:
        S, S5 = S.reshape(shape), S5.reshape(shape)
        order = np.argsort(S.ravel())[:8]
        print(f'\n== {label}: best grid points')
        print('   sigma     g    eta      error   (error at T/2)')
        for o in order:
            sg, g, eta = js[o]
            print(f'  {sg:6.2f} {g:5.2f} {eta:6.2f} {S.ravel()[o]:10.4g}   {S5.ravel()[o]:10.4g}')
        out[name] = S
    return out


def plot(js, profiles, struct, scores, data_S, data_err):
    import matplotlib.pyplot as plt
    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    dx = 0.66
    S = scores['structure']
    best = np.unravel_index(np.argmin(S), S.shape)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), constrained_layout=True)

    # error maps: each pair of parameters, the third at its best value
    for ax, (a, b) in zip(axes[0], [(1, 0), (2, 0), (2, 1)]):
        c = 3 - a - b
        M = np.take(S, best[c], axis=c)                 # axes: (min(a,b), max(a,b)) = (b, a)
        im = ax.imshow(np.log10(M), origin='lower', cmap='inferno_r', aspect='auto')
        ax.set_xticks(range(len(axes_def[a][1])), [f'{v:g}' for v in axes_def[a][1]])
        ax.set_yticks(range(len(axes_def[b][1])), [f'{v:g}' for v in axes_def[b][1]])
        ax.set(xlabel=axes_def[a][0], ylabel=axes_def[b][0],
               title=f'{axes_def[c][0]} = {axes_def[c][1][best[c]]:g}')
        ax.plot(best[a], best[b], 'c*', ms=13)
        fig.colorbar(im, ax=ax, label=r'$\log_{10}$ error of $\log S(r)$', shrink=0.8)

    ib = np.ravel_multi_index(best, S.shape)
    sg, g, eta = js[ib]
    ax = axes[1, 0]
    r = fdm.r_values * dx
    ax.fill_between(r, data_S * np.exp(-data_err), data_S * np.exp(data_err), color='0.8')
    ax.plot(r, data_S, 'k', lw=2, label='data')
    ax.plot(r, struct[ib, -1].mean(0), 'C1',
            label=rf'best fit: $\sigma$={sg:g}, $g$={g:g}, $\eta$={eta:g}')
    if (0.09, 1.3, -0.44) in js:
        ax.plot(r, struct[js.index((0.09, 1.3, -0.44)), -1].mean(0), 'C0--',
                label=r'paper: $\sigma$=0.09, $g$=1.3, $\eta$=-0.44')
    ax.plot(r, data_S[0] * (r / r[0]) ** 2, ':', color='0.5', label=r'$\propto r^2$ (straight slope)')
    ax.plot(r, data_S[0] * (r / r[0]), '-.', color='0.5', label=r'$\propto r$ (random walk)')
    ax.set(xscale='log', yscale='log', xlabel=r'$r$ / mm',
           ylabel=r'$S(r)=\langle[\theta(x+r)-\theta(x)]^2\rangle$', title='structure function')
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    for th in fdm.segment_phases():
        ax.plot(np.arange(len(th)) * dx, th - th[0], lw=1)
    ax.set(xlabel=r'$x$ / mm', ylabel=r'$\theta - \theta(0)$', title='data: the 9 segments')
    ax = axes[1, 2]
    for th in profiles[ib, -1]:
        ax.plot(np.arange(len(th)) * dx, th - th[0], lw=1)
    ax.set(xlabel=r'$x$ / mm', title=f'best fit: {n_real} realisations')
    ax.sharey(axes[1, 1])

    fig.savefig(fig_file + '.png', dpi=150)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.{png,pdf}')


if __name__ == '__main__':
    k, data_k, data_std = fdm.data_spectrum(detrend=False)
    js, profiles = run_all()
    amps = fdm.spectra(profiles, detrend=False)
    struct = fdm.structure(profiles)
    data_S, data_err = fdm.data_structure()
    scores = report(js, amps, data_k, struct, data_S, data_err)
    plot(js, profiles, struct, scores, data_S, data_err)
