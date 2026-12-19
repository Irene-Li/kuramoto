"""Stage 2 of the two-stage fit: add one extra disorder component.

The boundary gradient g and the asymmetry eta are fixed (--g, --eta; default
the paper values g = 1.3, eta = -0.44). For each extra component,
(sigma, extra parameter) is scanned and scored on the structure function S(r)
of the phase profile (see fit_disorder_models.py). The scan starts from a
coarse 3 x 3 window of the candidate values below and grows by one row or
column towards the minimum until the minimum is inside the window (or the
candidate values run out). With --refine, the grid is then subdivided once
around each minimum (midpoints to the neighbouring values, 5 x 5 points), and
neighbours on that finer grid are added until the minimum is not on its edge
(--fill 1.5: until every point within a factor 1.5 of the minimum has them, since with
50 realisations points that close cannot be ranked):

    'sigma'          quenched frequencies only
    'freq_noise'     + spatio-temporal white noise in frequencies (sigma_d)
    'bond_quenched'  + quenched Gamma bond strengths, mean 1, std sigma_eps
    'bond_redraw'    + Gamma bond strengths re-drawn at every Euler step

Run (from any folder):
      python scripts/fit_stage2_components.py [--T 5e3] [--n 50] [--g 1.3] [--eta -0.44] [--refine]
          [--models freq_noise,bond_quenched] [--fill 1.5]
      add --plot to refit and plot from saved data without simulating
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
plot_only = '--plot' in sys.argv
refine = '--refine' in sys.argv
fill = float(arg('--fill', 1.0))       # with --refine: also complete the neighbours of points this close to the best
only_models = arg('--models', None)      # e.g. --models freq_noise,bond_quenched
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

sigmas = [0.03, 0.05, 0.08, 0.11, 0.14, 0.18, 0.23, 0.3]      # candidate values
start_sigma = (2, 4)                                         # first window: 0.08 ... 0.14
models = {      # label, candidate values of the extra parameter, first window (indices)
    'sigma':         (None, [0.0], (0, 0)),
    'freq_noise':    (r'$\sigma_d$', [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85, 1.0], (2, 4)),
    'bond_quenched': (r'$\sigma_\epsilon$', [0.2, 0.4, 0.55, 0.7, 0.85, 1.0, 1.3, 1.6], (2, 4)),
    'bond_redraw':   (r'$\sigma_\epsilon$', [0.5, 1.0, 2.0], (0, 2)),    # dt * eps_b > 1 beyond 2
}
if only_models:
    models = {m: models[m] for m in only_models.split(',')}
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds', 'bond_redraw': r'+ bonds re-drawn every $dt$'}
tag = f'g={grad:g}_eta={eta:g}_T={int(T)}_n={n_real}'
data_file = f'Sims/fit_stage2_{tag}.npz'
fig_file = f'Figures/fit_stage2_{tag}'


def run(args):
    # everything is passed in: the worker processes do not see the command-line options
    (name, sg, ex), T, n_real, eta, grad = args
    return fdm.simulate(name, sg, ex, n=n_real, T=T, snapshots=(T / 2,),
                        eta=eta, grad=grad).astype(np.float32)     # (snapshot, realisation, L)


def score(p, data_S, data_err, snapshot=-1):
    with np.errstate(all='ignore'):
        e = float(fdm.structure_error(fdm.structure(p[snapshot]).mean(0), data_S, data_err))
    return e if np.isfinite(e) else np.inf


def run_all(data_S, data_err):
    saved = {}
    if os.path.exists(data_file):
        f = np.load(data_file)
        saved = {(str(m), float(s), float(e)): p for m, s, e, p in
                 zip(f['names'], f['sigmas'], f['extras'], f['profiles'])}
    # the one-parameter model is cheap and its error has more than one minimum in sigma (at eta = 0
    # the window grew away from the lower one): start it from every candidate sigma
    win = {m: [[0, len(sigmas) - 1] if m == 'sigma' else list(start_sigma), list(w)]
           for m, (_, _, w) in models.items()}

    def window(m):
        (s0, s1), (e0, e1) = win[m]
        return [(m, sg, ex) for sg in sigmas[s0:s1 + 1] for ex in models[m][1][e0:e1 + 1]]

    def around(values, v):
        # v, its neighbours in the candidate values, and the midpoints between them
        i = values.index(v)
        nb = values[max(i - 1, 0):i + 2]
        return sorted(set(nb) | {round((a + b) / 2, 4) for a, b in zip(nb[:-1], nb[1:])})

    def best_of(js):
        return js[int(np.argmin([score(saved[j], data_S, data_err) for j in js]))]

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        def simulate(todo, what):
            if todo and plot_only:
                raise SystemExit('missing grid points: run without --plot')
            print(f'{what}: {len(todo)} points to simulate', flush=True)
            for j, p in zip(todo, pool.map(run, [(j, T, n_real, eta, grad) for j in todo])):
                saved[j] = p
            if todo:
                keys = list(saved)
                os.makedirs('Sims', exist_ok=True)
                np.savez_compressed(data_file, profiles=np.array([saved[k] for k in keys]),
                                    names=[k[0] for k in keys], sigmas=[k[1] for k in keys],
                                    extras=[k[2] for k in keys])

        for rnd in range(20):
            simulate([j for m in models for j in window(m) if j not in saved], f'round {rnd}')
            grew = False
            for m in models:        # grow each window towards its minimum
                _, sg, ex = best_of(window(m))
                for w, values, v in [(win[m][0], sigmas, sg), (win[m][1], models[m][1], ex)]:
                    i = values.index(v)
                    if i == w[0] and i > 0:
                        w[0] -= 1
                        grew = True
                    if i == w[1] and i < len(values) - 1 and w[1] > w[0]:
                        w[1] += 1
                        grew = True
            if not grew:
                break
        js = [j for m in models for j in window(m)]
        if refine:
            fine = []
            for m in models:
                _, sg, ex = best_of(window(m))
                fine += [(m, a, b) for a in around(sigmas, sg) for b in around(models[m][1], ex)]
            simulate([j for j in fine if j not in saved], 'refinement')
            js += [j for j in fine if j not in js]

            # the minimum of the refined grid can lie on its edge: add its neighbours on the fine
            # grid (the candidate values and their midpoints) until the minimum has them all
            def nearby(values, v):
                lat = sorted(set(values) | {round((a + b) / 2, 4) for a, b in zip(values[:-1], values[1:])})
                i = min(range(len(lat)), key=lambda k: abs(lat[k] - v))
                return lat[max(i - 1, 0):i + 2]

            for rnd in range(10):
                more = []
                for m in models:
                    jm = [j for j in js if j[0] == m]
                    e = [score(saved[j], data_S, data_err) for j in jm]
                    for (_, sg, ex), ej in zip(jm, e):
                        if ej <= fill * min(e) and np.isfinite(ej):       # fill = 1: the minimum only
                            more += [(m, a, b) for a in nearby(sigmas, sg) for b in nearby(models[m][1], ex)]
                more = [j for j in dict.fromkeys(more) if j not in js]
                if not more:
                    break
                simulate([j for j in more if j not in saved], f're-centring {rnd}')
                js += more
    return js, np.array([saved[j] for j in js])


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    js, profiles = run_all(data_S, data_err)
    with np.errstate(all='ignore'):
        struct = fdm.structure(profiles)                  # (job, snapshot, realisation, r)
    err = np.array([score(p, data_S, data_err) for p in profiles])
    err_half = np.array([score(p, data_S, data_err, 0) for p in profiles])
    names = np.array([j[0] for j in js])
    r = fdm.r_values

    best = {}
    print(f'\nfixed g = {grad}, eta = {eta};  T = {T:g}, {n_real} realisations per point')
    print(f'{"model":>14s} {"sigma":>6s} {"extra":>6s} {"error":>8s} {"(T/2)":>8s}   model/data at r = '
          + ', '.join(f'{x * 0.66:.1f}' for x in r[[0, 4, 9, 14, 19]]) + ' mm')
    for m in models:
        idx = np.where(names == m)[0]
        b = idx[np.argmin(err[idx])]
        best[m] = b
        ratio = struct[b, -1].mean(0) / data_S
        sg_m, ex_m = [sorted({js[i][c] for i in idx}) for c in (1, 2)]
        edge = [n for n, c in [('sigma', js[b][1] in (sg_m[0], sg_m[-1])),
                               ('extra', len(ex_m) > 1 and js[b][2] in (ex_m[0], ex_m[-1]))] if c]
        print(f'{m:>14s} {js[b][1]:6.2f} {js[b][2]:6.2f} {err[b]:8.1f} {err_half[b]:8.1f}   '
              + '  '.join(f'{x:.2f}' for x in ratio[[0, 4, 9, 14, 19]])
              + (f'   [minimum on the edge of the scan in: {", ".join(edge)}]' if edge else ''))

    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    dx = 0.66
    colors = dict(zip(models, plt.cm.tab10.colors))
    fig = plt.figure(figsize=(16, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    ax = fig.add_subplot(gs[0, :3])
    ax2 = fig.add_subplot(gs[0, 3:])
    ax.fill_between(r * dx, data_S * np.exp(-data_err), data_S * np.exp(data_err), color='0.8')
    ax.plot(r * dx, data_S, 'k', lw=2, label='data')
    ax2.fill_between(r * dx, np.exp(-2 * data_err), np.exp(2 * data_err), color='0.85',
                     label=r'data $\pm 2$ s.e.')
    ax2.axhline(1, color='k', lw=1)
    for m, b in best.items():
        lab = f'{titles[m]}: $\\sigma$={js[b][1]:g}' + ('' if m == 'sigma' else f', {models[m][0]}={js[b][2]:g}')
        ax.plot(r * dx, struct[b, -1].mean(0), color=colors[m], label=lab)
        ax2.plot(r * dx, struct[b, -1].mean(0) / data_S, color=colors[m], label=f'error {err[b]:.0f}')
    ax.set(xscale='log', yscale='log', xlabel=r'$r$ / mm',
           ylabel=r'$S(r)=\langle[\theta(x+r)-\theta(x)]^2\rangle$',
           title=rf'best fit of each model ($g$={grad:g}, $\eta$={eta:g} fixed)')
    ax.legend(fontsize=9)
    ax2.set(xscale='log', yscale='log', xlabel=r'$r$ / mm', ylabel='model / data', title='ratio to the data')
    ax2.legend(fontsize=9)

    for i, m in enumerate([m for m in models if m != 'sigma']):
        ax = fig.add_subplot(gs[1, 2 * i:2 * i + 2])
        idx = np.where(names == m)[0]
        x, y = np.array([js[i][2] for i in idx]), np.array([js[i][1] for i in idx])
        im = ax.scatter(x, y, c=np.log10(err[idx]), cmap='inferno_r', s=260, marker='s')
        ax.plot(js[best[m]][2], js[best[m]][1], 'c*', ms=13)
        ax.margins(0.12)
        ax.set(xlabel=models[m][0], ylabel=r'$\sigma$', title=titles[m])
        fig.colorbar(im, ax=ax, label=r'$\log_{10}$ error of $\log S(r)$', shrink=0.8)
    fig.savefig(fig_file + '.png', dpi=150)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.{png,pdf}')
