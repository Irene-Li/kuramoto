"""How the S(r) score of each model's best fit depends on the number of realisations.

At the overall best fit of each model (stage 2, see HANDOFF.md), simulate
n_max fresh realisations (new quenched draws and noise, used nowhere else),
pool them with the 96 fresh realisations of scripts/stage2_kymographs_violins.py
at the same point, and score the mean S(r) of disjoint subsets of
n = 10, 50, 100, 200 realisations. For comparison, the score of the 50 scan
realisations at the same point (the ones the point was chosen on, so biased
low) is printed as well.
The spread over subsets shows how noisy a score from n realisations is; the
mean over subsets shows how the score itself shifts with n (the error of
log S is not linear in S, so a small-n mean S scores differently on average).

Run (from any folder):
      python scripts/best_fit_vs_n.py [--plot]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
plot_only = '--plot' in sys.argv
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

T, grad = 5e3, 1.3
# model: (eta, sigma, extra), the best fit of each model over the stage-2 scans
best = {
    'sigma':         (-0.15, 0.065, 0.0),
    'freq_noise':    (-0.15, 0.065, 0.5),
    'bond_quenched': (-0.44, 0.125, 0.7),
    'bond_redraw':   (-0.15, 0.065, 2.0),
}
n_max, n_chunk, seed0 = 200, 25, 3
ns = [10, 50, 100, 200]
data_file = 'Sims/best_fit_vs_n.npz'
fig_file = 'Figures/best_fit_vs_n'


def run(args):
    m, chunk = args
    eta, sg, ex = best[m]
    zo, zb = fdm.quenched_draws(n_max, seed0=seed0)
    sl = slice(chunk * n_chunk, (chunk + 1) * n_chunk)
    return fdm.simulate(m, sg, ex, n=n_chunk, T=T, snapshots=(), seed=300 + chunk,
                        z=(zo[sl], zb[sl]), eta=eta, grad=grad)[-1].astype(np.float32)


if __name__ == '__main__':
    if plot_only or os.path.exists(data_file):
        f = np.load(data_file)
        profiles = {m: f[m] for m in best}
    else:
        jobs = [(m, c) for m in best for c in range(n_max // n_chunk)]
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            out = list(pool.map(run, jobs))
        k = n_max // n_chunk
        profiles = {m: np.concatenate(out[i * k:(i + 1) * k]) for i, m in enumerate(best)}
        np.savez_compressed(data_file, **profiles)

    scan, n_check = {}, {}
    for m, (eta, sg, ex) in best.items():
        tag = f'g={grad:g}_eta={eta:g}_T={int(T)}_n=50'
        check = np.load(f'Sims/stage2_best_{tag}.npz')[f'fresh_{m}']
        n_check[m] = len(check)
        profiles[m] = np.concatenate([profiles[m], check])
        f = np.load(f'Sims/fit_stage2_{tag}.npz')
        i = np.where((f['names'] == m) & np.isclose(f['sigmas'], sg) & np.isclose(f['extras'], ex))[0]
        assert len(i) == 1, (m, i)
        scan[m] = f['profiles'][i[0], -1]                # (50, L), final snapshot

    data_S, data_err = fdm.data_structure()
    res = {}
    n_all = len(next(iter(profiles.values())))
    print(f'S(r) error of the best fit of each model, disjoint subsets of {n_all} fresh realisations '
          f'({n_max} new + {n_check["freq_noise"]} from the earlier check)')
    print(f'{"model":>14s} {"eta":>6s} {"sigma":>6s} {"extra":>6s}  '
          + '  '.join(f'{"n=" + str(n):>22s}' for n in ns))
    for m in best:
        S = fdm.structure(profiles[m])                       # (realisation, r)
        res[m] = {}
        for n in ns:
            sub = S[:n_all // n * n].reshape(n_all // n, n, -1).mean(1)
            res[m][n] = fdm.structure_error(sub, data_S, data_err)
        eta, sg, ex = best[m]
        cells = []
        for n in ns:
            e = res[m][n]
            cells.append(f'{e.mean():7.1f} ± {e.std(ddof=1):5.1f} ({len(e):2d})' if len(e) > 1
                         else f'{e[0]:7.1f}              ')
        e_scan = fdm.structure_error(fdm.structure(scan[m]).mean(0), data_S, data_err)
        print(f'{m:>14s} {eta:6.2f} {sg:6.3f} {ex:6.2f}  ' + '  '.join(f'{c:>22s}' for c in cells)
              + f'   scan (50): {e_scan:6.1f}')
        res[m]['scan'] = e_scan
    print('mean ± std over the disjoint subsets (number of subsets)')

    import matplotlib.pyplot as plt
    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    colors = dict(zip(best, plt.cm.tab10.colors))
    for ax, models in zip(axes, [['freq_noise', 'bond_quenched'], ['sigma', 'bond_redraw']]):
        for m in models:
            for j, n in enumerate(ns):
                e = res[m][n]
                ax.plot(np.full(len(e), n) * (1 + 0.04 * (m != models[0])), e, 'o', ms=4, alpha=0.5,
                        color=colors[m], label=m if j == 0 else None)
            ax.plot(ns, [res[m][n].mean() for n in ns], '-', color=colors[m])
            ax.plot(50 * (1 + 0.04 * (m != models[0])), res[m]['scan'], 'x', ms=9, mew=2,
                    color=colors[m], label=f'{m}: the 50 scan realisations' if True else None)
        ax.set(xscale='log', xticks=ns, xticklabels=ns, xlabel='realisations per score',
               ylabel='S(r) error')
        ax.legend()
    fig.suptitle('Best fit of each model scored on disjoint subsets of fresh realisations '
                 '(x: the scan realisations it was chosen on)')
    fig.savefig(fig_file + '.png', dpi=150)
    print('saved', fig_file + '.png')
