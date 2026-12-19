"""More realisations at the grid points around each minimum of a stage-2 scan.

The scan of scripts/fit_stage2_components.py scores every grid point on --n (50)
realisations, and its best point is the lowest of many noisy scores. Here, for
each model, the points around the minimum (error within a factor --within of
the best, and the neighbours of the best on the fine grid) get --more (50)
further realisations with new quenched draws and noise (quenched_draws(seed0=2),
noise seed 200; the scan uses 0 and 0, the fresh check 1 and 100...). Each point
is then scored on the scan realisations, on the new ones, and on all together.

--all gives the further realisations to every scanned point of the two-parameter
models, not only to those around the minimum.

With --step_d and/or --step_e, sigma_d and/or sigma_epsilon are also sampled at
that spacing between the grid neighbours of the best point (best on all
realisations), at the best sigma and its neighbours; with --step_s, sigma is
sampled at that spacing between the grid neighbours of the best sigma too. These points are not in
the scan, so they get the scan's --n realisations too (same draws and seeds as
the scan: the result is what the scan would have given).

The new profiles are kept in Sims/fit_stage2_more_<tag>.npz (and ..._base_... for
the scan-like realisations of the added points) and reused.

--grid also draws every point of the scan (Figures/fit_stage2_grid_<tag>.png): the error on
all realisations where a point has the further ones, on the scan's otherwise.
The same values are drawn as contours on evenly spaced axes (Figures/fit_stage2_contour_<tag>.png),
interpolated linearly in log error between the simulated points, one figure per model. The star marks
the lowest point, or the point given with --adopt.

The scores are kept in Sims/fit_stage2_scores_<tag>.npz and reused.

Run (from any folder):
      python scripts/fit_stage2_more_samples.py [--eta -0.44] [--g 1.3] [--T 5e3] [--n 50]
             [--more 50] [--within 3] [--step_d 0.0125] [--step_e 0.025] [--step_s 0.005] [--all] [--grid]
             [--adopt freq_noise:0.11:0.525,bond_quenched:0.11:0.7]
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
n_more = int(arg('--more', 50))
within = float(arg('--within', 3))
steps = {'freq_noise': float(arg('--step_d', 0)), 'bond_quenched': float(arg('--step_e', 0))}
whole_grid = '--grid' in sys.argv
every = '--all' in sys.argv
step_s = float(arg('--step_s', 0))
adopt = {m: (m, round(float(a), 4), round(float(b), 4)) for m, a, b in
         (f.split(':') for f in arg('--adopt', '').split(',') if f)}
# fit_disorder_models reads its own options from argv: hide ours while it is imported, then put
# them back, because the worker processes read this script's options from argv again
argv, sys.argv = sys.argv, sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402
sys.argv = argv

model_names = ['sigma', 'freq_noise', 'bond_quenched']
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds'}
extra_label = {'freq_noise': r'$\sigma_d$', 'bond_quenched': r'$\sigma_\epsilon$'}
tag = f'g={grad:g}_eta={eta:g}_T={int(T)}_n={n_real}'
scan_file = f'Sims/fit_stage2_{tag}.npz'
more_file = f'Sims/fit_stage2_more_{tag}+{n_more}.npz'
base_file = f'Sims/fit_stage2_more_base_{tag}.npz'
score_file = f'Sims/fit_stage2_scores_{tag}+{n_more}.npz'


def run(job):
    name, sg, ex, kind = job
    if kind == 'base':                         # as in the scan (scripts/fit_stage2_components.py)
        return fdm.simulate(name, sg, ex, n=n_real, T=T, snapshots=(), eta=eta, grad=grad)[-1].astype(np.float32)
    return fdm.simulate(name, sg, ex, n=n_more, T=T, snapshots=(), seed=200,
                        z=fdm.quenched_draws(n_more, seed0=2), eta=eta, grad=grad)[-1].astype(np.float32)


def load(fn):
    if not os.path.exists(fn):
        return {}
    g = np.load(fn)
    return {(str(m), round(float(s), 4), round(float(e), 4)): p
            for m, s, e, p in zip(g['names'], g['sigmas'], g['extras'], g['profiles'])}


def save(fn, d):
    keys = list(d)
    np.savez_compressed(fn, profiles=np.array([d[k] for k in keys]), names=[k[0] for k in keys],
                        sigmas=[k[1] for k in keys], extras=[k[2] for k in keys])


def simulate_missing(points, more, base, scan):
    todo = [j + ('more',) for j in points if j not in more] + \
           [j + ('base',) for j in points if j not in scan and j not in base]
    print(f'{len(points)} points, {len(todo)} sets of realisations to simulate', flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            for j, p in zip(todo, pool.map(run, todo)):
                (more if j[3] == 'more' else base)[j[:3]] = p
        save(more_file, more)
        if base:
            save(base_file, base)


def error(S, data_S, data_err):
    with np.errstate(all='ignore'):
        e = float(fdm.structure_error(S, data_S, data_err))
    return e if np.isfinite(e) else np.inf


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    f = np.load(scan_file)
    scan = {(str(m), round(float(s), 4), round(float(e), 4)): p[-1].astype(float)
            for m, s, e, p in zip(f['names'], f['sigmas'], f['extras'], f['profiles']) if m in model_names}
    with np.errstate(all='ignore'):
        S_scan = {j: fdm.structure(p) for j, p in scan.items()}          # (realisation, r)
    e_scan = {j: error(S.mean(0), data_S, data_err) for j, S in S_scan.items()}

    chosen = []
    for m in model_names:
        js = [j for j in scan if j[0] == m]
        best = min(js, key=e_scan.get)
        sgs, exs = sorted({j[1] for j in js}), sorted({j[2] for j in js})
        near = lambda values, v: values[max(values.index(v) - 1, 0):values.index(v) + 2]     # noqa: E731
        block = {(m, a, b) for a in near(sgs, best[1]) for b in near(exs, best[2])}
        chosen += [j for j in js if e_scan[j] <= within * e_scan[best] or j in block
                   or (every and m in extra_label)]

    more, base = load(more_file), load(base_file)
    simulate_missing(chosen, more, base, scan)

    cached = {}
    if os.path.exists(score_file):
        g = np.load(score_file)
        cached = {(str(m), round(float(a), 4), round(float(b), 4)): tuple(v)
                  for m, a, b, v in zip(g['names'], g['sigmas'], g['extras'], g['scores'])}

    def scores(j, rng):
        if j in cached:
            return cached[j]
        with np.errstate(all='ignore'):
            S_base = S_scan[j] if j in S_scan else fdm.structure(base[j].astype(float))
            S_more = fdm.structure(more[j].astype(float))
        S_all = np.concatenate([S_base, S_more])
        idx = rng.integers(0, len(S_all), (2000, len(S_all)))
        b = np.array([error(S_all[i].mean(0), data_S, data_err) for i in idx])
        return (error(S_base.mean(0), data_S, data_err), error(S_more.mean(0), data_S, data_err),
                error(S_all.mean(0), data_S, data_err), b.mean(), b.std())

    rng = np.random.default_rng(1)
    res = {j: scores(j, rng) for j in chosen}   # point -> error scan, new, all; bootstrap mean, s.d.

    fine = []                                   # finer steps of the second parameter around the best point
    for m in model_names:
        if m not in extra_label or not (steps.get(m) or step_s):
            continue
        js = [j for j in chosen if j[0] == m]
        best = min(js, key=lambda j: res[j][2])
        sgs, exs = sorted({j[1] for j in scan if j[0] == m}), sorted({j[2] for j in scan if j[0] == m})
        near = lambda values, v: values[max(values.index(v) - 1, 0):values.index(v) + 2]     # noqa: E731
        between = lambda values, v, step: ([round(float(u), 4) for u in                      # noqa: E731
                                            np.arange(near(values, v)[0], near(values, v)[-1] + step / 2, step)]
                                           if step else near(values, v))
        fine += [(m, a, b) for a in between(sgs, best[1], step_s) for b in between(exs, best[2], steps[m])
                 if (m, a, b) not in chosen]
    if fine:
        simulate_missing(fine, more, base, scan)
        res.update({j: scores(j, rng) for j in fine})
        chosen += fine
    np.savez(score_file, names=[j[0] for j in res], sigmas=[j[1] for j in res], extras=[j[2] for j in res],
             scores=[res[j] for j in res])

    print(f'\ng = {grad:g}, eta = {eta:g}, T = {T:g}: error on S(r)')
    print(f'{"model":>14s} {"sigma":>6s} {"extra":>6s} {"scan " + str(n_real):>9s} {"new " + str(n_more):>9s} '
          f'{"all " + str(n_real + n_more):>9s}   bootstrap of all (mean +- s.d.)')
    for m in model_names:
        js = sorted([j for j in chosen if j[0] == m], key=lambda j: res[j][2])
        best_scan = min([j for j in js if j in scan], key=lambda j: res[j][0])
        for j in js:
            mark = ('  <- best on all' if j == js[0] else '') + ('  <- best on the scan' if j == best_scan else '')
            print(f'{m:>14s} {j[1]:6g} {j[2]:6g} {res[j][0]:9.1f} {res[j][1]:9.1f} {res[j][2]:9.1f}   '
                  f'{res[j][3]:6.1f} +- {res[j][4]:5.1f}{mark}')
        print()

    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    two = [m for m in model_names if m in extra_label]
    n_col = max(len({j[2] for j in chosen if j[0] == m}) for m in two)
    fig, axes = plt.subplots(2, len(two), figsize=(max(6.2, 1.05 * n_col + 2) * len(two), 9.5),
                             constrained_layout=True, squeeze=False)
    for (ax_line, ax), m in zip(axes.T, two):
        js = [j for j in chosen if j[0] == m]
        sgs, exs = sorted({j[1] for j in js}), sorted({j[2] for j in js})
        b = min(js, key=lambda j: res[j][2])
        rows = [s for s in sgs if sum(j[1] == s for j in js) > 3] or sgs
        for s, c in zip(rows, plt.cm.viridis(np.linspace(0.05, 0.85, len(rows)))):
            pts = sorted([j for j in js if j[1] == s], key=lambda j: j[2])
            ax_line.errorbar([j[2] for j in pts], [res[j][2] for j in pts], yerr=[res[j][4] for j in pts],
                             marker='o', ms=5, lw=1.5, capsize=2, color=c, label=rf'$\sigma$ = {s:g}')
        ax_line.plot(b[2], res[b][2], marker='*', color='c', ms=16, mec='k', mew=0.6, zorder=5)
        ax_line.set(yscale='log', xlabel=extra_label[m], ylabel=r'error on $S(r)$', title=titles[m])
        ax_line.legend(fontsize=10, frameon=False)
        grid = np.full((len(sgs), len(exs)), np.nan)
        for j in js:
            grid[sgs.index(j[1]), exs.index(j[2])] = res[j][2]
        im = ax.imshow(np.log10(grid), origin='lower', cmap='inferno_r', aspect='auto')
        lo, hi = np.nanmin(np.log10(grid)), np.nanmax(np.log10(grid))
        for j in js:
            dark = (np.log10(res[j][2]) - lo) > 0.55 * (hi - lo)
            ax.text(exs.index(j[2]), sgs.index(j[1]), f'{res[j][2]:.0f}\n({res[j][0]:.0f}, {res[j][1]:.0f})',
                    ha='center', va='center', fontsize=8, color='white' if dark else 'black')
        ax.plot(exs.index(b[2]), sgs.index(b[1]) + 0.36, marker='*', color='c', ms=13, mec='k', mew=0.6)
        ax.set(xticks=range(len(exs)), yticks=range(len(sgs)), yticklabels=[f'{s:g}' for s in sgs],
               xlabel=extra_label[m], ylabel=r'$\sigma$')
        ax.set_xticklabels([f'{e:g}' for e in exs], rotation=45 if len(exs) > 6 else 0)
        fig.colorbar(im, ax=ax, shrink=0.8, label=r'$\log_{10}$ error on $S(r)$')
    fig.suptitle(rf'error on $S(r)$ on {n_real + n_more} realisations (scan {n_real}, new {n_more}) '
                 rf'around each minimum: $\eta$ = {eta:g}, $g$ = {grad:g}' + '\n'
                 r'top: all realisations, $\pm$ bootstrap s.d.; bottom: all (scan, new)', fontsize=13)
    fig_file = f'Figures/fit_stage2_more_{tag}+{n_more}' + ('_fine' if fine else '')
    fig.savefig(fig_file + '.png', dpi=150)
    print('saved', fig_file + '.png')

    if whole_grid:                              # every point of the scan, and the added ones
        from matplotlib.patches import Rectangle
        n_col = max(len({j[2] for j in list(scan) + chosen if j[0] == m}) for m in two)
        fig, axes = plt.subplots(1, len(two), figsize=(max(6.2, 0.95 * n_col + 2) * len(two), 5.6),
                                 constrained_layout=True, squeeze=False)
        for ax, m in zip(axes[0], two):
            js = sorted({j for j in list(scan) + chosen if j[0] == m})
            value = {j: res[j][2] if j in res else e_scan[j] for j in js}
            sgs, exs = sorted({j[1] for j in js}), sorted({j[2] for j in js})
            grid = np.full((len(sgs), len(exs)), np.nan)
            for j in js:
                grid[sgs.index(j[1]), exs.index(j[2])] = value[j]
            im = ax.imshow(np.log10(grid), origin='lower', cmap='inferno_r', aspect='auto')
            lo, hi = np.nanmin(np.log10(grid)), np.nanmax(np.log10(grid))
            for j in js:
                x, y = exs.index(j[2]), sgs.index(j[1])
                dark = (np.log10(value[j]) - lo) > 0.55 * (hi - lo)
                ax.text(x, y, f'{value[j]:.0f}', ha='center', va='center', fontsize=9,
                        color='white' if dark else 'black')
                if j in res:                    # scored on all realisations
                    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, fill=False, ec='c', lw=1.2))
            b = min(js, key=value.get)
            ax.plot(exs.index(b[2]), sgs.index(b[1]) + 0.33, marker='*', color='c', ms=12, mec='k', mew=0.6)
            ax.set(xticks=range(len(exs)), yticks=range(len(sgs)), yticklabels=[f'{v:g}' for v in sgs],
                   xlabel=extra_label[m] + ' (uneven spacing)', ylabel=r'$\sigma$', title=titles[m])
            ax.set_xticklabels([f'{e:g}' for e in exs], rotation=45 if len(exs) > 6 else 0)
            fig.colorbar(im, ax=ax, shrink=0.8, label=r'$\log_{10}$ error on $S(r)$')
        fig.suptitle(rf'error on $S(r)$ over the whole scan: $\eta$ = {eta:g}, $g$ = {grad:g}.  '
                     rf'Outlined: {n_real + n_more} realisations; others: the {n_real} of the scan; blank: not simulated',
                     fontsize=13)
        fig.savefig(f'Figures/fit_stage2_grid_{tag}.png', dpi=150)
        print('saved', f'Figures/fit_stage2_grid_{tag}.png')

        from matplotlib.tri import Triangulation
        nice = np.array([10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000])
        for m in two:                           # one figure per model
            js = sorted({j for j in list(scan) + chosen if j[0] == m})
            value = {j: res[j][2] if j in res else e_scan[j] for j in js}
            x, y = np.array([j[2] for j in js]), np.array([j[1] for j in js])
            z = np.log10([value[j] for j in js])
            # triangles are found in coordinates scaled to the unit square, so that neither axis dominates
            tri = Triangulation(x, y, Triangulation((x - x.min()) / np.ptp(x), (y - y.min()) / np.ptp(y)).triangles)
            levels = nice[max(np.searchsorted(nice, 10 ** z.min(), 'right') - 1, 0):np.searchsorted(nice, 10 ** z.max()) + 1]
            fig, ax = plt.subplots(figsize=(6.6, 4.8))
            cf = ax.tricontourf(tri, z, levels=np.log10(levels), cmap='inferno_r')
            cl = ax.tricontour(tri, z, levels=np.log10(levels), colors='k', linewidths=0.4, alpha=0.5)
            ax.clabel(cl, fmt=lambda v: f'{10 ** v:.0f}', fontsize=8)
            full = np.array([j in res for j in js])
            if (~full).any():
                ax.plot(x[~full], y[~full], 'o', ms=3, mfc='w', mec='0.3', mew=0.7, label=f'{n_real} realisations')
            ax.plot(x[full], y[full], 'o', ms=2.2, color='0.2', label=f'{n_real + n_more} realisations')
            b = adopt.get(m) or min(js, key=value.get)
            ax.plot(b[2], b[1], marker='*', color='c', ms=15, mec='k', mew=0.6, ls='none',
                    label=rf'best fit: $\sigma$ = {b[1]:g}, {extra_label[m]} = {b[2]:g}')
            pad_x, pad_y = 0.02 * np.ptp(x), 0.02 * np.ptp(y)
            ax.set(xlabel=extra_label[m], ylabel=r'$\sigma$', xlim=(x.min() - pad_x, x.max() + pad_x),
                   ylim=(y.min() - pad_y, y.max() + pad_y))
            ax.legend(fontsize=9, loc='lower left', framealpha=0.9)
            cb = fig.colorbar(cf, ax=ax, label=r'error on $S(r)$')
            cb.set_ticks(np.log10(levels), labels=[f'{v:g}' for v in levels])
            fig_file = f'Figures/fit_stage2_contour_{m}_{tag}'
            fig.savefig(fig_file + '.png', dpi=200, bbox_inches='tight')
            fig.savefig(fig_file + '.pdf', bbox_inches='tight')
            print('saved', fig_file + '.png')
