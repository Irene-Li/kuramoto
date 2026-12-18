"""Summary of the stage-2 scans (scripts/fit_stage2_components.py).

Reads every saved scan Sims/fit_stage2_g=..._eta=..._T=..._n=....npz for the
given T and n and

  - prints, for each (g, eta) and model, the best (sigma, extra) on the
    structure function S(r), with the error on S(r) and the error on the
    flatness F(r) = <dtheta^4> / <dtheta^2>^2 (same form of score, 7 distances
    up to 13 mm; the flatness is not used to choose the parameters);
  - plots the heatmaps of the S(r) error of every scan (one row per (g, eta));
  - with more than one g or eta, plots the best error of each model on the
    (g, eta) plane.

Run (from any folder):
      python scripts/stage2_summary.py [--T 5e3] [--n 50] [--g 1.3]
      (--g restricts the heatmap figure to one g; the map uses every scan)
"""
import glob
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


T = float(arg('--T', 5e3))
n_real = int(arg('--n', 50))
only_g = arg('--g', None)
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

order = ['sigma', 'freq_noise', 'bond_quenched', 'bond_redraw']
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds', 'bond_redraw': r'+ bonds re-drawn every $dt$'}
extra_label = {'freq_noise': r'$\sigma_d$', 'bond_quenched': r'$\sigma_\epsilon$',
               'bond_redraw': r'$\sigma_\epsilon$'}
flat_r = np.array([1, 2, 3, 5, 8, 12, 20])      # sites


def flatness(profiles):
    """Flatness of theta(x + r) - theta(x), pooled over the profiles (list or array)."""
    out = []
    for k in flat_r:
        d = (np.concatenate([p[k:] - p[:-k] for p in profiles]) if isinstance(profiles, list)
             else (profiles[..., k:] - profiles[..., :-k]).ravel())
        out.append(np.mean(d ** 4) / np.mean(d ** 2) ** 2)
    return np.array(out)


def data_flatness(n_boot=2000, seed=0):
    segs = [np.asarray(s, float) for s in fdm.segment_phases()]
    rng = np.random.default_rng(seed)
    boot = [np.log(flatness([segs[i] for i in rng.integers(0, len(segs), len(segs))]))
            for _ in range(n_boot)]
    return flatness(segs), np.std(boot, axis=0)


def flatness_error(profiles, data_F, data_F_err):
    return float(np.sum(((np.log(flatness(profiles)) - np.log(data_F)) / data_F_err) ** 2))


def load_scans():
    scans = {}
    for fn in sorted(glob.glob(f'Sims/fit_stage2_g=*_eta=*_T={int(T)}_n={n_real}.npz')):
        g, eta = map(float, re.search(r'g=([-\d.]+)_eta=([-\d.]+)_T', fn).groups())
        scans[(g, eta)] = np.load(fn)
    return scans


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    data_F, data_F_err = data_flatness()
    scans = load_scans()
    table = {}                      # (g, eta, model) -> rows (sigma, extra, error on S)
    best = {}                       # (g, eta, model) -> (sigma, extra, S error, F error)
    print(f'{"g":>5s} {"eta":>6s} {"model":>14s} {"sigma":>6s} {"extra":>6s} {"S(r) error":>10s} '
          f'{"F(r) error":>10s} {"points":>6s}')
    for (g, eta), f in scans.items():
        for m in order:
            idx = np.where(f['names'] == m)[0]
            rows = []
            for i in idx:
                p = f['profiles'][i, -1].astype(float)
                if np.isfinite(p).all():
                    rows.append((f['sigmas'][i], f['extras'][i],
                                 float(fdm.structure_error(fdm.structure(p).mean(0), data_S, data_err)), i))
            if not rows:
                continue
            rows = np.array(rows)
            table[(g, eta, m)] = rows
            b = rows[np.argmin(rows[:, 2])]
            eF = flatness_error(f['profiles'][int(b[3]), -1].astype(float), data_F, data_F_err)
            best[(g, eta, m)] = (b[0], b[1], b[2], eF)
            print(f'{g:5g} {eta:6g} {m:>14s} {b[0]:6.3g} {b[1]:6.3g} {b[2]:10.1f} {eF:10.1f} {len(rows):6d}')

    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')

    # ---- heatmaps of the S(r) error of every scan
    keys = [k for k in scans if only_g is None or k[0] == float(only_g)]
    cols = [m for m in order[1:] if any((g, eta, m) in table for g, eta in keys)]
    allerr = np.concatenate([table[(g, eta, m)][:, 2] for g, eta in keys for m in cols if (g, eta, m) in table])
    vmin, vmax = np.log10(allerr.min()), np.log10(min(allerr.max(), 3e3))
    fig, axes = plt.subplots(len(keys), len(cols), figsize=(5.2 * len(cols) + 1, 4.2 * len(keys)),
                             constrained_layout=True, squeeze=False)
    for i, (g, eta) in enumerate(keys):
        for j, m in enumerate(cols):
            ax = axes[i, j]
            if (g, eta, m) not in table:
                ax.axis('off')
                continue
            rows = table[(g, eta, m)]
            sig, ext = np.unique(rows[:, 0]), np.unique(rows[:, 1])
            M = np.full((len(sig), len(ext)), np.nan)
            M[np.searchsorted(sig, rows[:, 0]), np.searchsorted(ext, rows[:, 1])] = np.log10(rows[:, 2])
            cmap = plt.get_cmap('inferno_r').copy()
            cmap.set_bad('0.85')                      # grid points that were not simulated
            im = ax.imshow(M, origin='lower', cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax)
            ax.set_xticks(range(len(ext)), [f'{e:g}' for e in ext], rotation=45, fontsize=9)
            ax.set_yticks(range(len(sig)), [f'{s:g}' for s in sig], fontsize=9)
            b = best[(g, eta, m)]
            ax.plot(np.searchsorted(ext, b[1]), np.searchsorted(sig, b[0]), 'c*', ms=14, mec='k')
            ax.set(xlabel=extra_label[m], ylabel=r'$\sigma$',
                   title=f'{titles[m]}\n$g={g:g}$, $\\eta={eta:g}$: best {b[2]:.0f}')
    fig.colorbar(im, ax=axes, label=r'$\log_{10}$ error of $\log S(r)$', shrink=0.6)
    name = f'Figures/stage2_heatmaps_T={int(T)}_n={n_real}' + (f'_g={float(only_g):g}' if only_g else '')
    fig.savefig(name + '.png', dpi=130)
    print('saved', name + '.png')

    # ---- best error of each model on the (g, eta) plane
    gs, etas = sorted({k[0] for k in scans}), sorted({k[1] for k in scans})
    if len(scans) > 1:
        cols = [m for m in order[1:3] if any(k[2] == m for k in best)]
        fig, axes = plt.subplots(2, len(cols), figsize=(6 * len(cols) + 1, 9), constrained_layout=True,
                                 squeeze=False)
        for j, m in enumerate(cols):
            for i, (c, lab) in enumerate([(2, r'error on $S(r)$'), (None, r'error on $S(r)$ + flatness')]):
                M = np.full((len(gs), len(etas)), np.nan)
                for (g, eta, mm), b in best.items():
                    if mm == m:
                        M[gs.index(g), etas.index(eta)] = b[2] if c else b[2] + b[3]
                ax = axes[i, j]
                im = ax.imshow(np.log10(M), origin='lower', cmap=cmap, aspect='auto')
                for a in range(len(gs)):
                    for bb in range(len(etas)):
                        if np.isfinite(M[a, bb]):
                            ax.text(bb, a, f'{M[a, bb]:.0f}', ha='center', va='center', color='c', fontsize=11)
                ax.set_xticks(range(len(etas)), [f'{e:g}' for e in etas])
                ax.set_yticks(range(len(gs)), [f'{g:g}' for g in gs])
                ax.set(xlabel=r'$\eta$', ylabel=r'$g$', title=f'{titles[m]}\nbest {lab}')
                fig.colorbar(im, ax=ax, label=r'$\log_{10}$ error')
        name = f'Figures/stage2_g_eta_map_T={int(T)}_n={n_real}.png'
        fig.savefig(name, dpi=130)
        print('saved', name)
