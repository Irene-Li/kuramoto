"""Heatmaps of the S(r) error over (sigma, extra parameter) at every scanned eta, for one g.

Reads the saved scans Sims/fit_stage2_g=..._eta=..._T=..._n=....npz of
scripts/fit_stage2_components.py (nothing is simulated). One column per eta,
one row per model:

    'freq_noise'     sigma against sigma_d
    'bond_quenched'  sigma against sigma_eps
    'sigma'          sigma only (a strip, with the error written in each cell)

Within a row every panel has the same axes (all values scanned at any eta), so
a parameter value is at the same place in every panel; grey cells were not
simulated. The colour scale is the same in every panel. The star is the best
fit of that model at that eta. The tick spacing is not to scale.

Run (from any folder):
      python scripts/eta_sweep_heatmaps.py [--T 5e3] [--n 50] [--g 1.3] [--note text]
      (--note is added to the title, e.g. "preliminary")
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
grad = float(arg('--g', 1.3))
note = arg('--note', '')
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402

rows_of = ['freq_noise', 'bond_quenched', 'sigma']
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds'}
extra_label = {'freq_noise': r'$\sigma_d$', 'bond_quenched': r'$\sigma_\epsilon$', 'sigma': ''}
fig_file = f'Figures/eta_sweep_heatmaps_g={grad:g}_T={int(T)}_n={n_real}'


def load_errors(data_S, data_err):
    """{(eta, model): array of rows (sigma, extra, error at T)} from every scan of this g."""
    table = {}
    for fn in glob.glob(f'Sims/fit_stage2_g={grad:g}_eta=*_T={int(T)}_n={n_real}.npz'):
        eta = float(re.search(r'eta=([-\d.]+)_T', fn).group(1))
        f = np.load(fn)
        names, sg, ex, P = f['names'], f['sigmas'], f['extras'], f['profiles']
        with np.errstate(all='ignore'):
            err = np.array([fdm.structure_error(fdm.structure(p[-1].astype(float)).mean(0), data_S, data_err)
                            for p in P])
        err[~np.isfinite(err)] = np.inf
        for m in rows_of:
            idx = np.where(names == m)[0]
            if len(idx):
                table[(eta, m)] = np.column_stack([sg[idx], ex[idx], err[idx]])
    return table


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    table = load_errors(data_S, data_err)
    etas = sorted({k[0] for k in table})
    models = [m for m in rows_of if any(k[1] == m for k in table)]
    finite = np.concatenate([t[:, 2] for t in table.values()])
    finite = finite[np.isfinite(finite)]
    vmin, vmax = np.log10(finite.min()), np.log10(min(finite.max(), 3e3))

    plt.rc('font', size=11, family='serif')
    plt.rc('mathtext', fontset='cm')
    cmap = plt.get_cmap('inferno_r').copy()
    cmap.set_bad('0.88')                                  # not simulated
    heights = [1.0 if m != 'sigma' else 0.75 for m in models]
    fig, axes = plt.subplots(len(models), len(etas), figsize=(2.15 * len(etas) + 1.6, 3.3 * sum(heights) + 0.9),
                             constrained_layout=True, squeeze=False, gridspec_kw={'height_ratios': heights})
    for i, m in enumerate(models):
        keys = [(eta, m) for eta in etas if (eta, m) in table]
        sig = np.unique(np.concatenate([table[k][:, 0] for k in keys]))
        ext = np.unique(np.concatenate([table[k][:, 1] for k in keys]))
        for j, eta in enumerate(etas):
            ax = axes[i, j]
            if (eta, m) not in table:
                ax.axis('off')
                ax.text(0.5, 0.5, 'not scanned', ha='center', va='center', transform=ax.transAxes, color='0.4')
                ax.set_title(rf'$\eta$ = {eta:g}', fontsize=11)
                continue
            t = table[(eta, m)]
            M = np.full((len(sig), len(ext)), np.nan)
            with np.errstate(divide='ignore'):
                M[np.searchsorted(sig, t[:, 0]), np.searchsorted(ext, t[:, 1])] = np.log10(t[:, 2])
            im = ax.imshow(M, origin='lower', cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax)
            b = t[np.argmin(t[:, 2])]
            if m == 'sigma':
                for s, _, e in t:
                    dark = np.log10(e) > (vmin + vmax) / 2
                    ax.text(0, np.searchsorted(sig, s), f'{e:.0f}' if np.isfinite(e) else 'inf', ha='center',
                            va='center', fontsize=8, color='w' if dark else 'k',
                            fontweight='bold' if s == b[0] else 'normal')
                ax.set_xticks([])
                ax.set_title(rf'$\eta$ = {eta:g}: best {b[2]:.0f}' + '\n' + rf'at $\sigma$ = {b[0]:g}', fontsize=10)
            else:
                ax.plot(np.searchsorted(ext, b[1]), np.searchsorted(sig, b[0]), '*', color='c', ms=11, mec='k',
                        mew=0.8)
                ax.set_xticks(range(len(ext)), [f'{e:g}' for e in ext], rotation=90, fontsize=7)
                ax.set_xlabel(extra_label[m])
                ax.set_title(rf'$\eta$ = {eta:g}: best {b[2]:.0f}' + '\n'
                             + rf'at ({b[0]:g}, {b[1]:g})', fontsize=10)
            ax.set_yticks(range(len(sig)), [f'{s:g}' for s in sig] if j == 0 else [], fontsize=7)
            if j == 0:
                ax.set_ylabel(titles[m] + '\n' + r'$\sigma$')
    fig.colorbar(im, ax=axes, label=r'$\log_{10}$ error on $S(r)$', shrink=0.5, pad=0.01)
    fig.suptitle(f'error on $S(r)$ at every scanned $\\eta$ ($g$ = {grad:g}, $T$ = {int(T)}, {n_real} realisations'
                 f' per point); star: best fit (title: $\\sigma$, extra)' + (f' | {note}' if note else ''),
                 fontsize=12)
    os.makedirs('Figures', exist_ok=True)
    fig.savefig(fig_file + '.png', dpi=140)
    print('saved', fig_file + '.png')
    for m in models:
        print(m, ' '.join(f'{eta:g}: {table[(eta, m)][:, 2].min():.0f}' for eta in etas if (eta, m) in table))
