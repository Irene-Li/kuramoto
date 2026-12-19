"""Score the saved scans on the gradient correlation instead of S(r), and show each model's best.

The gradient correlation is C(r) = <dtheta(x) dtheta(x + r)>, with
dtheta(x) = theta(x + 1) - theta(x), averaged over x and over the data segments
(or the realisations). It is averaged in bins of r (single sites up to r = 4,
then the bins between the distances of S(r), up to r = 100 sites), and

    error = sum over the bins with r >= rmin of [(C_model - C_data) / s.e.]^2

with the standard error of the data from a bootstrap over the 9 segments.
By default rmin = 2 sites: r = 0 (the variance of the gradient) and r = 1 are
left out; --rmin 1 or --rmin 0 includes them.

Every grid point of every saved scan Sims/fit_stage2_g=..._eta=..._T=..._n=....npz
is scored. For each model the best point over all eta is plotted: C(r), the
first --show scan realisations at T, and a kymograph of the last 100 time units
of one new realisation (simulated here, saved in Sims/ and reused).

Run (from any folder):
      python scripts/eta_sweep_gradient_fit.py [--T 5e3] [--n 50] [--g 1.3] [--show 20] [--rmin 2]
      add --no-kymo to leave the kymographs out (nothing is simulated)
      add --score S to take each model's best point on S(r) instead (same figure, with S(r))
      add --eta -0.44 to take the best points at that eta only
"""
import glob
import os
import re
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
n_show = int(arg('--show', 20))
no_kymo = '--no-kymo' in sys.argv
only_eta = arg('--eta', None)          # use the scan at this eta only
by_S = arg('--score', 'C') == 'S'      # pick each model's best point on S(r) instead of C(r)
r_min = int(arg('--rmin', 2))          # bins with r >= r_min sites are scored
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402

dx = 0.66
R = 100                                # largest distance, in sites
edges = np.concatenate([[0, 1, 2, 3, 4], fdm.r_values[fdm.r_values > 4], [R + 1]]).astype(int)
centre = np.array([np.mean(np.arange(a, b)) for a, b in zip(edges[:-1], edges[1:])])
scored = edges[:-1] >= r_min
frames_per_day, n_days = 4, 100
omega_extra = 2 * np.pi / 8.6         # rad/day, added back for display
model_names = ['sigma', 'freq_noise', 'bond_quenched']
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds'}
extra_label = {'freq_noise': r'\sigma_d', 'bond_quenched': r'\sigma_\epsilon', 'sigma': None}


def sums(P):
    """Sum of dtheta(x) dtheta(x + r) and number of pairs at r = 0 ... R, for profiles P (n, length)."""
    d = np.diff(np.atleast_2d(np.asarray(P, dtype=float)), axis=1)
    n = d.shape[1]
    s = np.array([np.sum(d[:, :n - r] * d[:, r:]) if r < n else 0.0 for r in range(R + 1)])
    c = np.array([d.shape[0] * max(n - r, 0) for r in range(R + 1)], dtype=float)
    return s, c


def binned(s, c):
    return np.array([s[a:b].sum() / c[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])


def data_correlation(n_boot=2000):
    """Binned C(r) of the data and its standard error (bootstrap over the segments)."""
    ss = [sums(s) for s in fdm.segment_phases()]
    S, C = np.array([x[0] for x in ss]), np.array([x[1] for x in ss])
    idx = np.random.default_rng(0).integers(0, len(S), (n_boot, len(S)))
    boot = np.array([binned(S[i].sum(0), C[i].sum(0)) for i in idx])
    return binned(S.sum(0), C.sum(0)), boot.std(0)


def frame_times():
    return T - n_days + (np.arange(n_days * frames_per_day) + 1) / frames_per_day


def kymograph(args):
    model, eta, sg, ex = args
    kymo_file = f'Sims/eta_sweep_kymo_{model}_g={grad:g}_eta={eta:g}_sigma={sg:g}_extra={ex:g}_T={int(T)}.npz'
    if os.path.exists(kymo_file):
        return np.load(kymo_file)['kymo']
    ts = frame_times()
    kymo = fdm.simulate(model, sg, ex, n=1, T=T, snapshots=tuple(ts[:-1]), seed=0,
                        z=fdm.quenched_draws(1), eta=eta, grad=grad)[:, 0].astype(np.float32)
    np.savez_compressed(kymo_file, kymo=kymo, times=ts)
    return kymo


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    data_C, se_C = data_correlation()

    k_err = 5 if by_S else 4          # column of rows that is minimised
    rows = []          # (model, eta, sigma, extra, error on C, error on S, binned C, profiles at T)
    files = glob.glob(f'Sims/fit_stage2_g={grad:g}_eta=*_T={int(T)}_n={n_real}.npz')
    for fn in sorted(files, key=lambda s: float(re.search(r'eta=([-\d.]+)_T', s).group(1))):
        eta = float(re.search(r'eta=([-\d.]+)_T', fn).group(1))
        if only_eta is not None and eta != float(only_eta):
            continue
        try:
            f = np.load(fn)
            names, sgs, exs, profiles = f['names'], f['sigmas'], f['extras'], f['profiles']
        except Exception as e:         # a scan may be writing this file
            print(f'eta = {eta:g}: file not readable ({type(e).__name__}), left out')
            continue
        for i in np.where(np.isin(names, model_names))[0]:
            p = profiles[i][-1].astype(float)
            with np.errstate(all='ignore'):
                eS = float(fdm.structure_error(fdm.structure(p).mean(0), data_S, data_err))
                cb = binned(*sums(p))
                eC = float(np.sum((((cb - data_C) / se_C) ** 2)[scored]))
            if np.isfinite(eC):
                rows.append((str(names[i]), eta, float(sgs[i]), float(exs[i]), eC,
                             eS if np.isfinite(eS) else np.inf, cb, p))

    etas = sorted({r[1] for r in rows})
    print(f'\nerror on C(r), r >= {r_min} sites ({int(scored.sum())} bins); g = {grad:g}, T = {T:g}, {n_real} realisations')
    print(f'best point of each model at each eta on {"S" if by_S else "C"}(r): (sigma, extra) error on C [error on S(r) at that point]')
    best = {}
    for m in model_names:
        print(f'\n{m}')
        for eta in etas:
            rm = [r for r in rows if r[0] == m and r[1] == eta]
            if not rm:
                continue
            b = min(rm, key=lambda r: r[k_err])
            print(f'  eta = {eta:6g}: ({b[2]:g}, {b[3]:g})  {b[4]:7.1f}  [{b[5]:7.1f}]   {len(rm)} points')
        best[m] = min([r for r in rows if r[0] == m], key=lambda r: r[k_err])
        b = best[m]
        print(f'  best over all eta: eta = {b[1]:g}, sigma = {b[2]:g}, extra = {b[3]:g}: error on C {b[4]:.1f}, '
              f'on S(r) {b[5]:.1f}', flush=True)

    kymos = {}
    if not no_kymo:
        with ProcessPoolExecutor(max_workers=len(model_names)) as pool:
            kymos = dict(zip(model_names, pool.map(kymograph, [(m,) + best[m][1:4] for m in model_names])))

    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    segs = [np.asarray(s, dtype=float) for s in fdm.segment_phases()]
    ts = frame_times()
    x = centre[scored] * dx
    x[x == 0] = 0.5                    # r = 0 on the logarithmic axis (labelled 0)
    fig = plt.figure(figsize=(16.5 if no_kymo else 22, 14), constrained_layout=True)
    gs = fig.add_gridspec(len(model_names), 3 if no_kymo else 4, width_ratios=[1, 1, 1] + [1.25] * (not no_kymo))
    for k, m in enumerate(model_names):
        _, eta, sg, ex, eC, eS, cb, P = best[m]
        pars = rf'$\eta$ = {eta:g}, $\sigma$ = {sg:g}' + (rf', ${extra_label[m]}$ = {ex:g}' if extra_label[m] else '')
        ax = fig.add_subplot(gs[k, 0])
        if by_S:
            xs = fdm.r_values * dx
            with np.errstate(all='ignore'):
                model_S = fdm.structure(P).mean(0)
            ax.fill_between(xs, data_S * np.exp(-2 * data_err), data_S * np.exp(2 * data_err), color='0.85', lw=0,
                            label=r'data $\pm 2$ s.e.')
            ax.plot(xs, data_S, color='#191919', lw=2, label='data')
            ax.plot(xs, model_S, color='#257de0', lw=2, marker='o', ms=4, label='model')
            ax.set(xscale='log', yscale='log', xlabel=r'$r$ / mm', ylabel=r'$S(r)$ / rad$^2$',
                   title=f'{titles[m]}\n{pars}')
            ax.legend(frameon=False, fontsize=10)
        else:
            ax.fill_between(x, (data_C - 2 * se_C)[scored], (data_C + 2 * se_C)[scored], color='0.85', lw=0,
                            label=r'data $\pm 2$ s.e.')
            ax.plot(x, data_C[scored], color='#191919', lw=2, label='data')
            ax.plot(x, cb[scored], color='#257de0', lw=2, marker='o', ms=4, label='model')
            ax.axhline(0, color='0.6', lw=0.8, zorder=0)
            ax.set(xscale='log', xlabel=r'$r$ / mm', ylabel=r'$C(r)$ / rad$^2$',
                   title=f'{titles[m]}\n{pars}')
        if not by_S:
            ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50][0 if r_min == 0 else 1 if r_min == 1 else 2:],
                          labels=['0', '1', '2', '5', '10', '20', '50'][0 if r_min == 0 else 1 if r_min == 1 else 2:])
            ax.set_xticks([], minor=True)
            ax.legend(frameon=False, fontsize=10)
        ax0 = fig.add_subplot(gs[k, 1])      # data and model share their axes within a row
        for s in segs:
            ax0.plot(np.arange(len(s)) * dx, s - s[0], color='#191919', lw=0.9, alpha=0.75)
        ax0.set(title=f'data: the {len(segs)} segments', xlabel=r'$x$ / mm', ylabel=r'$\theta - \theta(0)$')
        ax1 = fig.add_subplot(gs[k, 2], sharex=ax0, sharey=ax0)
        for p in P[:n_show]:
            ax1.plot(np.arange(len(p)) * dx, p - p[0], color='#257de0', lw=0.9, alpha=0.6)
        if not no_kymo:
            kymo = kymos[m]
            ax1.plot(np.arange(fdm.L) * dx, kymo[-1] - kymo[-1][0], color='#0f4a96', lw=2,
                     label='realisation in the kymograph')
            ax1.legend(frameon=False, fontsize=10, loc='upper left')
        ax1.set(title=f'{min(n_show, len(P))} of {len(P)} scan realisations at $t$ = {int(T)}\n'
                      f'error on $C(r)$ {eC:.0f}, on $S(r)$ {eS:.0f}', xlabel=r'$x$ / mm')
        for a in (ax0, ax1):
            a.axhline(0, color='0.6', lw=0.8, zorder=0)
        if no_kymo:
            continue
        ax2 = fig.add_subplot(gs[k, 3])
        im = ax2.imshow((kymo + ts[:, None] * omega_extra) % (2 * np.pi), cmap='twilight', interpolation='none',
                        vmin=0, vmax=2 * np.pi, extent=[0, fdm.L * dx, ts[-1], ts[0]], aspect='auto')
        ax2.set(title=f'kymograph, last {n_days} days', xlabel=r'$x$ / mm', ylabel=r'$t$ / days')
        cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
        cbar.set_ticks([0, 2 * np.pi])
        cbar.set_ticklabels([r'$0$', r'$2\pi$'])
        cbar.set_label(r'$\theta$')
    what = (r'the structure function $S(r)=\langle[\theta(x+r)-\theta(x)]^2\rangle$' if by_S else
            r'the gradient correlation $C(r)=\langle\Delta\theta(x)\,\Delta\theta(x+r)\rangle$,' rf' $r \geq$ {r_min} sites')
    fig.suptitle(f'best fit of each model on {what},'
                 + (rf' at $\eta$ = {etas[0]:g} ($g$ = {grad:g})' if only_eta is not None else
                    rf' over all scanned $\eta$ ($g$ = {grad:g}, $\eta$ from {min(etas):g} to {max(etas):g})'),
                 fontsize=14)
    fig_file = (f'Figures/eta_sweep_S_fit_g={grad:g}_T={int(T)}_n={n_real}' if by_S else
                f'Figures/eta_sweep_gradient_fit_rmin={r_min}_g={grad:g}_T={int(T)}_n={n_real}')
    if only_eta is not None:
        fig_file += f'_eta={etas[0]:g}'
    fig.savefig(fig_file + '.png', dpi=110)
    print('saved', fig_file + '.png')
