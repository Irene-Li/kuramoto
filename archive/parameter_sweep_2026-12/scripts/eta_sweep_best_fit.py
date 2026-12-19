"""Phase profiles and a kymograph of one model at its best fit over all scanned eta.

Reads the saved scans Sims/fit_stage2_g=..._eta=..._T=..._n=....npz of
scripts/fit_stage2_components.py and takes, for one model (default: quenched
bonds), the grid point with the lowest error on S(r) over every eta (or at one
eta with --eta). It plots

  - the 9 data segments;
  - the first --show scan realisations of that grid point at T;
  - a kymograph of the last 100 time units of realisation 0 (the same quenched
    draws as scan realisation 0; drawn thick among the profiles), displayed as
    in scripts/stage2_kymographs_violins.py.

Only the kymograph is simulated (one realisation); it is saved in Sims/ and
reused.

Run (from any folder):
      python scripts/eta_sweep_best_fit.py [--model bond_quenched] [--eta -1] [--T 5e3] [--n 50]
             [--g 1.3] [--show 20]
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
model = arg('--model', 'bond_quenched')
only_eta = arg('--eta', None)
n_show = int(arg('--show', 20))
sys.argv = sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402

dx = 0.66
frames_per_day, n_days = 4, 100
omega_extra = 2 * np.pi / 8.6         # rad/day, added back for display
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds'}
extra_label = {'freq_noise': r'\sigma_d', 'bond_quenched': r'\sigma_\epsilon', 'sigma': None}


def frame_times():
    return T - n_days + (np.arange(n_days * frames_per_day) + 1) / frames_per_day


def best_point(data_S, data_err):
    """(error, eta, sigma, extra, profiles at T) of the model's best grid point."""
    best = None
    for fn in glob.glob(f'Sims/fit_stage2_g={grad:g}_eta=*_T={int(T)}_n={n_real}.npz'):
        eta = float(re.search(r'eta=([-\d.]+)_T', fn).group(1))
        if only_eta is not None and eta != float(only_eta):
            continue
        f = np.load(fn)
        for i in np.where(f['names'] == model)[0]:
            p = f['profiles'][i][-1].astype(float)
            with np.errstate(all='ignore'):
                e = float(fdm.structure_error(fdm.structure(p).mean(0), data_S, data_err))
            if np.isfinite(e) and (best is None or e < best[0]):
                best = (e, eta, float(f['sigmas'][i]), float(f['extras'][i]), p)
    return best


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    err, eta, sg, ex, P = best_point(data_S, data_err)
    print(f'{model}: lowest error on S(r) {err:.1f} at eta = {eta:g}, sigma = {sg:g}, extra = {ex:g}')

    kymo_file = f'Sims/eta_sweep_kymo_{model}_g={grad:g}_eta={eta:g}_sigma={sg:g}_extra={ex:g}_T={int(T)}.npz'
    ts = frame_times()
    if os.path.exists(kymo_file):
        kymo = np.load(kymo_file)['kymo']
    else:
        kymo = fdm.simulate(model, sg, ex, n=1, T=T, snapshots=tuple(ts[:-1]), seed=0,
                            z=fdm.quenched_draws(1), eta=eta, grad=grad)[:, 0].astype(np.float32)
        np.savez_compressed(kymo_file, kymo=kymo, times=ts)
    # realisation 0 of the scan and of the kymograph have the same quenched draws
    d = np.angle(np.exp(1j * (kymo[-1] - P[0])))
    print(f'kymograph at T against scan realisation 0: rms phase difference {np.sqrt(np.mean(d ** 2)):.3f} rad')

    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    segs = [np.asarray(s, dtype=float) for s in fdm.segment_phases()]
    pars = rf'$\eta$ = {eta:g}, $\sigma$ = {sg:g}' + (rf', ${extra_label[model]}$ = {ex:g}' if extra_label[model] else '')
    fig = plt.figure(figsize=(17, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25])
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1], sharex=ax0, sharey=ax0)
    ax2 = fig.add_subplot(gs[2])
    for s in segs:
        ax0.plot(np.arange(len(s)) * dx, s - s[0], color='#191919', lw=0.9, alpha=0.75)
    ax0.set(title=f'data: the {len(segs)} segments', xlabel=r'$x$ / mm', ylabel=r'$\theta - \theta(0)$')
    for p in P[1:n_show]:
        ax1.plot(np.arange(len(p)) * dx, p - p[0], color='#257de0', lw=0.9, alpha=0.6)
    ax1.plot(np.arange(len(P[0])) * dx, P[0] - P[0][0], color='#0f4a96', lw=2, label='realisation in the kymograph')
    ax1.set(title=f'first {min(n_show, len(P))} of {len(P)} scan realisations at $t$ = {int(T)}', xlabel=r'$x$ / mm')
    ax1.legend(frameon=False, fontsize=10, loc='upper left')
    for ax in (ax0, ax1):
        ax.axhline(0, color='0.6', lw=0.8, zorder=0)
    im = ax2.imshow((kymo + ts[:, None] * omega_extra) % (2 * np.pi), cmap='twilight', interpolation='none',
                    vmin=0, vmax=2 * np.pi, extent=[0, fdm.L * dx, ts[-1], ts[0]], aspect='auto')
    ax2.set(title=f'kymograph, last {n_days} days', xlabel=r'$x$ / mm', ylabel=r'$t$ / days')
    cbar = fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    cbar.set_ticks([0, 2 * np.pi])
    cbar.set_ticklabels([r'$0$', r'$2\pi$'])
    cbar.set_label(r'$\theta$')
    fig.suptitle(f'{titles[model]}: lowest error on $S(r)$ of the scans ($g$ = {grad:g}): {pars}; error {err:.0f}',
                 fontsize=13)
    fig_file = f'Figures/eta_sweep_best_{model}_g={grad:g}_T={int(T)}_n={n_real}'
    fig.savefig(fig_file + '.png', dpi=150)
    print('saved', fig_file + '.png')
