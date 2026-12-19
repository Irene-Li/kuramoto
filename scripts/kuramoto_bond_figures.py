"""Figures for the bond-strength section of the supplement.

Bond strengths are drawn from the Gamma distribution with mean epsilon and
standard deviation sigma_e (bond_dist='gamma' of KuramotoVFQ / KuramotoVFA), as
in the fits of scripts/fit_disorder_models.py.

--fig grid      Kymographs, 2 x 3.
                Columns: no variation in bond strength; quenched bond strengths
                (KuramotoVFQ); bond strengths re-drawn at every time step
                (KuramotoVFA).
                Rows: no disorder in the frequencies; quenched disorder in the
                frequencies (sigma). No temporal noise in the frequencies.
--fig profiles  Final phase profiles with re-drawn bond strengths of increasing
                sigma_e, on top of each other, for quenched frequencies only
                (sigma). The overall phase, which is arbitrary, is removed.
--fig compare   Kymographs of the best fit with spatio-temporal frequency noise
                (sigma, sigma_d) and of the best fit with quenched bond strengths
                (sigma_q, sigma_e).

Every panel uses the same seed for the spatial pattern of the frequencies (and
of the quenched bond strengths) and the same seed for the temporal noise, so
panels differ only in the parameters.

Run (from any folder):
      python scripts/kuramoto_bond_figures.py --fig grid|profiles|compare
             [--sigma 0.11] [--sigma_d 0.525] [--sigma_e 2 (grid) | 0.7 (compare)] [--sigma_q 0.11]
             [--sigma_es 0,0.5,1,2] [--eta -0.44] [--g 1.3] [--seed 10] [--T 1e3]
      add --plot to re-plot from saved data without simulating
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import matplotlib.pyplot as plt

# Work from the repository root (so Sims/ and Figures/ resolve) and import from src/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(ROOT)

from kuramoto import KuramotoVFQ, KuramotoVFA  # noqa: E402
from utils import shift  # noqa: E402


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


# ---------------------------------------------------------------- parameters
fig_name = arg('--fig', 'grid')
assert fig_name in ('grid', 'profiles', 'compare'), fig_name
epsilon = 1
mean_omega = 0
eta = float(arg('--eta', -0.44))
sigma = float(arg('--sigma', 0.11))       # quenched frequencies, best fit with frequency noise
sigma_d = float(arg('--sigma_d', 0.525))  # spatio-temporal frequency noise, best fit
sigma_q = float(arg('--sigma_q', 0.11))   # quenched frequencies, best fit with quenched bonds
# bond strengths: large variations in both bond columns of the grid; the best fit with quenched bonds in compare
sigma_e = float(arg('--sigma_e', 2 if fig_name == 'grid' else 0.7))
sigma_es = [float(e) for e in arg('--sigma_es', '0,0.5,1,2').split(',')]  # profiles: re-drawn bond strengths

L = 200
T = float(arg('--T', 5e3 if fig_name == 'profiles' else 1e3))
frames_per_day = 4
n_frames = int(T * frames_per_day)
dt = 1e-2
grad = float(arg('--g', 1.3))
grads = [-grad, grad]
seed = int(arg('--seed', 10))

dx = 0.66                     # mm per site
omega_extra = 2 * np.pi / 8.6 # rad/day, added back for display
n_days = 100                  # length of the kymographs

tag = (f'{fig_name}_eta={eta:g}_sigma={sigma:g}' + (f'_sigma_d={sigma_d:g}' if fig_name == 'compare' else '')
       + (f'_sigma_e={sigma_e:g}' if fig_name != 'profiles' else '')
       + (f'_sigma_q={sigma_q:g}' if fig_name == 'compare' else '') + f'_g={grad:g}_seed={seed}_T={int(T)}')
data_file = f'Sims/bond_figures_{tag}.npz'
fig_file = f'Figures/kuramoto_bond_{tag}'

# (bonds, sigma = quenched frequency spread, noise = temporal noise, sigma_e)
if fig_name == 'grid':
    rows = [('no frequency disorder', 0.0, 0.0), ('quenched frequency disorder', sigma, 0.0)]
    cols = [('no variation in bond strength', 'quenched', 0.0), ('quenched bond strengths', 'quenched', sigma_e),
            ('re-drawn bond strengths', 'white', sigma_e)]
    jobs = [(bonds, s, n, e) for _, s, n in rows for _, bonds, e in cols]
elif fig_name == 'profiles':
    rows = [('quenched frequencies only', sigma, 0.0)]
    jobs = [('white', s, n, e) for _, s, n in rows for e in sigma_es]
else:
    jobs = [('quenched', sigma, sigma_d, 0.0), ('quenched', sigma_q, 0.0, sigma_e)]


# ---------------------------------------------------------------- simulation
def run_panel(args):
    bonds, s, noise, estd = args
    Model = KuramotoVFQ if bonds == 'quenched' else KuramotoVFA
    model = Model(epsilon, epsilon_std=estd, gamma=eta, sigma=s, mean_omega=mean_omega, noise=noise,
                  BC='grad', grad=grads, bond_dist='gamma')
    model.initialise(L, T, n_frames, init=np.zeros(L), seed=seed)
    np.random.seed(seed)  # same temporal-noise realisation in every panel
    model.evolve(dt=dt)
    return model.res[-n_days * frames_per_day:]


def simulate():
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count())) as pool:
        windows = np.stack(list(pool.map(run_panel, jobs)))   # (panel, time, site)
    os.makedirs(os.path.dirname(data_file), exist_ok=True)
    np.savez_compressed(data_file, windows=windows)
    return windows


# ---------------------------------------------------------------- plotting
def kymograph(ax, window):
    ts = T - n_days + np.arange(len(window)) / frames_per_day / epsilon  # days
    phases = window + ts[:, np.newaxis] * omega_extra
    return ax.imshow(phases % (2 * np.pi), cmap='twilight', interpolation='none', vmin=0, vmax=2 * np.pi,
                     extent=[0, L * dx, ts[-1], ts[0]], aspect='auto')


def colorbar(fig, im, axes):
    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_ticks([0, 2 * np.pi])
    cbar.set_ticklabels([r'$0$', r'$2\pi$'])
    cbar.set_label(r'$\theta$')


def plot_grid(windows):
    kymos = windows.reshape(len(rows), len(cols), -1, L)
    fig, axes = plt.subplots(len(rows), len(cols), sharex=True, sharey=True,
                             figsize=(3.6 * len(cols) + 1.2, 3.0 * len(rows) + 0.4), constrained_layout=True)
    for i, (name, s, noise) in enumerate(rows):
        for j, (title, _, estd) in enumerate(cols):
            im = kymograph(axes[i, j], kymos[i, j])
            if i == 0:
                axes[i, j].set_title(title + '\n' + r'$\sigma_\epsilon = {:g}$'.format(estd), fontsize=14)
            if i == len(rows) - 1:
                axes[i, j].set_xlabel(r'$x$ / mm')
        axes[i, 0].set_ylabel(f'{name}\n' + r'$\sigma={:g}$'.format(s) + '\n' + r'$t$ / days')
    colorbar(fig, im, axes)
    return fig


def plot_profiles(windows):
    finals = windows[:, -1].reshape(len(rows), len(sigma_es), L)
    x = np.arange(L) * dx
    fig, ax = plt.subplots(figsize=(5.6, 4.2), constrained_layout=True)
    styles = [dict(lw=4, color='0.75'), dict(lw=1.8, color='C0'), dict(lw=1.4, color='C1', ls='--'),
              dict(lw=1.4, color='k', ls=':'), dict(lw=1, color='C3'), dict(lw=1, color='C2')]
    (name, s, noise), row = rows[0], finals[0]
    ref = np.copy(row[0])            # the first profile, made continuous along x
    shift(ref)
    for estd, theta, style in zip(sigma_es, row, styles):
        # phases are defined modulo 2 pi and up to an overall constant: each profile is
        # unwrapped with reference to the first one, after removing its overall phase offset
        d = theta - row[0]
        d = np.angle(np.exp(1j * (d - np.angle(np.mean(np.exp(1j * d))))))
        print(f'sigma_e = {estd:g}: rms deviation from the first profile {np.sqrt(np.mean(d ** 2)):.3f} rad')
        ax.plot(x, ref + d - np.mean(ref), label=r'$\sigma_\epsilon = {:g}$'.format(estd), **style)
    ax.set(xlim=[0, x[-1]], xlabel=r'$x$ / mm', ylabel=r'$\theta$')
    ax.legend(frameon=False, fontsize=12)
    return fig


def plot_compare(windows):
    titles = ['spatio-temporal frequency noise\n' + r'$\sigma={:g},\ \sigma_d={:g}$'.format(sigma, sigma_d),
              'quenched bond strengths\n' + r'$\sigma={:g},\ \sigma_\epsilon={:g}$'.format(sigma_q, sigma_e)]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(3.9 * 2 + 1.2, 3.6), constrained_layout=True)
    for ax, window, title in zip(axes, windows, titles):
        im = kymograph(ax, window)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel(r'$x$ / mm')
    axes[0].set_ylabel(r'$t$ / days')
    colorbar(fig, im, axes)
    return fig


if __name__ == '__main__':
    windows = np.load(data_file)['windows'] if '--plot' in sys.argv else simulate()
    plt.rc('font', size=14, family='serif')
    plt.rc('mathtext', fontset='cm')
    fig = {'grid': plot_grid, 'profiles': plot_profiles, 'compare': plot_compare}[fig_name](windows)
    fig.savefig(fig_file + '.pdf')
    fig.savefig(fig_file + '.png', dpi=200)
    print('saved', fig_file + '.{pdf,png}')
