"""Kymograph grid for the bond-strength revision.

Columns: increasing variation in bond (coupling) strength, epsilon_std.
         --bonds quenched   bond strengths drawn once and frozen (KuramotoVFQ)
         --bonds white      bond strengths re-drawn independently at every time
                            step from the same distribution as the quenched case,
                            max(0, N(epsilon, epsilon_std)) (KuramotoVFA)
Rows:    type of noise in the intrinsic frequencies
         - none
         - quenched only   (sigma > 0, noise = 0)
         - temporal only   (sigma = 0, noise > 0)
         - both            (the MAP parameters of the stochastic SK model)

Every panel is the same loop: the same seed fixes the spatial pattern of the
frequencies and of the quenched bond strengths, and the same seed is used for
the temporal noise, so panels differ only in the parameters. The re-drawn bond
noise has its own random stream, so the epsilon_std = 0 column is identical
for both bond types.

The total frequency variability sqrt(sigma^2 + noise^2) of the bottom row
(0.45 by default) is used in all rows that have noise, so the rows compare
*where* the noise sits, not how much there is.

Besides the final 100-day window, the 100-day windows ending at each time in
`checkpoints` (that is shorter than T) are saved too, to check that the
pattern has stopped changing.

Run (from any folder):
      python scripts/kuramoto_bond_disorder_grid.py [--T 1e4] [--bonds white]
             [--eta -0.44] [--sigma 0.09] [--sigma_d 0.4409] [--g 1.3] [--seed 10]
      (sigma, sigma_d: the bottom row; with other values than the defaults they are
      part of the file names)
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

from kuramoto import KuramotoVFQ, KuramotoVFA

def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


# ---------------------------------------------------------------- parameters
epsilon = 1
eta = float(arg('--eta', -0.44))
mean_omega = 0
sigma_map = float(arg('--sigma', 0.09))  # quenched part at the best-fit parameters
noise_map = float(arg('--sigma_d', np.sqrt(0.45**2 - 0.09**2)))  # temporal part
total_freq_noise = (float(np.hypot(sigma_map, noise_map))
                    if '--sigma' in sys.argv or '--sigma_d' in sys.argv else 0.45)

# (row label, sigma = quenched frequency spread, noise = temporal noise)
noise_types = [
    ('no noise',              0.0,              0.0),
    ('quenched only',         total_freq_noise, 0.0),
    ('temporal only',         0.0,              total_freq_noise),
    ('quenched + temporal',   sigma_map,        noise_map),
]
epsilon_stds = [0.0, 0.1, 0.3, 0.5]

L = 200
T = float(arg('--T', 1e3))
bonds = arg('--bonds', 'quenched')   # 'quenched' or 'white'
assert bonds in ('quenched', 'white'), bonds
frames_per_day = 4
n_frames = int(T * frames_per_day)
dt = 1e-2
grad = float(arg('--g', 1.3))
grads = [-grad, grad]
seed = int(arg('--seed', 10))

dx = 0.66                     # mm per site
omega_extra = 2 * np.pi / 8.6 # rad/day, added back for display
n_days = 100                  # length of each saved window
checkpoints = [t for t in (1e3, 5e3) if t < T] + [T]  # end times of saved windows

tag = f'{bonds}_T={int(T)}'
if any(name in sys.argv for name in ('--eta', '--sigma', '--sigma_d', '--g', '--seed')):
    tag += f'_eta={eta:g}_sigma={sigma_map:g}_sigma_d={noise_map:g}_g={grad:g}_seed={seed}'
data_file = f'Sims/bond_disorder_grid_{tag}.npz'
fig_file = f'Figures/kuramoto_bond_disorder_grid_{tag}'


# ---------------------------------------------------------------- simulation
def run_panel(args):
    sigma, noise, estd = args
    Model = KuramotoVFQ if bonds == 'quenched' else KuramotoVFA
    model = Model(epsilon, epsilon_std=estd, gamma=eta, sigma=sigma,
                  mean_omega=mean_omega, noise=noise, BC='grad', grad=grads)
    model.initialise(L, T, n_frames, init=np.zeros(L), seed=seed)
    model.epsilon_bonds[model.epsilon_bonds < 0] = 0  # no negative quenched couplings (KuramotoVFA clips its own at every step)
    np.random.seed(seed)  # same temporal-noise realisation in every panel
    model.evolve(dt=dt)
    N = n_days * frames_per_day
    ends = [int(t * frames_per_day) for t in checkpoints]
    return np.stack([model.res[e - N:e] for e in ends])


def simulate():
    jobs = [(sigma, noise, estd) for _, sigma, noise in noise_types for estd in epsilon_stds]
    with ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count())) as pool:
        windows = list(pool.map(run_panel, jobs))
    # shape: (checkpoint, row, column, time, site)
    windows = np.stack(windows, axis=1).reshape(
        len(checkpoints), len(noise_types), len(epsilon_stds), -1, L)
    os.makedirs(os.path.dirname(data_file), exist_ok=True)
    np.savez_compressed(data_file, windows=windows, checkpoints=checkpoints,
                        epsilon_stds=epsilon_stds,
                        sigmas=[s for _, s, _ in noise_types],
                        noises=[n for _, _, n in noise_types])
    return windows


# ---------------------------------------------------------------- convergence check
def phase_gradient(window):
    """Time-averaged phase difference between neighbours, wrapped to (-pi, pi]."""
    d = np.angle(np.exp(1j * np.diff(window, axis=-1)))
    return d.mean(axis=-2)


def report_convergence(windows):
    """RMS change of the time-averaged phase-gradient profile between windows."""
    final = phase_gradient(windows[-1])
    print(f'\nRMS difference of <dtheta/dx> profile vs the window ending at t={int(T)}')
    print(' ' * 22 + ''.join(f'  eps_std={e:<5}' for e in epsilon_stds))
    for c, t in enumerate(checkpoints[:-1]):
        print(f'-- window ending t={int(t)}')
        diff = np.sqrt(np.mean((phase_gradient(windows[c]) - final) ** 2, axis=-1))
        for i, (name, _, _) in enumerate(noise_types):
            print(f'{name:>22s}' + ''.join(f'  {v:13.4f}' for v in diff[i]))


# ---------------------------------------------------------------- plotting
def plot(kymos):
    plt.rc('font', size=14, family='serif')
    plt.rc('mathtext', fontset='cm')

    n_rows, n_cols, N, _ = kymos.shape
    ts = T - n_days + np.arange(N) / frames_per_day / epsilon  # days
    extent = [0, L * dx, ts[-1], ts[0]]

    fig, axes = plt.subplots(n_rows, n_cols, sharex=True, sharey=True,
                             figsize=(3.6 * n_cols + 1.2, 3.0 * n_rows + 0.6),
                             constrained_layout=True)
    for i, (name, sigma, noise) in enumerate(noise_types):
        for j, estd in enumerate(epsilon_stds):
            ax = axes[i, j]
            phases = kymos[i, j] + ts[:, np.newaxis] * omega_extra
            im = ax.imshow(phases % (2 * np.pi), cmap='twilight', interpolation='none',
                           vmin=0, vmax=2 * np.pi, extent=extent, aspect='auto')
            if i == 0:
                ax.set_title(r'$\sigma_\epsilon = {}$'.format(estd))
            if i == n_rows - 1:
                ax.set_xlabel(r'$x$ / mm')
            if j == 0:
                label = r'$\sigma={:.2f},\ \sigma_d={:.2f}$'.format(sigma, noise)
                ax.set_ylabel(f'{name}\n{label}\n' + r'$t$ / days')

    if bonds == 'quenched':
        fig.suptitle('Quenched bond strengths')
    else:
        fig.suptitle('Spatio-temporal bond strengths (re-drawn every time step)')

    cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cbar.set_ticks([0, 2 * np.pi])
    cbar.set_ticklabels([r'$0$', r'$2\pi$'])
    cbar.set_label(r'$\theta$')

    fig.savefig(fig_file + '.pdf')
    fig.savefig(fig_file + '.png', dpi=200)
    print('saved', fig_file + '.{pdf,png}')


if __name__ == '__main__':
    if '--plot' in sys.argv:
        windows = np.load(data_file)['windows']
    else:
        windows = simulate()
    if len(checkpoints) > 1:
        report_convergence(windows)
    plot(windows[-1])
