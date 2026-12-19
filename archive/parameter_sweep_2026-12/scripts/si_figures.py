"""Simulation figures of the supplement (SI_sy1.tex) for one set of model parameters.

Each figure repeats the computation and the styling of the notebook cell it was
first made with, so that with the old parameters (eta = -0.44, sigma = 0.09,
sigma_d = 0.44, g = 1.3, seed = 10) the output looks like the file in the
supplement:

    SSK_sim          notebooks/inference/matching_with_data.ipynb, cells 3-15, 24-28
    init             notebooks/sk_model/kuramotoVF_sims.ipynb, cells 13-15
    wave_init        notebooks/sk_model/kuramotoVF_sims.ipynb, cells 16-17
    kymograph_sim    notebooks/sk_model/kuramotoVF_sims.ipynb, cells 4-10
    fig7E            notebooks/sk_model/kuramotoVF_sims.ipynb, cells 4-9: profiles after
                     a synchronised start at days 32, 60, 90, 120, 150 (time since
                     synchronisation = day - 32, at least 1 day); fig7E with sigma,
                     fig7E-2 with --sigma_winra. The supplement's PNGs were styled
                     outside these notebooks; only their content is reproduced.
    expanding_model  notebooks/sk_model/kuramotoVF_expanding.ipynb, cells 9-12

The bond-strength grids (kuramoto_bond_disorder_grid_*) are made by
scripts/kuramoto_bond_disorder_grid.py, not here.

Random numbers. seed fixes the quenched frequencies (the seed argument of
KuramotoVF.initialise). The dynamic noise of src/kuramoto.py is drawn from the
global numpy state, which the notebooks never seeded; here np.random.seed(noise_seed + k)
is called before realisation k of a figure is set up (the random initial
conditions of 'init' are drawn from the same stream, right before the run).
'wave_init' continues the numbering after 'init' (noise_seed + n_init + k):
the two are panels of one figure, and with the same noise the final profiles
of the two panels come out nearly the same. Where the notebook let the quenched frequencies vary between realisations
(SSK_sim: seed None; fig7E: two lines per day), realisation k uses the quenched
seed seed + k. In the expanding model, seed fixes the frequencies of the
initial domain, noise_seed the noise and the frequencies of the new sites
(np.random.seed(noise_seed)) and the divisions (default_rng(noise_seed)).

Every simulation is saved in Sims/si_figures/ with its parameters in the file
name and reused, so re-plotting costs nothing.

Run (from any folder):
      python scripts/si_figures.py --eta -0.44 --sigma 0.09 --sigma_d 0.44 [--g 1.3] [--seed 10]
             [--noise_seed 0] [--only SSK_sim,init,wave_init,kymograph_sim,fig7E,expanding_model]
             [--out Figures/si] [--n_ssk 8] [--T_ssk 1e4] [--n_init 5] [--T_init 5e3] [--T_kymo 1e3]
             [--sigma_winra 0.02] [--n_winra 2] [--L_winra 200] [--dx_winra 0.66] [--T_winra 150]
             [--growth_rate 0.02] [--L1 20] [--T_expand 200]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(ROOT)
os.environ['PATH'] = '/Library/TeX/texbin:' + os.environ['PATH']
os.environ.setdefault('TQDM_DISABLE', '1')

import matplotlib                                                   # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                     # noqa: E402
import pandas as pd                                                 # noqa: E402
from numpy.random import MT19937, RandomState, SeedSequence         # noqa: E402

from kuramoto import KuramotoVF                                     # noqa: E402
from utils import smooth, shift, stage_to_phase, is_invalid, period_average  # noqa: E402


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


eta = float(arg('--eta', -0.44))
sigma = float(arg('--sigma', 0.09))
sigma_d = float(arg('--sigma_d', 0.44))
grad = float(arg('--g', 1.3))
seed = int(arg('--seed', 10))
noise_seed = int(arg('--noise_seed', 0))
out_dir = arg('--out', 'Figures/si')
all_figures = ['SSK_sim', 'init', 'wave_init', 'kymograph_sim', 'fig7E', 'expanding_model']
only = arg('--only', ','.join(all_figures)).split(',')
assert set(only) <= set(all_figures), only

n_ssk = int(arg('--n_ssk', 8))
T_ssk = float(arg('--T_ssk', 1e4))
n_init = int(arg('--n_init', 5))
T_init = float(arg('--T_init', 5e3))
T_kymo = float(arg('--T_kymo', 1e3))
sigma_winra = float(arg('--sigma_winra', 0.02))
n_winra = int(arg('--n_winra', 2))
L_winra = int(arg('--L_winra', 200))
dx_winra = float(arg('--dx_winra', 0.66))      # mm per site in fig7E
T_winra = float(arg('--T_winra', 150))
growth = float(arg('--growth_rate', 0.02))
L1_expand = int(arg('--L1', 20))
T_expand = float(arg('--T_expand', 200))

epsilon = 1
mean_omega = 0
L = 200
dt = 1e-2
dx = 0.66                       # mm per site
omega_extra = 2 * np.pi / 8.6   # rad/day, added back for display
sim_dir = 'Sims/si_figures'
pars = f'eta={eta:g}_sigma={sigma:g}_sigma_d={sigma_d:g}_g={grad:g}'


def usetex(size, family=None):
    plt.rcdefaults()
    plt.rc('font', size=size, **({'family': family} if family else {}))
    plt.rc('text', usetex=True)


def save(fig, name, png=False):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(f'{out_dir}/{name}.pdf')
    if png:
        fig.savefig(f'{out_dir}/{name}.png', dpi=100)
    plt.close(fig)
    print('saved', f'{out_dir}/{name}' + ('.{pdf,png}' if png else '.pdf'), flush=True)


# ---------------------------------------------------------------- simulation
def run_vf(sig, L, T, n_frames, qseed, nseed, init='zero', keep='final'):
    """Frames of one KuramotoVF run (phases mod 2pi), cached in Sims/si_figures/.

    init: 'zero', 'random' (N(0, 1) per site, drawn from the noise stream) or
    'wave<s>' (V-shaped travelling wave of slope s, as in kuramotoVF_sims.ipynb).
    keep: 'final' (the last frame only) or 'all'.
    """
    fn = (f'{sim_dir}/VF_eta={eta:g}_sigma={sig:g}_sigma_d={sigma_d:g}_g={grad:g}_L={L}_T={T:g}'
          f'_nf={n_frames}_seed={qseed}_nseed={nseed}_init={init}_{keep}.npz')
    if os.path.exists(fn):
        return np.load(fn)['res']
    np.random.seed(nseed)
    if init == 'zero':
        theta0 = np.zeros(L)
    elif init == 'random':
        theta0 = np.zeros(L) + np.random.normal(size=L)
    else:
        x = np.arange(L)
        theta0 = np.zeros(L) + np.abs(x - L / 2) / L * np.pi * float(init[4:]) * 10
    model = KuramotoVF(epsilon, eta, sig, mean_omega, noise=sigma_d, BC='grad', grad=[-grad, grad])
    model.initialise(L, T, n_frames, init=theta0, seed=qseed)
    model.evolve(dt=dt)
    res = model.res[-1:] if keep == 'final' else model.res.astype(np.float32)
    os.makedirs(sim_dir, exist_ok=True)
    np.savez_compressed(fn, res=res, theta0=theta0)
    print('simulated', fn, flush=True)
    return res


def profile(theta):
    """Phases made continuous along x (utils.shift)."""
    theta = np.array(theta, dtype=float)
    shift(theta)
    return theta


# ---------------------------------------------------------------- data (matching_with_data.ipynb)
def data_spectrum():
    """Mean and std of |theta_k| of the 9 segments on the k-bins of L = 200, and dx (cells 3-15)."""
    df = pd.read_csv('Data/skeleton_xyz_stage_all.csv')
    stages = df['Stage'].to_numpy().astype('int')
    coordinates = df[['X', 'Y', 'Z']].to_numpy().astype('float')
    tubules = df['Tubule_ID'].to_numpy().astype('int')
    branches = df['Branch_ID'].to_numpy().astype('int')
    orders = [[2, 0, 4], [0, 1], [0, 1], [6, 7, 9], [0, 2], [0], [0], [0, 1], [5, 6, 8]]
    reverse = [[True, False, False], [False, False], [True, False], [True, False, False],
               [True, False], [False], [False], [True, False], [True, False, False]]

    segments, spacings = [], []
    for i, (order, rev) in enumerate(zip(orders, reverse)):
        mask = tubules == i + 1
        tub_stages, tub_coords, tub_branches = stages[mask], coordinates[mask], branches[mask]
        seg = []
        for j, b in enumerate(order):
            m = tub_branches == b + 1
            s, c = tub_stages[m], tub_coords[m]
            spacings.extend(np.linalg.norm(c[1:] - c[:-1], axis=1))
            seg.extend(np.flip(s) if rev[j] else s)
        seg = np.array(seg)
        # replace invalid stretches by the average of their neighbours
        bad = is_invalid(seg).astype('int')
        left = np.where((np.roll(bad, -1) - bad) > 0)[0]
        right = np.where((np.roll(bad, 1) - bad) > 0)[0]
        if right[0] < left[0]:
            right = right[1:]
        if left[-1] > right[-1]:
            left = left[:-1]
        for l, r in zip(left, right):
            seg[l + 1:r] = period_average(seg[l], seg[r])
        segments.append(seg[~is_invalid(seg)])

    data_dx = np.mean(spacings) * 50 / 100
    mfreq = np.fft.rfftfreq(L)[1:]
    dk = mfreq[2] / 2
    bins = np.append(mfreq, mfreq[-1] + dk) - dk / 2
    idx, amps = [], []
    for seg in segments:
        phases = np.array([stage_to_phase(s) for s in seg])
        shift(phases)
        theta = smooth(phases, 50)
        theta = theta - np.mean(theta)
        idx.extend(np.digitize(np.fft.rfftfreq(len(theta))[1:], bins))
        amps.extend(np.abs(np.fft.rfft(theta))[1:])
    idx, amps = np.array(idx), np.array(amps)
    keys = np.unique(idx)
    return (mfreq, np.array([amps[idx == k].mean() for k in keys]),
            np.array([amps[idx == k].std() for k in keys]), data_dx)


# ---------------------------------------------------------------- figures
def fig_SSK_sim():
    """Profiles, autocorrelation and power spectrum against the data (matching_with_data.ipynb cell 28)."""
    mfreq, mtheta_k, std_theta_k, ddx = data_spectrum()
    data = [profile(run_vf(sigma, L, T_ssk, int(T_ssk), seed + k, noise_seed + k)[-1]) for k in range(n_ssk)]

    usetex(20, 'serif')
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    x = np.arange(L) * ddx
    theta_ks = []
    for n, theta in enumerate(data):
        theta = theta - np.mean(theta)
        corr = np.correlate(theta, theta, mode='full')
        if n < 5:
            axes[0].plot(x, theta, color=plt.cm.tab10(n))
            axes[1].plot(x, corr[L - 1:] / corr[L], color=plt.cm.tab10(n))
        freq = np.fft.rfftfreq(L)[1:]
        theta_k = np.abs(np.fft.rfft(theta))[1:]
        axes[2].plot(freq / ddx, theta_k, 'x', color='grey', alpha=0.7)
        theta_ks.append(theta_k)
        if n == 5:
            axes[0].plot(x, theta, color='black', label='sim')
            axes[1].plot(x, corr[L - 1:] / corr[L], color='black', label='sim')
            axes[0].legend()
            axes[1].legend()
    axes[2].plot(freq / ddx, np.mean(theta_ks, axis=0), color='black', label='sim average')
    axes[2].plot(freq / ddx, mtheta_k, color='darkorange', label='data average')
    axes[2].fill_between(mfreq / ddx, mtheta_k - std_theta_k, mtheta_k + std_theta_k, color='darkorange', alpha=0.3)
    axes[2].legend()

    axes[0].set_xlim([0, L * ddx])
    axes[1].set_xlim([0, L * ddx])
    axes[2].set_xlim([0, 0.1 / ddx])
    axes[0].set_xlabel(r'$x/mm$')
    axes[1].set_xlabel(r'$x/mm$')
    axes[2].set_xlabel(r'$k/(mm)^{-1}$')
    axes[0].set_title(r'$\theta$')
    axes[1].set_title(r'$\langle \theta(x)\theta(x+y) \rangle_x / \langle \theta(x)^2 \rangle_x $')
    axes[2].set_title(r'$\langle \theta_k \theta_{-k} \rangle $')
    plt.tight_layout()
    save(fig, 'SSK_sim')


def fig_init():
    """Final profiles from random initial conditions, same quenched seed (kuramotoVF_sims.ipynb cells 13-15)."""
    data = [run_vf(sigma, L, T_init, int(T_init), seed, noise_seed + k, init='random')[-1] for k in range(n_init)]

    usetex(18)
    fig = plt.figure()
    x = np.arange(L) * dx
    for d in data:
        theta = profile(d)
        plt.plot(x, theta - np.mean(theta))
    plt.xlim([0, x[-1]])
    plt.xlabel(r'$x/mm$')
    plt.ylabel(r'$\theta$')
    plt.tight_layout()
    save(fig, 'init')


def fig_wave_init():
    """Travelling-wave initial conditions and final profiles (kuramotoVF_sims.ipynb cells 16-17)."""
    slopes = np.linspace(-1, 1, 5)
    inits = [f'wave{s:g}' for s in slopes]
    runs = [run_vf(sigma, L, T_init, int(T_init), seed, noise_seed + n_init + k, init=w)
            for k, w in enumerate(inits)]
    theta0s = [np.abs(np.arange(L) - L / 2) / L * np.pi * s * 10 for s in slopes]

    usetex(18)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 5))
    x = np.arange(L) * dx
    for d, theta0 in zip(runs, theta0s):
        theta = profile(d[-1])
        axes[1].plot(x, theta - np.mean(theta))
        axes[0].plot(x, theta0)
    axes[0].set_xlim([0, 200 * 0.66])
    axes[0].set_xlabel(r'$x/mm$')
    axes[1].set_xlabel(r'$x/mm$')
    axes[0].set_ylabel(r'$\theta$')
    axes[0].set_title(r'Initial')
    axes[1].set_title(r'Final')
    plt.tight_layout()
    save(fig, 'wave_init')


def fig_kymograph_sim():
    """Last 100 days of a T_kymo run from a synchronised start (kuramotoVF_sims.ipynb cell 10)."""
    n_frames = int(T_kymo * 4)
    res = run_vf(sigma, L, T_kymo, n_frames, seed, noise_seed, keep='all')
    N = 401
    ts = np.arange(N) / (n_frames / T_kymo) / epsilon
    phases = res[-N:].astype(float) + ts[:, np.newaxis] * omega_extra

    usetex(20)
    fig = plt.figure(figsize=(8, 6))
    im = plt.imshow(phases % (2 * np.pi), cmap='twilight', interpolation='none', vmin=0, vmax=2 * np.pi,
                    extent=[0, L * 0.66, ts[-1], 0], aspect=0.8)
    cbar = plt.colorbar(im, fraction=0.019, pad=0.04)
    cbar.set_ticks([0, 2 * np.pi])
    cbar.set_ticklabels([r'$0$', r'$2\pi$'])
    plt.xlabel(r'$x/mm$')
    plt.ylabel(r'$t$/days')
    plt.tight_layout()
    save(fig, 'kymograph_sim')


def fig_fig7E():
    """Profiles after a synchronised start, at the days of the WIN+RA experiment (kuramotoVF_sims.ipynb cells 4-9).

    Day 32 after RA is taken as the synchronised start; the first profile is at
    1 day, as in the notebook. Two realisations (quenched seeds seed, seed + 1)
    per day, as the two lines per colour of the supplement's figure.
    """
    days = [32, 60, 90, 120, 150]
    colors = ['#26408b', '#00ffff', '#008b8b', '#ffff00', '#ff1493']
    frames_per_day = 4
    n_frames = int(T_winra * frames_per_day)
    x = np.arange(L_winra) * dx_winra / 10   # cm
    plt.rcdefaults()
    plt.rc('font', size=15, weight='bold')
    plt.rc('axes', linewidth=2.5, labelweight='bold', titleweight='bold')
    for name, sig in [('fig7E', sigma), ('fig7E-2', sigma_winra)]:
        runs = [run_vf(sig, L_winra, T_winra, n_frames, seed + k, noise_seed + k, keep='all')
                for k in range(n_winra)]
        fig, ax = plt.subplots(figsize=(6.87, 6.87))
        for y in (-2 * np.pi, 0, 2 * np.pi):
            ax.axhline(y, color='0.8', ls='--', lw=2, zorder=0)
        for day, color in zip(days, colors):
            i = max(day - 32, 1) * frames_per_day - 1
            for res in runs:
                theta = profile(res[i])
                ax.plot(x, theta - theta[0], color=color, lw=3)
        ax.set_xlim([-0.2, 21.8])
        ax.set_ylim([-3.1 * np.pi, 3.1 * np.pi])
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_yticks([-2 * np.pi, 0, 2 * np.pi], ['-2π', '0', '2π'])
        ax.set_xlabel('Length (cm)')
        ax.set_ylabel('Relative phase of the cycle')
        ax.set_title('Simulation')
        plt.tight_layout()
        save(fig, name, png=True)


class GrowingSK():
    """The SK model on a growing domain, copied from kuramotoVF_expanding.ipynb cell 9."""

    def __init__(self, eta, sigma, noise, omega_mean, growth_rate, gs=[-1.3, 1.3]):
        self.eta = eta
        self.noise = noise
        self.omega_mean = omega_mean
        self.omega_std = sigma
        self.growth_rate = growth_rate
        self.gs = np.array(gs)

    def initialise(self, L1, L, T, n_frames, dt, init=None):
        self.L1 = L1
        self.L = int(L)
        self.T = T
        self.n_frames = int(n_frames)
        self.dt = dt
        self.rng = np.random.default_rng()
        if init is not None:
            self.initial_state = init
        else:
            self.initial_state = np.zeros((2, self.L))
            self.initial_state[0, :int(self.L1)] = np.pi / 2
            self.initial_state[1, :int(self.L1)] = np.random.normal(
                self.omega_mean, self.omega_std, size=int(self.L1))

    def evolve(self):
        self.res = np.zeros((self.n_frames, 2, self.L))
        self.Ls = np.zeros((self.n_frames))
        y = np.copy(self.initial_state)
        n = 0
        for i in range(int(self.T / self.dt)):
            self._update(y, t=i * self.dt)
            if i % int(self.T / self.dt / self.n_frames) == 0:
                self.res[n] = np.copy(y)
                self.Ls[n] = self.L1
                n += 1

    def _update(self, y, t):
        select = y[:, :int(self.L1)]
        thetas = select[0]
        omegas = select[1]
        omegas, lbs = self._cell_division(t, thetas % (2 * np.pi), omegas)
        u = np.cumsum(lbs)
        y[1, :int(self.L1)] = omegas
        y[0, :int(self.L1)] += self._rhs_theta(u, thetas, omegas) * self.dt
        old_L1 = int(self.L1)
        self.L1 += u[-1] * self.dt
        if self.L1 > self.L:
            raise Exception('need larger L')
        if int(self.L1) > old_L1:
            if int(self.L1) - old_L1 > 1:
                raise Exception('dt too large')
            else:
                y[0, old_L1] = y[0, old_L1 - 1]
                y[1, old_L1] = np.random.normal(self.omega_mean, self.omega_std)

    def _rhs_theta(self, v, thetas, omegas):
        diff = self._laplacian_theta(thetas)
        adv = self._advection_theta(v, thetas)
        noise = self.noise * np.random.normal(size=int(self.L1)) / np.sqrt(self.dt)
        return diff - adv + omegas + noise

    def _laplacian_theta(self, y):
        l = self._right_diff(y, self.gs[1])
        r = - self._left_diff(y, self.gs[0])
        lap = np.sin(l) + self.eta * (1 - np.cos(l))
        lap += np.sin(r) + self.eta * (1 - np.cos(r))
        return lap

    def _advection_theta(self, v, y):
        return v * (np.sin(self._left_diff(y, self.gs[1])))

    def _left_diff(self, y, grads):
        diff = y - np.roll(y, 1)
        diff[0] = grads
        return diff

    def _right_diff(self, y, grads):
        diff = np.roll(y, -1) - y
        diff[-1] = grads
        return diff

    def _cell_division(self, t, thetas, omegas):
        prob = self.growth_rate(thetas, omegas, t) * self.dt
        rng_mask = self.rng.binomial(1, prob, size=prob.shape).astype(bool)
        if np.sum(rng_mask) > 0:
            division_indices = np.nonzero(rng_mask)[0]
            for y in division_indices:
                new_omegas = omegas[division_indices] + self.rng.normal(0, self.omega_std / 4, 2)
                omegas = self._advec_discrete_1d(y, omegas, new_omegas)
        return omegas, rng_mask.astype(float) / self.dt

    def _advec_discrete_1d(self, y, field, vals):
        L = int(self.L1)
        if y < L:
            field[y] = vals[0]
        if y + 2 < L:
            field[y + 2:] = field[y + 1:-1]
        if y + 1 < L:
            field[y + 1] = vals[1]
        return field


def run_expanding():
    L_max, dt_e = 201, 0.001
    n_frames = int(T_expand * 4)
    fn = (f'{sim_dir}/expanding_{pars}_growth={growth:g}_L1={L1_expand}_T={T_expand:g}'
          f'_seed={seed}_nseed={noise_seed}.npz')
    if os.path.exists(fn):
        f = np.load(fn)
        return f['res'], f['Ls'], L_max
    rs = RandomState(MT19937(SeedSequence(seed)))
    init = np.zeros((2, L_max))
    init[0, :L1_expand] = np.pi / 2
    init[1, :L1_expand] = mean_omega + sigma * rs.normal(size=L1_expand)

    def growth_rate(thetas, omegas, t):
        return growth * np.ones_like(thetas) * (1 if (len(omegas) < 200) else 0)

    np.random.seed(noise_seed)
    m = GrowingSK(eta, sigma, sigma_d, mean_omega, growth_rate, gs=[-grad, grad])
    m.initialise(L1_expand, L_max, T_expand, n_frames, dt_e, init=init)
    m.rng = np.random.default_rng(noise_seed)
    m.evolve()
    os.makedirs(sim_dir, exist_ok=True)
    np.savez_compressed(fn, res=m.res, Ls=m.Ls)
    print('simulated', fn, flush=True)
    return m.res, m.Ls, L_max


def fig_expanding_model():
    """Kymograph of the phase and of the natural frequencies on a growing domain (kuramotoVF_expanding.ipynb cell 12)."""
    res, Ls, L_max = run_expanding()
    n_frames = len(res)
    N = int(T_expand) * int(n_frames / T_expand)
    ts = np.arange(N) / (n_frames / T_expand) / epsilon

    phases_orig = np.copy(res[-N:, 0, :]) + ts[:, np.newaxis] * omega_extra
    omegas_orig = np.copy(res[-N:, 1, :])
    phases_centered = np.full((N, L_max), np.nan)
    omegas_centered = np.full((N, L_max), np.nan)
    for i in range(N):
        valid_length = int(Ls[i])
        if valid_length > 0:
            offset = (L_max - valid_length) // 2
            phases_centered[i, offset:offset + valid_length] = phases_orig[i, :valid_length]
            omegas_centered[i, offset:offset + valid_length] = omegas_orig[i, :valid_length]

    usetex(20)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(10, 6))
    im = axes[0].imshow(phases_centered % (2 * np.pi), aspect=1, interpolation='none', cmap='twilight',
                        vmin=0, vmax=2 * np.pi, extent=[0, L_max * dx, ts[-1], 0])
    axes[0].set_xlabel(r'$x/mm$')
    axes[0].set_xlim([0, (L_max - 1) * dx])
    axes[0].set_ylabel(r'$t$/days')
    fig.colorbar(im, ax=axes[0], fraction=0.1, pad=0.04, label=r'$\theta$')
    im = axes[1].imshow(omegas_centered, aspect=1, interpolation='none', extent=[0, L_max * dx, ts[-1], 0])
    axes[1].set_xlabel(r'$x/mm$')
    fig.colorbar(im, ax=axes[1], fraction=0.1, pad=0.04, label=r'natural frequencies $\omega_i$')
    plt.tight_layout()
    save(fig, 'expanding_model')


if __name__ == '__main__':
    print(f'{pars}, seed = {seed}, noise_seed = {noise_seed} -> {out_dir}/', flush=True)
    for name in only:
        globals()[f'fig_{name}']()
