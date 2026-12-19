"""Simulator of the four disorder models, and the structure function S(r) they are fitted on.

Imported by the other fit scripts and by notebooks/inference/matching_with_data.ipynb.

Models (coupling epsilon = 1; asymmetry eta and boundary gradient grad as arguments of simulate):
    'sigma'          quenched frequencies only                        (sigma)
    'freq_noise'     + spatio-temporal white noise in frequencies     (sigma, sigma_d)    = KuramotoVF
    'bond_quenched'  + quenched bond strengths                        (sigma, sigma_eps)
    'bond_redraw'    + bond strengths re-drawn at every Euler step    (sigma, sigma_eps)

Bond strengths are Gamma distributed with mean epsilon = 1 and standard
deviation sigma_eps (shape 1 / sigma_eps^2, scale sigma_eps^2): positive, close
to a Gaussian for small sigma_eps, with no pile-up at 0, and the mean stays 1
whatever sigma_eps is. Quenched bonds are also divided by their realised mean,
so the mean bond strength is exactly 1 in every simulation. The re-drawn bonds
act as a white noise of strength ~ sigma_eps * sqrt(dt), so they depend on dt
(= 0.01 here). Beyond sigma_eps = 2 the Gamma tail gives bonds with
dt * epsilon_b > 1 over a run, and the Euler step overshoots.

The equations are those of src/kuramoto.py, integrated for many realisations
at once (array of shape (realisations, L)) for speed.

The data are the 9 longest unbranched tubule segments (stage -> phase, unwrapped,
averaged over 50 points). Models are scored on the structure function

    S(r) = <[theta(x + r) - theta(x)]^2>

at the separations r_values, as the sum over r of the squared difference of
log S(r) between model and data, in units of the standard error of the data.
"""
import os
import sys

import numpy as np
from scipy.special import ndtr
from scipy.stats import gamma as gamma_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
os.chdir(ROOT)

from utils import smooth, shift, stage_to_phase, is_invalid, period_average  # noqa: E402

# ---------------------------------------------------------------- parameters
epsilon = 1.0
eta = -0.44
grad = 1.3
L = 200
dt = 1e-2
# fixed per-model ids for the random streams, so a model's results do not
# change when other models are added or removed
model_ids = {'sigma': 1, 'freq_noise': 2, 'bond_quenched': 3, 'bond_redraw': 5}


# ---------------------------------------------------------------- data
def segment_phases():
    """The 9 longest unbranched tubule segments as smoothed, unwrapped phases."""
    import pandas as pd
    df = pd.read_csv('Data/skeleton_xyz_stage_all.csv')
    stages = df['Stage'].to_numpy().astype('int')
    tubules = df['Tubule_ID'].to_numpy().astype('int')
    branches = df['Branch_ID'].to_numpy().astype('int')

    orders = [[2, 0, 4], [0, 1], [0, 1], [6, 7, 9], [0, 2], [0], [0], [0, 1], [5, 6, 8]]
    reverse = [[True, False, False], [False, False], [True, False], [True, False, False],
               [True, False], [False], [False], [True, False], [True, False, False]]
    out = []
    for i, (order, rev) in enumerate(zip(orders, reverse)):
        tub_stages = stages[tubules == i + 1]
        tub_branches = branches[tubules == i + 1]
        seg = []
        for j, b in enumerate(order):
            s = tub_stages[tub_branches == b + 1]
            seg.extend(np.flip(s) if rev[j] else s)
        seg = np.array(seg)

        # replace invalid stretches by the average of their neighbours
        mask = is_invalid(seg).astype('int')
        left = np.where((np.roll(mask, -1) - mask) > 0)[0]
        right = np.where((np.roll(mask, 1) - mask) > 0)[0]
        if right[0] < left[0]:
            right = right[1:]
        if left[-1] > right[-1]:
            left = left[:-1]
        for l, r in zip(left, right):
            seg[l + 1:r] = period_average(seg[l], seg[r])
        seg = seg[~is_invalid(seg)]

        phases = np.array([stage_to_phase(s) for s in seg])
        shift(phases)
        out.append(smooth(phases, 50))
    return out


# ---------------------------------------------------------------- structure function
# S(r) = <[theta(x + r) - theta(x)]^2>: the height-difference function of the
# phase profile. It needs no periodicity, so nothing is removed from the
# profile and segments of different lengths share the same r. Along one arm of
# a V-shaped profile S = q^2 r^2 (q: the slope), and the roughness on top of it
# dominates at small r, so one curve carries both the slope and the noise.
r_values = np.unique(np.round(np.geomspace(1, 100, 24)).astype(int))   # in sites (0.66 mm)


def structure_sums(theta):
    """Sum of squared differences and number of pairs at each r, for one profile."""
    theta = np.asarray(theta, dtype=float)
    return (np.array([np.sum((theta[r:] - theta[:-r]) ** 2) for r in r_values]),
            np.array([len(theta) - r for r in r_values]))


def structure(profiles):
    """S(r) of every profile; profiles has shape (..., L). Returns shape (..., len(r_values))."""
    P = np.asarray(profiles, dtype=float)
    return np.stack([np.mean((P[..., r:] - P[..., :-r]) ** 2, axis=-1) for r in r_values], axis=-1)


def data_structure(n_boot=2000, seed=0):
    """S(r) of the data (all pairs of all segments pooled) and the bootstrap
    standard error of log S(r) over the segments."""
    sums, counts = zip(*[structure_sums(th) for th in segment_phases()])
    sums, counts = np.array(sums), np.array(counts)
    S = sums.sum(0) / counts.sum(0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), (n_boot, len(sums)))
    boot = sums[idx].sum(1) / counts[idx].sum(1)
    return S, np.std(np.log(boot), axis=0)


def structure_error(model_S, data_S, data_err):
    """Sum over r of [(log S_model - log S_data) / s.e.]^2. The r are correlated,
    so this ranks fits but is not a chi-square with len(r_values) degrees of freedom."""
    return np.sum(((np.log(model_S) - np.log(data_S)) / data_err) ** 2, axis=-1)


# ---------------------------------------------------------------- simulation
def c(x):
    return np.sin(x) + eta * (1 - np.cos(x))


def quenched_draws(n, seed0=0):
    """Standard-normal draws for the frequencies and the bonds of realisation n.

    The same draws are used for every model and parameter value (common random
    numbers), so differences between models are not due to different samples.
    """
    z_omega = np.stack([np.random.default_rng([seed0, i, 0]).normal(size=L) for i in range(n)])
    z_bond = np.stack([np.random.default_rng([seed0, i, 1]).normal(size=L - 1) for i in range(n)])
    return z_omega, z_bond


def gamma_params(s):
    """Shape and scale of the Gamma distribution with mean epsilon and std s."""
    return (epsilon / s) ** 2, s ** 2 / epsilon


def simulate(model, sigma, extra, n, T, dt=dt, snapshots=(), seed=0, z=None, eta=eta, grad=grad):
    """Integrate n realisations at once to time T; return the unwrapped phase profiles at the
    snapshot times and at T, with shape (snapshot, realisation, L).

    eta is the asymmetry of the coupling c(x) = sin(x) + eta (1 - cos(x)); the
    boundary phase gradients are -grad at the left end and +grad at the right.
    """
    z_omega, z_bond = quenched_draws(n) if z is None else z
    omegas = sigma * z_omega
    bonds = np.full((n, L - 1), epsilon)
    if model == 'bond_quenched':
        # Gamma quantiles of the shared normal draws, so the same realisation has
        # the same pattern of strong and weak bonds at every sigma_eps
        k, th = gamma_params(extra)
        bonds = gamma_dist.ppf(ndtr(z_bond), k, scale=th)
        bonds *= epsilon / bonds.mean(axis=1, keepdims=True)
    sig_d = extra if model == 'freq_noise' else 0.0
    redraw = gamma_params(extra) if model == 'bond_redraw' else None

    rng = np.random.default_rng([seed, model_ids[model],
                                 int(round(sigma * 1e4)), int(round(extra * 1e4))])
    boundary = epsilon * (np.sin(grad) + eta * (1 - np.cos(grad)))   # ghost bonds at both ends (mean epsilon)
    theta = np.zeros((n, L))
    n_steps = int(round(T / dt))
    snap_steps = {int(round(t / dt)): t for t in snapshots}
    out = []
    sq = np.sqrt(dt)
    for step in range(1, n_steps + 1):
        d = theta[:, 1:] - theta[:, :-1]          # bond b joins sites b and b+1
        sn = np.sin(d)
        cs = eta * (1 - np.cos(d))
        b = bonds if redraw is None else rng.gamma(*redraw, size=(n, L - 1))
        fwd = b * (sn + cs)                        # on site b from site b+1:  eps_b c(d_b)
        bwd = b * (cs - sn)                        # on site b+1 from site b:  eps_b c(-d_b)
        rhs = omegas.copy()
        rhs[:, :-1] += fwd
        rhs[:, 1:] += bwd
        rhs[:, 0] += boundary
        rhs[:, -1] += boundary
        theta += dt * rhs
        if sig_d:
            theta += sq * sig_d * rng.normal(size=(n, L))
        if step in snap_steps or step == n_steps:
            out.append(unwrap(theta))
    assert np.all(np.isfinite(out[-1])), (model, sigma, extra)
    return np.stack(out)


def unwrap(theta):
    """Phases mod 2pi, made continuous along x as for the data (utils.shift)."""
    out = theta % (2 * np.pi)
    for row in out:
        shift(row)
    return out
