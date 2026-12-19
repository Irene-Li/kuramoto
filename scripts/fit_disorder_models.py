"""Which extra disorder best explains the spatial phase spectrum of the data?

Starting point: the SK model with quenched spatial disorder in the intrinsic
frequencies (sigma). We add ONE extra source of disorder and fit it to the
spatial spectrum of the phase along the tubules:

    data:  each tubule segment (stage -> phase, unwrap, average over 50 points),
           minus the straight line through its two end points, then |theta_k|;
           binned onto the k-grid of L = 200 and averaged per bin
    model: the same for the final snapshot (t = T), averaged over realisations
    score: error of log |theta_k|   E = sum_k (log model_k - log data_k)^2

Why the end-point line is removed: a segment whose two ends do not match has,
for the FFT, a jump where it wraps around, and that jump alone gives
|theta_k| ~ 1/k at all k. With only the mean removed (as in
notebooks/inference/matching_with_data.ipynb) every model gives the same 1/k
line and the fit only matches its height. Why the log: the amplitudes span
three decades, so a square error of |theta_k| only sees the lowest 2-3 modes.
--mean-only and --linear-error switch back to the previous fit.

The best-fit point of each model is then re-simulated with n_check fresh
realisations (new quenched draws and noise), so the comparison of the models
is not biased by having picked the best grid point on the same realisations.

Models (eta = -0.44, epsilon = 1, grad = 1.3 fixed as in the paper):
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
(= 0.01 here). Their grid stops at sigma_eps = 2: beyond that the Gamma tail
gives bonds with dt * epsilon_b > 1 over a run, and the Euler step overshoots.

The equations are those of src/kuramoto.py, integrated for many realisations
at once (array of shape (realisations, L)) for speed. The phase profiles are
saved, so the spectrum can be recomputed without simulating.

Run (from any folder):
      python scripts/fit_disorder_models.py [--T 1e4] [--n 24]   (simulate + fit + plot)
      add --plot to refit and plot from saved data without simulating
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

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


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


L = 200
T = float(arg('--T', 1e4))
dt = 1e-2
n_real = int(arg('--n', 24))       # realisations per parameter point
snapshot_times = (T / 2,)          # extra snapshot, to check convergence
detrend = '--mean-only' not in sys.argv
log_fit = '--linear-error' not in sys.argv

sigmas = [0.03, 0.05, 0.07, 0.09, 0.12, 0.15, 0.2, 0.3]
models = {
    # name: (label of the extra parameter, its values)
    'sigma':         (None, [0.0]),
    'freq_noise':    (r'$\sigma_d$', [0.1, 0.2, 0.3, 0.4, 0.45, 0.5]),
    'bond_quenched': (r'$\sigma_\epsilon$', [0.1, 0.2, 0.4, 0.7, 1.0, 1.5]),
    'bond_redraw':   (r'$\sigma_\epsilon$', [0.3, 0.6, 1.0, 1.5, 2.0]),
}
model_sigmas = {m: sigmas for m in models}

n_check = 96                       # fresh realisations at each model's best fit
n_chunk = 24
# fixed per-model ids for the random streams, so a model's results do not
# change when other models are added or removed
model_ids = {'sigma': 1, 'freq_noise': 2, 'bond_quenched': 3, 'bond_redraw': 5}
tag = '' if (T, n_real) == (1e4, 24) else f'_T={int(T)}_n={n_real}'
data_file = f'Sims/fit_disorder_profiles{tag}.npz'
check_file = f'Sims/fit_disorder_profiles_check{tag}.npz'
fig_file = f'Figures/fit_disorder_models{tag}'


# ---------------------------------------------------------------- spectra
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


def spectrum(theta, detrend=None):
    """|theta_k| (k > 0) of an unwrapped phase profile.

    detrend=True removes the straight line through the end points first;
    detrend=False removes only the mean (the raw spectrum). Default: the global setting.
    """
    theta = np.asarray(theta, dtype=float)
    if globals()['detrend'] if detrend is None else detrend:
        theta = theta - (theta[0] + (theta[-1] - theta[0]) * np.linspace(0, 1, len(theta)))
    theta = theta - np.mean(theta)
    return np.fft.rfftfreq(len(theta))[1:], np.abs(np.fft.rfft(theta))[1:]


def data_spectrum(detrend=None):
    """Mean and std of |theta_k| per k-bin of an L = 200 grid (as in the notebook)."""
    mfreq = np.fft.rfftfreq(L)[1:]
    dk = mfreq[2] / 2
    bins = np.append(mfreq, mfreq[-1] + dk) - dk / 2
    idx, amp = [], []
    for theta in segment_phases():
        f, a = spectrum(theta, detrend)
        idx.extend(np.digitize(f, bins))
        amp.extend(a)
    idx, amp = np.array(idx), np.array(amp)
    keys = np.unique(idx)
    assert len(keys) == len(mfreq), (len(keys), len(mfreq))
    return (mfreq, np.array([amp[idx == k].mean() for k in keys]),
            np.array([amp[idx == k].std() for k in keys]))


def spectra(profiles, detrend=None):
    """|theta_k| of every profile; profiles has shape (..., L)."""
    P = profiles.reshape(-1, profiles.shape[-1])
    return np.array([spectrum(p, detrend)[1] for p in P]).reshape(*profiles.shape[:-1], -1)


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


def simulate(model, sigma, extra, n=n_real, T=T, dt=dt, snapshots=snapshot_times, seed=0,
             z=None, eta=eta, grad=grad, sig_d=0.0):
    """Integrate n realisations at once; return the unwrapped phase profiles at the snapshot times and T.

    sig_d adds spatio-temporal frequency noise to a model that has none of its
    own (e.g. a small noise floor on quenched bonds); for 'freq_noise' the
    noise is extra.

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
    sig_d = extra if model == 'freq_noise' else sig_d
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
    return np.stack(out)                           # (snapshot, realisation, L)


def unwrap(theta):
    """Phases mod 2pi, made continuous along x as for the data (utils.shift)."""
    out = theta % (2 * np.pi)
    for row in out:
        shift(row)
    return out


# ---------------------------------------------------------------- run all
def jobs():
    return [(name, sg, ex) for name, (_, extras) in models.items()
            for sg in model_sigmas[name] for ex in extras]


def run_job(job):
    return simulate(*job).astype(np.float32)       # (snapshot, realisation, L)


def load(file):
    if not os.path.exists(file):
        return {}
    f = np.load(file)
    return {(str(m), float(s), float(e)): a for m, s, e, a in
            zip(f['names'], f['sigmas'], f['extras'], f['profiles'])}


def save(file, saved):
    keys = list(saved)
    os.makedirs('Sims', exist_ok=True)
    np.savez_compressed(file, profiles=np.array([saved[j] for j in keys]),
                        names=[j[0] for j in keys], sigmas=[j[1] for j in keys],
                        extras=[j[2] for j in keys])


def run_all(simulate_missing=True):
    """Phase profiles of every grid point, shape (job, snapshot, realisation, L)."""
    js = jobs()
    saved = load(data_file)
    todo = [j for j in js if j not in saved]
    print(f'{len(js) - len(todo)} grid points reused from {data_file}, {len(todo)} to simulate')
    if todo and simulate_missing:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            for i, a in enumerate(pool.map(run_job, todo)):
                saved[todo[i]] = a
                print(f'{i + 1}/{len(todo)}  {todo[i]}', flush=True)
        save(data_file, saved)
    return js, np.array([saved[j] for j in js])


def run_check_job(job):
    """n_chunk fresh realisations (new quenched draws and noise) at one parameter point."""
    name, sg, ex, chunk = job
    zo, zb = quenched_draws(n_check, seed0=1)
    sl = slice(chunk * n_chunk, (chunk + 1) * n_chunk)
    snaps = simulate(name, sg, ex, n=n_chunk, snapshots=(), seed=100 + chunk, z=(zo[sl], zb[sl]))
    return snaps[-1].astype(np.float32)


def run_check(best):
    """Fresh realisations at each model's best-fit point, independent of the fit."""
    saved = load(check_file)
    todo = [b for b in best if b not in saved]
    js = [(*b, c) for b in todo for c in range(n_check // n_chunk)]
    if js:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            out = list(pool.map(run_check_job, js))
        n = n_check // n_chunk
        for i, b in enumerate(todo):
            saved[b] = np.concatenate(out[i * n:(i + 1) * n])
        save(check_file, saved)
    return {b: saved[b] for b in best}


# ---------------------------------------------------------------- fit
def square_error(model_k, data_k):
    return np.sum((model_k - data_k) ** 2, axis=-1)


def log_error(model_k, data_k):
    return np.sum((np.log(model_k) - np.log(data_k)) ** 2, axis=-1)


error = log_error if log_fit else square_error
error_label = r'error of $\log|\theta_k|$' if log_fit else 'square error'


def fit(js, amps, data_k, n_boot=2000, err=None, snapshot=-1, rng_seed=0):
    """Best grid point of each model, and a bootstrap of the best score over realisations.

    amps: |theta_k|, shape (job, snapshot, realisation, k). The bootstrap
    resamples the realisations (the same resample for every grid point and
    model, so the comparison is paired) and re-takes the minimum over each
    model's grid, so it includes the selection of the best grid point.
    """
    err = err or error
    A = amps[:, snapshot]                                  # (job, realisation, k)
    names = np.array([j[0] for j in js])
    score = err(A.mean(1), data_k)
    rng = np.random.default_rng(rng_seed)
    boot = {m: [] for m in models}
    for _ in range(n_boot):
        r = rng.integers(0, A.shape[1], A.shape[1])
        sb = err(A[:, r].mean(1), data_k)
        for m in models:
            boot[m].append(sb[names == m].min())
    res = {}
    for m in models:
        idx = np.where(names == m)[0]
        best = idx[np.argmin(score[idx])]
        res[m] = dict(job=js[best], score=score[best], boot=np.array(boot[m]),
                      spectrum=A[best].mean(0), idx=idx, scores=score[idx])
    return res


def best_fits(js, amps, data_k):
    res = fit(js, amps, data_k, n_boot=1)
    return [res[m]['job'] for m in models]


def check_scores(check, data_k, n_boot=4000, rng_seed=1):
    """Error at each best-fit point from the fresh realisations, with a paired bootstrap."""
    rng = np.random.default_rng(rng_seed)
    boots = [rng.integers(0, n_check, n_check) for _ in range(n_boot)]
    out = {}
    for b, P in check.items():
        A = spectra(P)
        out[b[0]] = dict(job=b, score=error(A.mean(0), data_k), spectrum=A.mean(0),
                         boot=np.array([error(A[r].mean(0), data_k) for r in boots]))
    return out


def report(js, amps, data_k):
    for err, label in [(log_error, 'error of log |theta_k|'), (square_error, 'square error of |theta_k|')]:
        res = fit(js, amps, data_k, err=err)
        print(f'\n== grid fit, {label}' + (' (used)' if err is error else ' (check)'))
        print(f'{"model":>14s} {"sigma":>6s} {"extra":>6s} {"best":>10s} {"boot 95% CI":>23s}  P(beats freq_noise)')
        for m, r in res.items():
            lo, hi = np.percentile(r['boot'], [2.5, 97.5])
            p = np.mean(r['boot'] < res['freq_noise']['boot'])
            print(f'{m:>14s} {r["job"][1]:6.2f} {r["job"][2]:6.2f} {r["score"]:10.4g} '
                  f'[{lo:10.4g}, {hi:10.4g}]  {p:.3f}')
    res5 = fit(js, amps, data_k, snapshot=0, n_boot=1)
    print(f'\nbest fit from the t = {T / 2:g} snapshot instead of t = {T:g}:')
    for m, r in res5.items():
        print(f'{m:>14s} {r["job"][1]:6.2f} {r["job"][2]:6.2f} {r["score"]:10.4g}')


def report_check(chk):
    print(f'\n== {error.__name__} at the best fit, from {n_check} fresh realisations')
    print(f'{"model":>14s} {"sigma":>6s} {"extra":>6s} {"error":>10s} {"boot 95% CI":>23s}  P(beats freq_noise)')
    for m, r in chk.items():
        lo, hi = np.percentile(r['boot'], [2.5, 97.5])
        p = np.mean(r['boot'] < chk['freq_noise']['boot'])
        print(f'{m:>14s} {r["job"][1]:6.3g} {r["job"][2]:6.3g} {r["score"]:10.4g} '
              f'[{lo:10.4g}, {hi:10.4g}]  {p:.3f}')


# ---------------------------------------------------------------- plot
def plot(js, amps, chk, k, data_k, data_std):
    import matplotlib.pyplot as plt
    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    dx = 0.66
    res = fit(js, amps, data_k)
    titles = {'sigma': r'quenched $\omega$ only',
              'freq_noise': r'+ spatio-temporal $\omega$ noise',
              'bond_quenched': r'+ quenched bonds',
              'bond_redraw': r'+ bonds re-drawn every $dt$'}
    colors = dict(zip(models, plt.cm.tab10.colors))

    two = [m for m in models if m != 'sigma']
    fig = plt.figure(figsize=(16, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, len(two))
    ax = fig.add_subplot(gs[0, :2])
    ax.fill_between(k / dx, np.maximum(data_k - data_std, 1e-2), data_k + data_std, color='0.85')
    ax.plot(k / dx, data_k, 'k', lw=2, label='data')
    for m, r in chk.items():
        _, sg, ex = r['job']
        ax.plot(k / dx, r['spectrum'], color=colors[m],
                label=f'{titles[m]}: $\\sigma$={sg:g}' + ('' if m == 'sigma' else f', {models[m][0]}={ex:g}'))
    ax.set(xscale='log', yscale='log', xlabel=r'$k$ / mm$^{-1}$',
           ylabel=r'$\langle|\theta_k|\rangle$' + (' (end-point line removed)' if detrend else ''),
           title=f'best fit of each model ({n_check} fresh realisations)')
    ax.legend(fontsize=9)

    ax = fig.add_subplot(gs[0, 2:])
    names = list(models)
    for i, m in enumerate(names):
        parts = ax.violinplot(chk[m]['boot'], positions=[i], showextrema=False)
        for pc in parts['bodies']:
            pc.set_facecolor(colors[m])
        ax.plot(i, chk[m]['score'], 'o', color=colors[m])
    ax.set_xticks(range(len(names)), [titles[m] for m in names], rotation=20, ha='right')
    ax.set_ylim(bottom=0)
    ax.set(ylabel=f'{error_label} at best fit',
           title=f'{error_label} at each best fit\n({n_check} fresh realisations; violin: bootstrap)')

    for j, m in enumerate(two):
        ax = fig.add_subplot(gs[1, j])
        extras = models[m][1]
        sg_grid = model_sigmas[m]
        S = res[m]['scores'].reshape(len(sg_grid), len(extras))
        im = ax.imshow(np.log10(S), origin='lower', cmap='inferno_r', aspect='auto')
        ax.set_xticks(range(len(extras)), [f'{e:g}' for e in extras],
                      rotation=90 if len(extras) > 8 else 0)
        ax.set_yticks(range(len(sg_grid)), [f'{s:g}' for s in sg_grid])
        ax.set(xlabel=models[m][0], ylabel=r'$\sigma$', title=titles[m])
        i0, j0 = np.unravel_index(np.argmin(S), S.shape)
        ax.plot(j0, i0, 'c*', ms=12)
        fig.colorbar(im, ax=ax, label=r'$\log_{10}$ ' + error_label, shrink=0.8)
    fig.savefig(fig_file + '.png', dpi=150)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.{png,pdf}')


def load_fit(simulate_missing=False):
    """Grid, |theta_k| of every grid point, and the data spectrum."""
    k, data_k, data_std = data_spectrum()
    js, profiles = run_all(simulate_missing)
    return js, spectra(profiles), k, data_k, data_std


if __name__ == '__main__':
    if '--data' in sys.argv:
        k, m, s = data_spectrum()
        print(len(k), m[:10], s[:10])
        sys.exit()
    js, amps, k, data_k, data_std = load_fit(simulate_missing='--plot' not in sys.argv)
    report(js, amps, data_k)
    chk = check_scores(run_check(best_fits(js, amps, data_k)), data_k)
    report_check(chk)
    plot(js, amps, chk, k, data_k, data_std)
