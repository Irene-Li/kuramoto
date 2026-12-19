"""Amplitude and period of the RA oscillations against the feedback strengths mu and nu.

The delay equation of the RA model (density_field_model of src/sto_density.py),

    d(phi)/dt = mu h(phi(t - tau)) + nu [1 - h(phi(t - tau - xi))] - kappa phi,

is integrated for every (mu, nu) on a grid around mu = nu = 1.2, with the delays
kept at the values used in the supplement (tau = 2 x 8.6, xi = 8.6 / 2), kappa = 1
and n = 8. Two figures, in the style of the (tau, xi) maps of the supplement
(Figures/2d_map.pdf and Figures/period.pdf):

    Figures/ra_amplitude_mu_nu_<lo>-<hi>.{pdf,png}   peak-to-peak amplitude of the oscillation
    Figures/ra_period_mu_nu_<lo>-<hi>.{pdf,png}      its period

The oscillation has branches with T close to tau / 2 (as at mu = nu = 1.2), close to tau, and
of several tau. On a range where the second branch is small (the default), the period map shows
T in days on the first branch only, where it varies very little, and hatches the rest; on a wider
range (--lo 0.4) it shows T in days on all branches, on a logarithmic grey scale.

The period is the mean time between upward crossings of the mean over the last
--window (500) time units, which resolves changes far smaller than the frequency
bins of a Fourier transform of the same window.

The results are kept in Sims/ra_mu_nu_<tag>.npz and reused.

With --traces, the time course of the RA concentration is drawn instead
(Figures/ra_traces.{pdf,png}) for the --cases mu:nu:psi0 (psi0: initial concentration).
The default cases are mu = nu = 1.2, which settles on the oscillation with T close to
tau / 2, and mu = nu = 1, which settles on the one with T close to tau.

Run (from any folder):
      python scripts/ra_period_mu_nu.py [--lo 1.0] [--hi 1.4] [--N 41] [--T 2000] [--psi0 1.2]
      python scripts/ra_period_mu_nu.py --traces [--cases 1.2:1.2:1.2,1:1:1.2]
"""
import os
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from sto_density import density_field_model  # noqa: E402


def arg(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


lo, hi, N = arg('--lo', 1.0), arg('--hi', 1.4), arg('--N', 41)
T, window, psi0 = arg('--T', 2000.0), arg('--window', 500.0), arg('--psi0', 1.2)
kappa, n, tau, xi = 1, 8, 8.6 * 2, 8.6 / 2
dt, per_unit, noise = 1e-2, 10, 1e-3          # Euler step; samples kept per time unit; noise on the initial history
tag = f'lo={lo:g}_hi={hi:g}_N={N}_T={T:g}_psi0={psi0:g}'
sim_file = f'Sims/ra_mu_nu_{tag}.npz'


def period_amplitude(psi):
    """Period (nan if there is no regular oscillation) and peak-to-peak amplitude of a time series."""
    amp = psi.max() - psi.min()
    y = psi - psi.mean()
    up = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    if amp < 1e-2 or len(up) < 8:
        return np.nan, amp
    t = (up + y[up] / (y[up] - y[up + 1])) / per_unit      # crossing times, interpolated
    for k in range(1, 7):                                   # a waveform may cross its mean k times per period
        d = t[k:] - t[:-k]
        if len(d) > 2 and d.std() < 5e-3 * d.mean():
            return d.mean(), amp
    return np.nan, amp


def run(job):
    mu, nu = job
    np.random.seed(0)
    m = density_field_model(mu, nu, kappa, n, tau, xi)
    m.initialise(T, dt, int(T * per_unit), psi0, noise)
    m.evolve()
    return period_amplitude(m.psi[-int(window * per_unit):, 0])


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if '--traces' in sys.argv:
        plt.rc('font', size=15)
        plt.rc('text', usetex=True)
        cases = [tuple(float(v) for v in c.split(':')) for c in arg('--cases', '1.2:1.2:1.2,1:1:1.2').split(',')]
        early, late = 150, 100                                # days shown at the start and at the end
        fig, axes = plt.subplots(len(cases), 2, figsize=(12, 3.2 * len(cases)), sharey=True, squeeze=False)
        for row, (mu, nu, start) in zip(axes, cases):
            np.random.seed(0)
            m = density_field_model(mu, nu, kappa, n, tau, xi)
            m.initialise(T, dt, int(T * per_unit), start, noise)
            m.evolve()
            psi = m.psi[:, 0]
            t = np.arange(len(psi)) / per_unit
            T_osc = period_amplitude(psi[-int(window * per_unit):])[0]
            row[0].plot(t[:early * per_unit], psi[:early * per_unit], 'k')
            row[1].plot(t[-late * per_unit:], psi[-late * per_unit:], 'k')
            row[0].set_xlim([0, early])
            row[1].set_xlim([T - late, T])
            row[0].set_ylabel('RA conc.')
            row[0].set_title(r'$\mu = {:g}$, $\nu = {:g}$ (initial concentration ${:g}$)'.format(mu, nu, start), fontsize=15)
            row[1].set_title(r'$T = {:.2f}$ days $= {:.2f}\,\tau$'.format(T_osc, T_osc / tau), fontsize=15)
            print(f'mu = {mu:g}, nu = {nu:g}, psi0 = {start:g}: period {T_osc:.3f} days = {T_osc / tau:.3f} tau, amplitude {psi[-5000:].max() - psi[-5000:].min():.2f}')
        for ax in axes[-1]:
            ax.set_xlabel(r'$t$/days')
        plt.tight_layout()
        plt.savefig('Figures/ra_traces.pdf')
        plt.savefig('Figures/ra_traces.png', dpi=200)
        print('saved Figures/ra_traces.png')
        sys.exit()
    values = np.linspace(lo, hi, N)
    if os.path.exists(sim_file):
        f = np.load(sim_file)
        period, amp = f['period'], f['amp']
    else:
        jobs = [(mu, nu) for mu in values for nu in values]
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            res = np.array(list(pool.map(run, jobs, chunksize=8))).reshape(N, N, 2)
        period, amp = res[:, :, 0], res[:, :, 1]              # rows: mu, columns: nu
        os.makedirs('Sims', exist_ok=True)
        np.savez(sim_file, period=period, amp=amp, mus=values, nus=values)

    osc = np.isfinite(period)
    print(f'{osc.mean():.0%} of the grid oscillates regularly; period from {np.nanmin(period):.3f} to {np.nanmax(period):.3f}')
    i0 = int(np.argmin(np.abs(values - 1.2)))
    print(f'at mu = nu = {values[i0]:g}: period {period[i0, i0]:.4f}, amplitude {amp[i0, i0]:.3f}')
    for name, p in (('along mu (nu = 1.2)', period[:, i0]), ('along nu (mu = 1.2)', period[i0, :])):
        print(name, ' '.join(f'{v:g}:{q:.3f}' for v, q in zip(values[::max(N // 16, 1)], p[::max(N // 16, 1)])))

    from scipy.ndimage import distance_transform_edt
    from matplotlib.colors import LogNorm
    plt.rc('font', size=18)
    plt.rc('text', usetex=True)
    dead = amp < 0.5 * np.median(amp[osc])                  # no oscillation (or one that is still decaying)
    edge = np.zeros_like(dead)                              # grid points next to these have not settled either
    edge[1:, :] |= dead[:-1, :]
    edge[:-1, :] |= dead[1:, :]
    edge[:, 1:] |= dead[:, :-1]
    edge[:, :-1] |= dead[:, 1:]
    dead |= edge
    ratio = period / tau
    half = osc & ~dead & (ratio < 0.75)                     # the branch of mu = nu = 1.2: T close to tau / 2
    one = osc & ~dead & (ratio >= 0.75) & (ratio < 1.5)     # T close to tau
    slow = osc & ~dead & (ratio >= 1.5)                     # T of several tau
    wide = one.mean() > 0.05                                # is the branch with T close to tau a sizeable part of the map?
    name = f'{lo:g}-{hi:g}'

    def label_region(region, text):
        """Write text where the region is widest."""
        if region.sum() < 4:
            return
        depth = distance_transform_edt(np.pad(region, 1))[1:-1, 1:-1]
        i, j = np.unravel_index(depth.argmax(), depth.shape)
        pad = 0.13 * (hi - lo)
        plt.text(np.clip(values[j], lo + pad, hi - pad), np.clip(values[i], lo + pad / 4, hi - pad / 4), text, ha='center',
                 va='center', fontsize=15, bbox=dict(facecolor='white', edgecolor='none', alpha=0.85, pad=2))

    def hatch(region, pattern):
        if region.any():
            plt.contourf(values, values, region.astype(float), levels=[0.5, 1.5], colors='none', hatches=[pattern])

    def finish(kind):
        plt.plot([1.2], [1.2], 'o', color='darkorange', ms=8)
        plt.xlabel(r'$\nu$')
        plt.ylabel(r'$\mu$')
        plt.tight_layout()
        plt.savefig(f'Figures/ra_{kind}_mu_nu_{name}.pdf')
        plt.savefig(f'Figures/ra_{kind}_mu_nu_{name}.png', dpi=200)
        plt.close()

    # amplitude (as Figures/2d_map.pdf)
    plt.figure(figsize=(8, 6))
    plt.contourf(values, values, amp, levels=np.arange(0, np.ceil(amp.max() * 5) / 5 + 0.01, 0.2), cmap='Greys')
    cbar = plt.colorbar(ticks=np.arange(0, amp.max() + 0.5, 0.5))
    cbar.set_label(r'oscillation amplitude')
    label_region(dead, 'no oscillations')
    finish('amplitude')

    # period (as Figures/period.pdf)
    plt.figure(figsize=(8, 6))
    if wide:                                # T in days over every oscillating region, on a logarithmic grey scale
        image = np.ma.masked_where(~(half | one | slow), period)
        plt.contourf(values, values, image, levels=np.geomspace(6, 50, 100), norm=LogNorm(6, 50), cmap='Greys')
        cbar = plt.colorbar(ticks=[10, 20, 30, 40], label=r'$T$/days')
        cbar.ax.set_yticklabels([r'$10$', r'$20$', r'$30$', r'$40$'])
        cbar.ax.minorticks_off()
        for region in (half, one, slow):
            label_region(region, r'$T \approx {:.0f}$'.format(np.median(period[region])) if region.any() else '')
    else:                                   # T in days over the branch of mu = nu = 1.2 only, which varies very little
        image = np.ma.masked_where(~half, period)
        vmin, vmax = image.min(), image.max()
        plt.contourf(values, values, image, levels=np.linspace(vmin, vmax, 100), cmap='Greys')
        plt.colorbar(ticks=np.arange(np.ceil(vmin * 200) / 200, vmax, 0.005), format='%.3f', label=r'$T$/days')
        CS = plt.contour(values, values, image, levels=np.arange(np.ceil(vmin * 250) / 250, vmax, 0.004), colors='darkorange')
        plt.clabel(CS, fmt=lambda x: r'$T = {:.3f}$'.format(x), fontsize=13)
        hatch(one | slow, '///')
        label_region(one | slow, r'$T \approx {:.1f}$'.format(period[one | slow].mean()) if (one | slow).any() else '')
    hatch(dead, '///')
    label_region(dead, 'no oscillations')
    finish('period')
    for text, region in (('T close to tau / 2', half), ('T close to tau', one), ('T of several tau', slow)):
        if region.any():
            print(f'{text}: {region.mean():.0%} of the grid, period {period[region].min():.3f} to {period[region].max():.3f} days '
                  f'({period[region].max() / period[region].min() - 1:.1%})')
    print(f'saved Figures/ra_amplitude_mu_nu_{name}.png and Figures/ra_period_mu_nu_{name}.png')
