"""Error on S(r) against eta, with all other parameters fixed at a best fit.

For one model and one (sigma, extra) -- the best fit found at eta = -0.44 by
scripts/fit_stage2_components.py and scripts/fit_stage2_more_samples.py -- eta is
varied and every value is scored on the structure function S(r) with --n + --more
(50 + 50) realisations. The two sets of realisations use the same quenched draws
and noise seeds as the scan and as fit_stage2_more_samples.py, so the point at
eta = -0.44 is the one of the contour plot.

The profiles are kept in Sims/fit_eta_scan_<tag>.npz and reused.

Run (from any folder):
      python scripts/fit_eta_scan.py --model freq_noise --sigma 0.11 --extra 0.525
             [--etas -1.4,...,0.44] [--g 1.3] [--T 5e3] [--n 50] [--more 50]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


T = float(arg('--T', 5e3))
n_real = int(arg('--n', 50))
n_more = int(arg('--more', 50))
grad = float(arg('--g', 1.3))
model = arg('--model', 'freq_noise')
sigma = float(arg('--sigma', 0.11))
extra = float(arg('--extra', 0.525))
eta_fit = float(arg('--eta_fit', -0.44))             # the eta at which (sigma, extra) were fitted
etas = [float(e) for e in arg('--etas', '-1.4,-1.2,-1,-0.9,-0.8,-0.7,-0.6,-0.5,-0.44,-0.3,-0.22,-0.15,-0.08,0,'
                                        '0.15,0.3,0.44').split(',')]
# fit_disorder_models reads its own options from argv: hide ours while it is imported, then put
# them back, because the worker processes read this script's options from argv again
argv, sys.argv = sys.argv, sys.argv[:1]
import fit_disorder_models as fdm                                    # noqa: E402
sys.argv = argv

titles = {'freq_noise': r'quenched $\omega$ + spatio-temporal $\omega$ noise',
          'bond_quenched': r'quenched $\omega$ + quenched bonds'}
extra_label = {'freq_noise': r'$\sigma_d$', 'bond_quenched': r'$\sigma_\epsilon$'}
tag = f'{model}_sigma={sigma:g}_extra={extra:g}_g={grad:g}_T={int(T)}_n={n_real}+{n_more}'
sim_file = f'Sims/fit_eta_scan_{tag}.npz'


def run(job):
    eta, kind = job
    if kind == 0:                              # as in the scan (scripts/fit_stage2_components.py)
        p = fdm.simulate(model, sigma, extra, n=n_real, T=T, snapshots=(), eta=eta, grad=grad)
    else:                                      # as in scripts/fit_stage2_more_samples.py
        p = fdm.simulate(model, sigma, extra, n=n_more, T=T, snapshots=(), seed=200,
                         z=fdm.quenched_draws(n_more, seed0=2), eta=eta, grad=grad)
    return p[-1].astype(np.float32)


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    data_S, data_err = fdm.data_structure()
    done = {}
    if os.path.exists(sim_file):
        f = np.load(sim_file)
        for k in (0, 1):
            done.update({(round(float(e), 4), k): p for e, p in zip(f[f'etas{k}'], f[f'profiles{k}'])})
    todo = [(round(e, 4), k) for e in etas for k in (0, 1) if (round(e, 4), k) not in done]
    print(f'{len(etas)} values of eta, {len(todo)} sets of realisations to simulate', flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
            for j, p in zip(todo, pool.map(run, todo)):
                done[j] = p
        sets = {k: sorted(j for j in done if j[1] == k) for k in (0, 1)}
        np.savez_compressed(sim_file, **{f'etas{k}': [j[0] for j in sets[k]] for k in (0, 1)},
                            **{f'profiles{k}': np.array([done[j] for j in sets[k]]) for k in (0, 1)})

    rng = np.random.default_rng(1)
    rows = []
    for e in sorted(etas):
        with np.errstate(all='ignore'):
            S = np.concatenate([fdm.structure(np.asarray(done[(round(e, 4), k)], float)) for k in (0, 1)])
            err = float(fdm.structure_error(S.mean(0), data_S, data_err))
            idx = rng.integers(0, len(S), (2000, len(S)))
            boot = np.array([fdm.structure_error(S[i].mean(0), data_S, data_err) for i in idx])
        rows.append((e, err, np.percentile(boot, 16), np.percentile(boot, 84), boot.std()))
    rows = np.array(rows)
    print(f'\n{model}, sigma = {sigma:g}, extra = {extra:g}, g = {grad:g}, T = {T:g}: '
          f'error on S(r), {n_real + n_more} realisations')
    print(f'{"eta":>7s} {"error":>8s}   bootstrap 16-84%')
    for e, err, lo, hi, sd in rows:
        print(f'{e:7g} {err:8.1f}   {lo:7.1f} - {hi:7.1f}')

    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    ax.errorbar(rows[:, 0], rows[:, 1], yerr=[np.clip(rows[:, 1] - rows[:, 2], 0, None),
                                              np.clip(rows[:, 3] - rows[:, 1], 0, None)],
                marker='o', ms=5, lw=1.5, capsize=2, color='C0')
    ax.axvline(eta_fit, color='0.4', lw=1, ls='--')
    ax.text(eta_fit, 0.97, rf' $\eta_\mathrm{{SK}}$ = {eta_fit:g}', transform=ax.get_xaxis_transform(),
            va='top', ha='left', fontsize=11, color='0.3')
    ax.set(yscale='log', xlabel=r'$\eta$', ylabel=r'error on $S(r)$',
           title=titles[model] + '\n' + rf'$\sigma$ = {sigma:g}, {extra_label[model]} = {extra:g}, $g$ = {grad:g}')
    fig_file = f'Figures/fit_eta_scan_{tag}'
    fig.savefig(fig_file + '.png', dpi=200)
    fig.savefig(fig_file + '.pdf')
    print('saved', fig_file + '.png')
