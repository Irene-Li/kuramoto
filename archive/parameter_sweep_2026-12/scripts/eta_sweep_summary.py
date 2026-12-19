"""Summary of the stage-2 scans over eta at fixed g, re-scored on fresh realisations.

Reads every scan Sims/fit_stage2_g=<g>_eta=<eta>_T=<T>_n=<n>.npz of
scripts/fit_stage2_components.py (run that first for each eta) and, for each
eta and each of the models

    'sigma'          quenched frequencies only                 (extra = 0)
    'freq_noise'     + spatio-temporal white noise (sigma_d)   (extra = sigma_d)
    'bond_quenched'  + quenched bond strengths (sigma_eps)     (extra = sigma_eps)

present in the scan ('bond_redraw' is ignored):

  1. takes the best point (lowest error on S(r) at t = T over all saved points
     of that model) and flags it when its sigma or extra parameter is the
     smallest or largest value scanned for that model;
  2. re-scores the best point on --check fresh realisations (new quenched
     draws and noise), simulated exactly as the fresh check of
     scripts/stage2_kymographs_violins.py: quenched_draws(n_check, seed0=1),
     chunks of 24 realisations, chunk c with noise seed 100 + c. The best fit on
     the scan realisations is biased low (it was selected on them); the fresh
     error is not. Its uncertainty is the bootstrap over the fresh realisations
     (4000 resamples drawn with default_rng(1), as in that script).

Fresh profiles (float32, at t = T) are kept in one file,
Sims/eta_sweep_fresh_g=<g>_T=<T>_n=<n>.npz, keyed by (eta, model, sigma,
extra): a rerun only simulates what is not there yet, and the file is saved
after each eta. The older files Sims/stage2_best_g=<g>_eta=<eta>_T=<T>_n=<n>.npz
(fresh_<model>, 96 realisations, but without the (sigma, extra) they belong to)
are reused only after a check: the first chunk is simulated at the current
best fit and must match the first 24 saved rows; if not, all chunks are
simulated.

Output: a table (printed and Figures/eta_sweep_g=<g>_T=<T>_n=<n>.csv) and the
figure Figures/eta_sweep_g=<g>_T=<T>_n=<n>.png: error on S(r), best sigma and
best extra parameter against eta.

Run (from any folder):
      python scripts/eta_sweep_summary.py [--T 5e3] [--n 50] [--g 1.3]
      add --plot to summarise and plot what is saved, without simulating
      for tests: --check 96 (fresh realisations), --tag _test (suffix of every
      output file), --etas -0.44,-0.3 (subset of the scans)
"""
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


T = float(arg('--T', 5e3))
n_real = int(arg('--n', 50))
grad = float(arg('--g', 1.3))
plot_only = '--plot' in sys.argv
n_check = int(arg('--check', 96))
out_tag = arg('--tag', '')
only_etas = arg('--etas', None)
sys.argv = sys.argv[:1]               # fit_disorder_models reads its own options from argv
import fit_disorder_models as fdm     # noqa: E402  (also moves to the repository root)

n_chunk = min(24, n_check)            # 24 as in stage2_kymographs_violins.py
assert n_check % n_chunk == 0, '--check must be a multiple of 24 (or below 24)'
n_boot, boot_seed = 4000, 1           # as in stage2_kymographs_violins.py
order = ['sigma', 'freq_noise', 'bond_quenched']
titles = {'sigma': r'quenched $\omega$ only', 'freq_noise': r'+ spatio-temporal $\omega$ noise',
          'bond_quenched': r'+ quenched bonds', 'bond_redraw': r'+ bonds re-drawn every $dt$'}
extra_label = {'freq_noise': r'$\sigma_d$', 'bond_quenched': r'$\sigma_\epsilon$'}

tag = f'g={grad:g}_T={int(T)}_n={n_real}'
scan_glob = f'Sims/fit_stage2_g={grad:g}_eta=*_T={int(T)}_n={n_real}.npz'
scan_re = re.compile(rf'fit_stage2_g={re.escape(f"{grad:g}")}_eta=(.+)_T={int(T)}_n={n_real}\.npz$')
fresh_file = f'Sims/eta_sweep_fresh_{tag}{out_tag}.npz'
csv_file = f'Figures/eta_sweep_{tag}{out_tag}.csv'
fig_file = f'Figures/eta_sweep_{tag}{out_tag}.png'


def old_file(eta):
    return f'Sims/stage2_best_g={grad:g}_eta={eta:g}_T={int(T)}_n={n_real}.npz'


def key(eta, m, sg, ex):
    # rounded, so keys built from file names and from saved floats compare equal
    return (round(float(eta), 6), str(m), round(float(sg), 6), round(float(ex), 6))


# ---------------------------------------------------------------- simulation
def run(args):
    # everything is passed in: the worker processes do not see the command-line options.
    # Identical to the 'check' branch of stage2_kymographs_violins.run.
    (name, sg, ex), chunk, n_check, n_chunk, T, eta, grad = args
    zo, zb = fdm.quenched_draws(n_check, seed0=1)
    sl = slice(chunk * n_chunk, (chunk + 1) * n_chunk)
    return fdm.simulate(name, sg, ex, n=n_chunk, T=T, snapshots=(), seed=100 + chunk,
                        z=(zo[sl], zb[sl]), eta=eta, grad=grad)[-1].astype(np.float32)


def load_fresh():
    if not os.path.exists(fresh_file):
        return {}, {}
    f = np.load(fresh_file)
    keys = [key(*k) for k in zip(f['etas'], f['names'], f['sigmas'], f['extras'])]
    if f['profiles'].shape[1] != n_check:
        raise SystemExit(f'{fresh_file} has {f["profiles"].shape[1]} realisations per entry, '
                         f'not --check {n_check}')
    return dict(zip(keys, f['profiles'])), dict(zip(keys, (str(s) for s in f['sources'])))


def save_fresh(fresh, sources):
    keys = sorted(fresh)
    os.makedirs('Sims', exist_ok=True)
    tmp = fresh_file[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, profiles=np.array([fresh[k] for k in keys], dtype=np.float32),
                        etas=[k[0] for k in keys], names=[k[1] for k in keys],
                        sigmas=[k[2] for k in keys], extras=[k[3] for k in keys],
                        sources=[sources[k] for k in keys])
    os.replace(tmp, fresh_file)       # an interrupted save leaves the previous file intact


def old_fresh(eta, m):
    """fresh_<m> of the older stage2_best file for this eta, if it has n_check rows."""
    fn = old_file(eta)
    if not os.path.exists(fn):
        return None
    f = np.load(fn)
    if f'fresh_{m}' not in f.files or f[f'fresh_{m}'].shape != (n_check, fdm.L):
        return None
    return f[f'fresh_{m}'].astype(np.float32)


def run_fresh(best, fresh, sources):
    """Simulate the fresh realisations at every best fit not yet in `fresh`; save after each eta."""
    n = n_check // n_chunk
    todo = [b for b in best if b not in fresh]
    print(f'\nfresh re-score: {len(best) - len(todo)} best fits reused from {fresh_file}, '
          f'{len(todo)} to do', flush=True)
    if not todo:
        return
    chunks = {b: {} for b in todo}          # best fit -> {chunk: profiles}
    old = {b: old_fresh(b[0], b[1]) for b in todo}
    old = {b: a for b, a in old.items() if a is not None}
    by_eta = {}
    for b in todo:
        by_eta.setdefault(b[0], []).append(b)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        def submit(b, c):
            f = pool.submit(run, ((b[1], b[2], b[3]), c, n_check, n_chunk, T, b[0], grad))
            futs[f] = (b, c)

        futs = {}
        for b in old:                      # verification chunks first
            submit(b, 0)
        for b in todo:
            if b not in old:
                for c in range(n):
                    submit(b, c)
        done_etas = set()
        while futs:
            f = next(as_completed(futs))
            b, c = futs.pop(f)
            chunks[b][c] = f.result()
            if b in old and c == 0:
                ok = np.allclose(chunks[b][0], old[b][:n_chunk], rtol=1e-5, atol=1e-4)
                if ok:
                    fresh[b] = old[b]
                    sources[b] = 'imported'
                    print(f'  {b}: first {n_chunk} rows of {old_file(b[0])} match a fresh '
                          f'simulation -> imported its {n_check} realisations', flush=True)
                else:
                    d = np.max(np.abs(chunks[b][0] - old[b][:n_chunk]))
                    print(f'  {b}: {old_file(b[0])} does NOT match (max |diff| = {d:.3g}) '
                          f'-> simulating all {n} chunks', flush=True)
                    for c2 in range(1, n):
                        submit(b, c2)
            if b not in fresh and len(chunks[b]) == n:
                fresh[b] = np.concatenate([chunks[b][i] for i in range(n)])
                sources[b] = 'simulated'
                print(f'  {b}: simulated', flush=True)
            for eta, bs in by_eta.items():
                if eta not in done_etas and all(x in fresh for x in bs):
                    done_etas.add(eta)
                    save_fresh(fresh, sources)
                    print(f'  eta = {eta:g} done, saved {fresh_file}', flush=True)


# ---------------------------------------------------------------- scoring
def score(p, data_S, data_err):
    """Error on S(r) of the mean S over realisations (as fit_stage2_components.score)."""
    with np.errstate(all='ignore'):
        e = float(fdm.structure_error(fdm.structure(p).mean(0), data_S, data_err))
    return e if np.isfinite(e) else np.inf


def scan_rows(data_S, data_err):
    files = {}
    for fn in glob.glob(scan_glob):
        mt = scan_re.search(os.path.basename(fn))
        if mt:
            files[float(mt.group(1))] = fn
    if only_etas:
        want = {f'{float(e):g}' for e in only_etas.split(',')}
        files = {e: fn for e, fn in files.items() if f'{e:g}' in want}
    print(f'{len(files)} scans found: {scan_glob}', flush=True)
    rows = []
    for eta in sorted(files):
        f = np.load(files[eta])
        names = np.array([str(m) for m in f['names']])
        P = f['profiles']
        for m in order:
            idx = np.where(names == m)[0]
            if not len(idx):
                continue
            err = np.array([score(P[i, -1], data_S, data_err) for i in idx])
            b = idx[np.argmin(err)]
            sg, ex = float(f['sigmas'][b]), float(f['extras'][b])
            sg_m, ex_m = sorted({float(f['sigmas'][i]) for i in idx}), sorted({float(f['extras'][i]) for i in idx})
            rows.append(dict(
                eta=eta, model=m, points=len(idx), sigma=sg, extra=ex,
                scan_T=float(err.min()),
                scan_T2=score(P[b, 0], data_S, data_err) if P.shape[1] > 1 else np.nan,
                sigma_edge=sg in (sg_m[0], sg_m[-1]),
                extra_edge=m != 'sigma' and len(ex_m) > 1 and ex in (ex_m[0], ex_m[-1]),
                key=key(eta, m, sg, ex)))
        print(f'  eta = {eta:g}: scored {len(names)} points', flush=True)
    return rows


def fresh_scores(rows, fresh, sources, data_S, data_err):
    boots = np.random.default_rng(boot_seed).integers(0, n_check, (n_boot, n_check))
    for r in rows:
        r.update(fresh=np.nan, fresh_se=np.nan, fresh_lo=np.nan, fresh_hi=np.nan, source='missing')
        if r['key'] not in fresh:
            continue
        with np.errstate(all='ignore'):
            S = fdm.structure(fresh[r['key']])
            boot = np.array([fdm.structure_error(S[b].mean(0), data_S, data_err) for b in boots])
            e = fdm.structure_error(S.mean(0), data_S, data_err)
        r.update(fresh=float(e) if np.isfinite(e) else np.inf, fresh_se=float(np.std(boot)),
                 fresh_lo=float(np.percentile(boot, 2.5)), fresh_hi=float(np.percentile(boot, 97.5)),
                 source=sources.get(r['key'], 'saved'))


# ---------------------------------------------------------------- output
columns = ['model', 'eta', 'points', 'sigma', 'extra', 'scan_T', 'scan_T2', 'fresh', 'fresh_se',
           'fresh_lo', 'fresh_hi', 'sigma_edge', 'extra_edge', 'source']


def report(rows):
    rows = sorted(rows, key=lambda r: (order.index(r['model']), r['eta']))

    def num(x, w):
        return f'{"":>{w}s}' if x != x else f'{x:{w}.1f}'      # blank for nan (missing)

    print(f'\ng = {grad:g}, T = {T:g}, n = {n_real} (scan); {n_check} fresh realisations')
    print(f'{"model":>14s} {"eta":>6s} {"pts":>4s} {"sigma":>6s} {"extra":>6s} {"scan T":>9s} '
          f'{"scan T/2":>9s} {"fresh":>9s} {"s.e.":>7s}  edge')
    for r in rows:
        edge = ','.join(n for n in ('sigma', 'extra') if r[f'{n}_edge'])
        print(f'{r["model"]:>14s} {r["eta"]:6g} {r["points"]:4d} {r["sigma"]:6.3g} {r["extra"]:6.3g} '
              f'{num(r["scan_T"], 9)} {num(r["scan_T2"], 9)} {num(r["fresh"], 9)} '
              f'{num(r["fresh_se"], 7)}  {edge}')
    os.makedirs('Figures', exist_ok=True)
    with open(csv_file, 'w') as f:
        f.write(','.join(columns) + '\n')
        for r in rows:
            f.write(','.join('' if isinstance(r[c], float) and r[c] != r[c] else
                             (f'{r[c]:.6g}' if isinstance(r[c], float) else str(r[c])) for c in columns) + '\n')
    print('saved', csv_file)
    missing = [r for r in rows if r['source'] == 'missing']
    if missing:
        print(f'\nfresh re-score missing for {len(missing)} best fits (run without --plot):')
        for r in missing:
            old = old_file(r['eta'])
            note = f'   ({old} exists: importable after verification)' if os.path.exists(old) else ''
            print(f'  eta = {r["eta"]:g}, {r["model"]}, sigma = {r["sigma"]:g}, extra = {r["extra"]:g}{note}')
    return rows


def plot(rows):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rc('font', size=12, family='serif')
    plt.rc('mathtext', fontset='cm')
    colors = dict(zip(order, plt.cm.tab10.colors))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
    etas = sorted({r['eta'] for r in rows})
    shift = 0.004 * (max(etas) - min(etas) if len(etas) > 1 else 1)    # so overlapping points stay visible
    for i, m in enumerate(order):
        rs = sorted([r for r in rows if r['model'] == m], key=lambda r: r['eta'])
        if not rs:
            continue
        c = colors[m]
        x = np.array([r['eta'] for r in rs])
        edge = np.array([r['sigma_edge'] or r['extra_edge'] for r in rs])

        ax = axes[0]
        scan = np.array([r['scan_T'] for r in rs])
        ax.plot(x, scan, '--', color=c, lw=0.8)
        for e, mk in [(False, 'o'), (True, 'D')]:
            ax.plot(x[edge == e], scan[edge == e], mk, mfc='none', mec=c, ms=7, ls='none')
        fr = np.array([r['fresh'] for r in rs])
        se = np.array([r['fresh_se'] for r in rs])
        ok = np.isfinite(fr)
        if ok.any():
            ax.errorbar(x[ok], fr[ok], yerr=se[ok], color=c, lw=1.5, capsize=3)
            for e, mk in [(False, 'o'), (True, 'D')]:
                s = ok & (edge == e)
                ax.plot(x[s], fr[s], mk, color=c, ms=7, ls='none')

        for ax, p, flag in [(axes[1], 'sigma', 'sigma_edge'), (axes[2], 'extra', 'extra_edge')]:
            if p == 'extra' and m == 'sigma':
                continue
            xs = x + (i - 1) * shift
            y = np.array([r[p] for r in rs])
            fl = np.array([r[flag] for r in rs])
            ax.plot(xs, y, '-', color=c, lw=1.2)
            for e, mk in [(False, 'o'), (True, 'D')]:
                ax.plot(xs[fl == e], y[fl == e], mk, color=c, ms=7, ls='none')

    axes[0].set(yscale='log', xlabel=r'$\eta$', ylabel=r'error on $\log S(r)$ at the best fit',
                title=rf'(a) error at the best fit ($g$={grad:g}, $T$={T:g})')
    axes[1].set(xlabel=r'$\eta$', ylabel=r'best $\sigma$', title=r'(b) best $\sigma$')
    axes[2].set(xlabel=r'$\eta$', ylabel=r'best $\sigma_d$ or $\sigma_\epsilon$',
                title=r'(c) best extra parameter')
    handles = [Line2D([], [], color=colors[m], marker='o', label=titles[m]) for m in order
               if any(r['model'] == m for r in rows)]
    handles += [Line2D([], [], color='0.4', ls='--', lw=0.8, marker='o', mfc='none',
                       label=f'scan ({n_real} realisations, fit selected on them)'),
                Line2D([], [], color='0.4', ls='-', marker='o',
                       label=f'fresh ({n_check} realisations, $\\pm$1 bootstrap s.e.)'),
                Line2D([], [], color='0.4', ls='none', marker='D', mfc='none',
                       label='best fit on the edge of the scan')]
    axes[0].legend(handles=handles, fontsize=9)
    axes[2].legend(handles=[Line2D([], [], color=colors[m], marker='o', label=extra_label[m])
                            for m in ('freq_noise', 'bond_quenched')], fontsize=10)
    fig.savefig(fig_file, dpi=150)
    print('saved', fig_file)


if __name__ == '__main__':
    data_S, data_err = fdm.data_structure()
    rows = scan_rows(data_S, data_err)
    if not rows:
        raise SystemExit(f'no scan files {scan_glob}')
    fresh, sources = load_fresh()
    if not plot_only:
        run_fresh([r['key'] for r in rows], fresh, sources)
    fresh_scores(rows, fresh, sources, data_S, data_err)
    plot(report(rows))
