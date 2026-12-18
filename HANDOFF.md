# Handoff: which extra disorder fits the phase profiles? (18 Dec 2026)

Revision question: given quenched disorder in the frequencies (σ), does extra
disorder in the bond strengths (quenched, or re-drawn in time) fit the data
better than spatio-temporal noise in the frequencies (σ_d)?

## To continue on another computer

```bash
conda env create -f environment.yml      # or any Python with numpy, scipy, pandas, matplotlib
conda activate kuramoto
bash scripts/run_stage2.sh               # scans + fresh checks + diagnostics, g = 1.3, three η
bash scripts/run_stage2.sh map           # frequency noise on the (g, η) grid
```

`Sims/` is not in git. If it did not come along (e.g. through iCloud), the
commands above regenerate it: about 10 minutes per (g, η) on 18 cores. Saved
grid points are reused. Set `PYTHON=/path/to/python` if `python` is not the
right one. The data are read from `Data/skeleton_xyz_stage_all.csv`.

## Model and fit

- SK chain, L = 200 sites (0.66 mm each), dθ_i/dt = ω_i + Σ ε_b c(Δθ),
  c(x) = sin x + η(1 − cos x), boundary gradient ±g at the two ends, Euler
  dt = 0.01, T = 5000 days, profile taken at T (and T/2 as convergence check).
- Models: `sigma` (quenched ω only), `freq_noise` (+ σ_d), `bond_quenched`
  (+ Gamma bonds, mean 1, std σ_ε), `bond_redraw` (Gamma bonds re-drawn every
  Euler step).
- Score: structure function S(r) = ⟨[θ(x+r) − θ(x)]²⟩ at 20 distances
  (0.7–66 mm), compared in log, each r weighted by the bootstrap error of the
  data over its 9 segments. Nothing is removed from the profiles.
- The paper's power-spectrum fit (mean removed) could not separate the models:
  the wrap-around jump gives a 1/k spectrum for every model.
- Stage 1 (σ, g, η with a tiny noise) is in `scripts/fit_stage1_baseline.py`;
  it prefers η ≈ −0.15 to −0.30 and constrains g weakly. Stage 2 fixes
  (g, η) and scans (σ, extra) on a coarse grid that grows until the minimum is
  interior, then subdivides once around it (`--refine`), 50 realisations per
  point. Each best fit is re-scored on 96 fresh realisations.

## Results so far (g = 1.3, 96 fresh realisations at each refined best fit)

| η | model | best fit | S(r) error | flatness error | flatness at 0.7 mm |
|---|---|---|---|---|---|
| −0.44 | + frequency noise | σ = 0.11, σ_d = 0.55 | 50 | 30 | 3.5 |
| −0.44 | + quenched bonds | σ = 0.125, σ_ε = 0.7 | 70 | 160 | 10.9 |
| −0.30 | + frequency noise | σ = 0.095, σ_d = 0.5 | 105 | 43 | 3.6 |
| −0.30 | + quenched bonds | σ = 0.14, σ_ε = 0.625 | 122 | 139 | 10.3 |
| −0.15 | + frequency noise | σ = 0.065, σ_d = 0.5 | 42 | 17 | 3.7 |
| −0.15 | + quenched bonds | σ = 0.14, σ_ε = 0.55 | 143 | 124 | 9.9 |

Data: flatness 4.1 ± 0.3 at 0.7 mm. `sigma` and `bond_redraw` score 770–1070
on S(r) for every η (too smooth at short range, too steep at long range;
re-drawn bonds change nothing).

- On S(r) alone, frequency noise and quenched bonds are close at η = −0.44 and
  −0.30; frequency noise is clearly better at η = −0.15.
- S(r) is a second moment: it cannot tell uniform jitter from a few large
  jumps. The flatness F(r) = ⟨Δθ⁴⟩/⟨Δθ²⟩² can: quenched bonds put 38% of S(1)
  into 2% of the steps (data 19%, frequency noise 17%). With the flatness
  added, frequency noise wins at every η.
- The profiles agree: frequency noise keeps the V shape with roughness on top;
  quenched bonds at σ_ε ≈ 0.7 wander without a clear V, and their kymographs
  show frozen blocks with sharp phase jumps at weak bonds.
- 10 realisations per grid point were far too few (single-realisation S at
  66 mm varies by a factor of 100), and the coarse grid alone gave the wrong
  ranking at η = −0.44.

## Open

1. (g, η) around the best fit for frequency noise: `bash scripts/run_stage2.sh map`,
   then `Figures/stage2_g_eta_map_*.png`. Started on 18 Dec; check whether
   `Sims/` already holds those scans.
2. The flatness is a diagnostic only (`stage2_summary.py`,
   `stage2_diagnostics.py`); it is not part of the score in
   `fit_stage2_components.py`.
3. The data phases come from 12 discrete stages (a spike at Δθ = 0 between
   neighbours); the simulated phases are continuous. Binning the simulations
   the same way would make the one-site comparison fair.
4. Both models fall below the data's S(r) beyond ~30 mm at η = −0.44. The
   simulated chains (132 mm) are shorter than most data segments (86–189 mm).
5. Quenched bonds at η = −0.30 and −0.15 have their minimum at σ = 0.14, the
   edge of the refined block.
6. `scripts/fit_disorder_models.py` run on its own still does the old
   spectrum fit; `scripts/kymographs_best_fit.py` and
   `Figures/fit_disorder_models.png`, `Figures/kymographs_best_fit_r0.png`
   belong to that older fit (clipped Gaussian bonds).

## Files

| file | purpose |
|---|---|
| `scripts/fit_disorder_models.py` | simulator for the four models, data profiles, S(r) and its score; imported by the others |
| `scripts/fit_stage1_baseline.py` | stage 1: (σ, g, η) |
| `scripts/fit_stage2_components.py` | stage 2: (σ, extra) at fixed (g, η); `--refine`, `--models` |
| `scripts/stage2_kymographs_violins.py` | 96 fresh realisations at each best fit, violins, kymographs |
| `scripts/stage2_diagnostics.py` | profiles, S(r) of every profile, step distribution, flatness |
| `scripts/stage2_summary.py` | table of best fits, heatmaps, (g, η) map |
| `scripts/run_stage2.sh` | runs the above in order |
