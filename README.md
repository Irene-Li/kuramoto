# Self-organization of spermatogenic wave coordinates sustained sperm production in the mouse testis

This repository contains all the code used in the paper, including: 
- Simulation and inference of the Sakaguchi-Kuramoto(SK) model and stochastic Sakaguchi-Kuramoto model in 1D.
- Theory for persistent oscillations of retinoic acid concentration.

To install the current packages, you can either use `conda` to setup a local python environment using `environment.yml` or install all the dependencies listed in `environment.yml` manually. 

## Layout

```
src/                 shared modules imported by the notebooks
notebooks/
  sk_model/          simulations of the SK model
  inference/         inference from data and its validation
  ra_model/          retinoic acid (RA) model and its linear stability
scripts/             fits on the structure function and bond-strength figures of the ST
Data/                experimental data
Figures/             saved figures
Sims/                saved simulation output (not tracked by git)
```

Every notebook starts with a setup cell that moves to the repository root and puts `src/` on the import path, so notebooks can be opened from any folder and read and write `Data/`, `Figures/` and `Sims/` as before. `Sims/` is not tracked by git: the setup cell creates it if it is not there.

## Notebooks used to plot figures and perform analysis in the ST
1. `notebooks/sk_model/Kuramoto1D_sims.ipynb`: simulations of 1D SK model with various parameters, including the inferred MAP parameters.
2. `notebooks/sk_model/kuramoto2D_sims.ipynb`: simulations of 2D SK model in a narrow tube. 
3. `notebooks/inference/inference_from_data.ipynb`: inference of MAP parameters from the longest segments of 9 tubules.
4. `notebooks/inference/inference_validation_eta.ipynb` and `notebooks/inference/inference_validation_sigma.ipynb`: validation of the inference scheme on simulated datasets with varying $\eta$ and $\sigma$.
5. `notebooks/sk_model/kuramotoVF_sims.ipynb`: simulations of 1D stochastic SK model. 
6. `notebooks/inference/matching_with_data.ipynb`: comparison of the models with data on the real-space structure function S(r) = <[theta(x+r) - theta(x)]^2> of the phase profiles: the data, the classic and next-nearest-neighbour SK models (simulated in `notebooks/sk_model/Kuramoto1D_sims.ipynb` and `notebooks/sk_model/kuramotoNNN_sims.ipynb`) and the stochastic SK model at its best fit. 
7. `notebooks/ra_model/RA_model_0D.ipynb`: simulations of the RA model, including exploring its phase diagram. This is without the spatial extent. 
8. `notebooks/ra_model/RA_model_1D.ipynb`: simulations of the spatially coupled RA model.
9. `notebooks/sk_model/plot_potential.ipynb`: code for plotting the effective potential for the fully synchronised SK model.
10. `notebooks/ra_model/linear_stability.ipynb`: analytical linear stability analysis of the RA model.
11. `notebooks/sk_model/kuramotoNNN_sims.ipynb`: simulations of the next-nearest-neighbour SK model.
12. `notebooks/sk_model/kuramotoVF_expanding.ipynb`: stochastic SK model on an expanding domain.
13. `notebooks/ra_model/jv_model_1D.ipynb` and `notebooks/ra_model/jv_mouse_model.ipynb`: RA model for the juvenile mouse.

## Scripts used to plot figures in the ST (`scripts/`)
The stochastic SK model and the SK model with variations in bond strengths are fitted to the data on the structure function S(r) of the phase profiles, at fixed asymmetry (eta = -0.44) and boundary gradient (g = 1.3). Bond strengths are Gamma-distributed. Each script describes its options at the top of the file, can be run from any folder, and keeps its simulations in `Sims/`.
1. `fit_disorder_models.py`: simulator of the four models (quenched frequencies only; plus spatio-temporal frequency noise; plus quenched bond strengths; plus bond strengths re-drawn at every time step), the phase profiles of the data, S(r) and its deviation from the data. Imported by the scripts below and by `notebooks/inference/matching_with_data.ipynb`.
2. `fit_stage2_components.py` and `fit_stage2_more_samples.py`: scan of (sigma, sigma_d) and (sigma, sigma_epsilon), 100 realisations per point, with finer steps around each minimum. Contour plots of the deviation (`Figures/fit_stage2_contour_*`).
```
python scripts/fit_stage2_components.py --refine
python scripts/fit_stage2_more_samples.py --all --step_d 0.0125 --step_e 0.025 --step_s 0.005 --adopt freq_noise:0.11:0.525,bond_quenched:0.11:0.7
```
3. `fit_eta_scan.py`: the deviation against eta, with the other parameters fixed at the best fit (`Figures/fit_eta_scan_*`).
```
python scripts/fit_eta_scan.py --model freq_noise --sigma 0.11 --extra 0.525
python scripts/fit_eta_scan.py --model bond_quenched --sigma 0.11 --extra 0.7
```
4. `fit_best_violins.py`: 100 fresh realisations at the best fit of each model. Violins of the deviation, S(r) against the data, and example phase profiles (`Figures/fit_best_*`).
```
python scripts/fit_best_violins.py --fits sigma:0.11:0,bond_redraw:0.11:2,bond_quenched:0.11:0.7,freq_noise:0.11:0.525
```
5. `kuramoto_bond_figures.py`: kymographs and phase profiles with quenched or re-drawn bond strengths (model classes `KuramotoVFQ` and `KuramotoVFA` in `src/kuramoto.py`), and kymographs of the two best fits side by side (`Figures/kuramoto_bond_*`).
```
python scripts/kuramoto_bond_figures.py --fig grid
python scripts/kuramoto_bond_figures.py --fig profiles
python scripts/kuramoto_bond_figures.py --fig compare
```

## Exploratory notebooks, not directly used in figure plotting but aids the analysis in the ST
1. `notebooks/inference/inference_from_data_using_shortloops.ipynb`: inference using short loops of the 9 tubules. The outcome is the same as using the longest segments, so the results are not included in the final manuscript.
2. `notebooks/sk_model/network.ipynb`: exploring the effect of non-nearest-neighbour couplings. 
3. `notebooks/inference/kymograph.ipynb`: plotting from .tif files from live-image data.
4. `notebooks/inference/inference_from_data_NNN.ipynb`: inference using the next-nearest-neighbour SK model. 
5. `notebooks/inference/inference_validation_NNN.ipynb`: validation of the inference scheme in the next-nearest-neighbour SK model. 
6. `notebooks/sk_model/kuramoto_quasi1D_sims.ipynb`: simulations of the quasi-1D SK model. 

## Functions used by the notebooks (`src/`)
1. `kuramoto.py`: numerical simulator for the SK model in 1D, 2D and as a network.
2. `lin_stability.py`: implementation of several root finding algorithms in the linear stability analysis.
3. `sto_density.py`: numerical simulator for the RA concentration model in 0D and 1D.
4. `utils.py`: utility functions mainly used in data processing. 
