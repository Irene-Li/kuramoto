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
  revision/          bond-strength disorder (revision)
scripts/             standalone scripts
Data/                experimental data
Figures/             saved figures
Sims/                saved simulation output (not tracked by git)
```

Every notebook starts with a setup cell that moves to the repository root and puts `src/` on the import path, so notebooks can be opened from any folder and read and write `Data/`, `Figures/` and `Sims/` as before.

## Notebooks used to plot figures and perform analysis in the ST
1. `notebooks/sk_model/Kuramoto1D_sims.ipynb`: simulations of 1D SK model with various parameters, including the inferred MAP parameters.
2. `notebooks/sk_model/kuramoto2D_sims.ipynb`: simulations of 2D SK model in a narrow tube. 
3. `notebooks/inference/inference_from_data.ipynb`: inference of MAP parameters from the longest segments of 9 tubules.
4. `notebooks/inference/inference_validation_eta.ipynb` and `notebooks/inference/inference_validation_sigma.ipynb`: validation of the inference scheme on simulated datasets with varying $\eta$ and $\sigma$.
5. `notebooks/sk_model/kuramotoVF_sims.ipynb`: simulations of 1D stochastic SK model. 
6. `notebooks/inference/matching_with_data.ipynb`: matching stochastic SK model with data by comparing square deviations from the auto-correlation of theta in data. 
7. `notebooks/ra_model/RA_model_0D.ipynb`: simulations of the RA model, including exploring its phase diagram. This is without the spatial extent. 
8. `notebooks/ra_model/RA_model_1D.ipynb`: simulations of the spatially coupled RA model.
9. `notebooks/sk_model/plot_potential.ipynb`: code for plotting the effective potential for the fully synchronised SK model.
10. `notebooks/ra_model/linear_stability.ipynb`: analytical linear stability analysis of the RA model.

## Revision: bond-strength disorder
1. `notebooks/revision/bond_disorder.ipynb`: tests of the SK model with quenched (`KuramotoVFQ`) and annealed (`KuramotoVFA`) disorder in bond strengths.
2. `scripts/kuramoto_bond_disorder_grid.py`: kymograph grid of bond-strength variation (columns) against the type of frequency noise (rows: none, quenched, temporal, both). Run `python scripts/kuramoto_bond_disorder_grid.py --T 1e4`.

## Exploratory notebooks, not directly used in figure plotting but aids the analysis in the ST
1. `notebooks/inference/inference_from_data_using_shortloops.ipynb`: inference using short loops of the 9 tubules. The outcome is the same as using the longest segments, so the results are not included in the final manuscript.
2. `notebooks/sk_model/network.ipynb`: exploring the effect of non-nearest-neighbour couplings. 
3. `notebooks/inference/kymograph.ipynb`: plotting from .tif files from live-image data.
4. `notebooks/inference/inference_from_data_NNN.ipynb`: inference using the next-nearest-neighbour SK model. 
5. `notebooks/inference/inference_validation_NNN.ipynb`: validation of the inference scheme in the next-nearest-neighbour SK model. 
6. `notebooks/sk_model/kuramoto_quasi1D_sims.ipynb`: simulations of the quasi-1D SK model. 
7. `notebooks/sk_model/kuramotoNNN_sims.ipynb`: simulations of the next-nearest-neighbour SK model. 
8. `notebooks/sk_model/kuramotoVF_expanding.ipynb`: stochastic SK model on an expanding domain.
9. `notebooks/ra_model/jv_model_1D.ipynb` and `notebooks/ra_model/jv_mouse_model.ipynb`: RA model for the juvenile mouse.

## Functions used by the notebooks (`src/`)
1. `kuramoto.py`: numerical simulator for the SK model in 1D, 2D and as a network.
2. `lin_stability.py`: implementation of several root finding algorithms in the linear stability analysis.
3. `sto_density.py`: numerical simulator for the RA concentration model in 0D and 1D.
4. `utils.py`: utility functions mainly used in data processing. 
