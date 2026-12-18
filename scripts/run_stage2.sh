#!/usr/bin/env bash
# Reproduce the stage-2 fit (see HANDOFF.md) on any machine.
#
#   bash scripts/run_stage2.sh                 # g = 1.3, eta = -0.44, -0.3, -0.15, all four models
#   bash scripts/run_stage2.sh map             # frequency noise on the (g, eta) grid around the best fit
#   PYTHON=/path/to/python bash scripts/run_stage2.sh
#
# Needs numpy, scipy, pandas and matplotlib (environment.yml). Saved grid points
# in Sims/ are reused, so an interrupted run can simply be started again.
# About 10 minutes per (g, eta) with all models on 18 cores, 3 with one model.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1          # the scans run one process per core
T=5e3
N=50

if [ "${1:-}" = "map" ]; then
    for g in 1.1 1.3 1.5; do
        for eta in -0.44 -0.3 -0.22 -0.15 -0.08 0; do
            "$PY" scripts/fit_stage2_components.py --T $T --n $N --g $g --eta $eta --models freq_noise --refine
        done
    done
else
    for eta in -0.44 -0.3 -0.15; do
        "$PY" scripts/fit_stage2_components.py   --T $T --n $N --g 1.3 --eta $eta --refine   # scan
        "$PY" scripts/stage2_kymographs_violins.py --T $T --n $N --g 1.3 --eta $eta          # fresh check
        "$PY" scripts/stage2_diagnostics.py      --T $T --n $N --g 1.3 --eta $eta            # profiles, flatness
    done
fi
"$PY" scripts/stage2_summary.py --T $T --n $N --g 1.3      # heatmaps, table, (g, eta) map
