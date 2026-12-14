#!/usr/bin/env bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
study_repo="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
study_output=/home/anakhag/projects/generali-pricing/results/manuscript-generali-results/phi128-smoothed-direct-actions-floor88
cd "$study_repo"
export PYTHONPATH="$study_repo/src:$study_repo"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib JAX_PLATFORMS=cpu
python scratch/report_phi128_feasible_allocations.py \
    "$study_output/solver-budget-check" "$study_output/feasible-allocations"
