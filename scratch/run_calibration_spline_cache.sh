#!/usr/bin/env bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
study_repo="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$study_repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu
python scratch/build_calibration_spline_cache.py \
    --cohort /home/anakhag/projects/generali-pricing/results/manuscript-generali-results/previous-year-mlp-acceptance \
    --output /home/anakhag/projects/generali-pricing/results/manuscript-generali-results/calibration-xgb-spline-cache \
    --processing-root /home/anakhag/projects/generali-pricing/model_processing
