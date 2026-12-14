#!/usr/bin/env bash
# Slurm worker for the existing manuscript-MLP entry point. Submit with sbatch.
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
# Slurm executes a copy under /var/spool/slurmd, so BASH_SOURCE is not the repo.
study_repo="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
study_output="${2:-/home/anakhag/projects/generali-pricing/results/manuscript-generali-results/previous-year-mlp-acceptance}"
cd "$study_repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [[ "$1" == prepare || "$1" == report ]]; then
    export JAX_PLATFORMS=cpu
fi
python scratch/plot_generali_profit_residuals.py \
    --manuscript-mlp scratch/generali_previous_year_mlp_optimization.json \
    --manuscript-mlp-stage "$1" --output-dir "$study_output" \
    --launch local --sweep-id previous-year-mlp-acceptance
