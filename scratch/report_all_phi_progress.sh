#!/usr/bin/env bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
cd "${SLURM_SUBMIT_DIR:?Submit from the all-phi worktree}"
export PYTHONPATH="$PWD/src:$PWD" JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib
export PYTHONDONTWRITEBYTECODE=1
python -m scratch.report_all_phi_progress --refresh --output \
    /home/anakhag/projects/generali-pricing/results/manuscript-generali-results/all-phi-smoothed-direct-actions-floor88
bash scratch/sync_all_phi_appendix.sh
