#!/bin/bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/semisynthetic-${SLURM_JOB_ID:-local}-mpl"
export PYTHONPATH="$PWD/src:$PWD"
repetition="${SLURM_ARRAY_TASK_ID:?This script requires a semisynthetic array index}"
if (( repetition >= 5 )); then
    python -m scratch.semisynthetic_production --stage require-gate
fi
python -m scratch.semisynthetic_target_supremum --stage run --repetition "$repetition"
