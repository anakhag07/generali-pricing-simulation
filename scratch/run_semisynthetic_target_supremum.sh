#!/bin/bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/semisynthetic-pilot-mpl
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD"
python -m scratch.semisynthetic_target_supremum "$@"
