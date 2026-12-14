#!/bin/bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/synthetic-target-supremum-mpl
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD"
python scripts/run_experiment_manifest.py manifests/synthetic-manuscript-target-supremum.json \
    --runs-root /home/anakhag/projects/generali-pricing/results \
    --launch local --array --sweep-id target-supremum-compute-node --collect
python scratch/verify_synthetic_target_supremum.py \
    /home/anakhag/projects/generali-pricing/results/synthetic-manuscript-target-supremum
