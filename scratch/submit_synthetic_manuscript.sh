#!/bin/bash
# Submit this wrapper with sbatch; numerical work remains in the manifest runner.
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/synthetic-manuscript-mpl
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src:$PWD"
python scripts/run_experiment_manifest.py manifests/synthetic-manuscript-weighting.json \
    --runs-root /home/anakhag/projects/generali-pricing/results \
    --launch local --array --sweep-id weighting-compute-node "$@"
