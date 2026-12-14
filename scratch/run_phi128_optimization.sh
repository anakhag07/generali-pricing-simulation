#!/usr/bin/env bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
study_repo="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$study_repo"
export PYTHONPATH="$study_repo/src:$study_repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
if [[ "$1" == prepare || "$1" == report || "$1" == validate ]]; then
    export JAX_PLATFORMS=cpu
fi
if [[ "$1" == validate ]]; then
    python -m pytest -q tests/optimization tests/scripts/test_phi128_optimization.py \
        tests/data/test_full_monotone_spline_cache.py tests/scripts/test_previous_year_mlp_optimization.py \
        --junitxml=/home/anakhag/projects/generali-pricing/scratch-results/phi128-direct-action-validation/tests.xml
    export GENERALI_RESULTS_ROOT=/home/anakhag/projects/generali-pricing/scratch-results/phi128-direct-action-validation/cpu-demo
    python - <<'PY'
import main
main.RUN_CONFIGS = [('planted_logistic_base', dict(n_samples=64, t_steps=2,
    enabled_estimators=('first_order',), compute_backend='numpy', plot=False,
    verbose=False, wandb_enabled=False))]
main.main(['--launch', 'local'])
PY
    exit 0
fi
python scratch/plot_generali_profit_residuals.py \
    --manuscript-mlp scratch/generali_phi128_optimization.json \
    --manuscript-mlp-stage "$1" --launch local \
    --output-dir /home/anakhag/projects/generali-pricing/results/manuscript-generali-results/phi128-smoothed-direct-actions-floor88 \
    --sweep-id phi128-smoothed-direct-actions-floor88
