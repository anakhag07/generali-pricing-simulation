#!/usr/bin/env bash
set -euo pipefail
source /orcd/software/core/001/pkg/miniforge/24.3.0-0/etc/profile.d/conda.sh
conda activate simulation_env
cd "${SLURM_SUBMIT_DIR:?Submit from the new experiment worktree}"
export PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/generali-matplotlib
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
study_output=/home/anakhag/projects/generali-pricing/results/manuscript-generali-results/all-phi-smoothed-direct-actions-floor88
if [[ "$1" == prepare || "$1" == report || "$1" == validate ]]; then
    export JAX_PLATFORMS=cpu
fi
if [[ "$1" == validate ]]; then
    python -m pytest -q tests/optimization tests/scripts/test_phi128_optimization.py \
        tests/scripts/test_all_phi_direct_actions.py tests/scripts/test_previous_year_mlp_optimization.py \
        tests/data/test_full_monotone_spline_cache.py \
        --junitxml=/home/anakhag/projects/generali-pricing/scratch-results/all-phi-direct-action-validation/tests.xml
    export GENERALI_RESULTS_ROOT=/home/anakhag/projects/generali-pricing/scratch-results/all-phi-direct-action-validation/cpu-demo
    python - <<'PY'
import main
main.RUN_CONFIGS = [('planted_logistic_base', dict(n_samples=64, t_steps=2,
    enabled_estimators=('first_order',), compute_backend='numpy', plot=False,
    verbose=False, wandb_enabled=False))]
main.main(['--launch','local'])
PY
    exit 0
fi
python scratch/plot_generali_profit_residuals.py \
    --manuscript-mlp scratch/generali_all_phi_direct_actions.json \
    --manuscript-mlp-stage "$1" --launch local --output-dir "$study_output" \
    --sweep-id all-phi-smoothed-direct-actions-floor88
