#!/usr/bin/env bash
set -euo pipefail
study_output=/home/anakhag/projects/generali-pricing/results/manuscript-generali-results/all-phi-smoothed-direct-actions-floor88
thesis_root=/home/anakhag/projects/generali-pricing/MEng-Thesis
cp "$study_output/report/appendix_tables.tex" "$thesis_root/appendices/generated/all-phi-direct-actions-tables.tex"
if [[ -f "$study_output/report/appendix_figures.tex" ]]; then
    cp "$study_output/report/appendix_figures.tex" "$thesis_root/appendices/generated/all-phi-direct-actions-figures.tex"
    for figure_path in "$study_output"/report/figures/all_phi_*.pdf; do
        cp "$figure_path" "$thesis_root/figures/12-01-generali-experiments/direct-actions/"
    done
fi
module load tex-live/20251104
cd "$thesis_root"
latexmk -pdf -interaction=nonstopmode -halt-on-error appendices/experimental-details.tex
