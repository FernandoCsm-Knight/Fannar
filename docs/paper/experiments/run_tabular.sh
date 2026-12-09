#!/usr/bin/env bash
# Experimentos tabulares do artigo (MLP), do zero. Cada script grava runs/<base>_s<semente>.json e
# pula as execucoes ja gravadas: interromper e rodar de novo continua de onde parou.
# Uso (de dentro de experiments/):  bash run_tabular.sh [python]
set -euo pipefail
PY="${1:-python}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

step() { echo; echo "=== $(date '+%H:%M:%S') $*"; "$PY" "$@"; }

step tabular_suite.py                                                         # P1, P3, P6 (15 bases x 3 sementes)
step ablations.py --family tabular                                            # composicoes, A/Ω/W isolados, referencias de P1
step tabular_differences.py                                                   # P5: pares
step tabular_differences.py --datasets synthetic --out outputs/synthetic_pairs  # P5: precisao@4
step mlp_counterfactual.py                                                    # P5: Algoritmo e variantes
echo; echo "=== $(date '+%H:%M:%S') tabular concluido"
