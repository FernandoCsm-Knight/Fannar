#!/usr/bin/env bash
# Estudo de caso em arvore de decisao e floresta aleatoria (15 bases da suite + HELOC), do zero.
#   tree_case_study.py      P1 e P6 nas arvores; P5: rankings contra SHAP, LIME, DiCE e referencias
#   tree_rules.py           HELOC: regras da arvore recuperadas pela geometria
#   tree_counterfactual.py  P5: o Algoritmo contra DiCE e Feature Tweaking
# O DiCE e lento e limitado pela CPU; `--no-dice` o omite.
# Uso (de dentro de experiments/):  bash run_case.sh [python]
set -euo pipefail
PY="${1:-python}"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8

step() { echo; echo "=== $(date '+%H:%M:%S') $*"; "$PY" "$@"; }

step tree_case_study.py
step tree_case_study.py --datasets synthetic --out outputs/tree_case_synthetic   # precisao@4
step tree_rules.py                                                               # HELOC: regras da arvore pela geometria
step tree_counterfactual.py
echo; echo "=== $(date '+%H:%M:%S') estudo de caso concluido"
step stats.py
