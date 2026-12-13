#!/usr/bin/env bash
# Reproduce every experiment and figure end to end.
# All seeds are fixed in the code, so results are deterministic.
# Checkpoints and result JSONs are cached and reused; delete ckpt/ and results/ to retrain from scratch. Run from the project root: bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")/src"
PY=../env/bin/python
export PYTHONWARNINGS=ignore PYTHONDONTWRITEBYTECODE=1

echo "### 1/6 dimension sweep (attack A1: coefficient-ball trigger, 2-12 params)"
$PY dim_sweep.py

echo "### 2/6 main hidden-source time-trigger attack + crossover"
$PY proposal_attack.py --pde convdiff
$PY proposal_attack.py --pde heat

echo "### 3/6 ablation: attacker settings, coverage, RAR retraining"
$PY ablation.py --pde convdiff
$PY ablation.py --pde heat
$PY ablation.py --pde convdiff --crossover
$PY ablation.py --pde heat --crossover
$PY ablation.py --pde convdiff --rar
$PY ablation.py --pde heat --rar

echo "### 4/6 diverse equations and networks (time trigger)"
$PY trigger_attack.py --part diverse --steps 20000

echo "### 5/6 settings trigger (secret combination of physical settings)"
$PY trigger_attack.py --part trigger --trigger_seed 10

echo "### 6/6 figures"
$PY figures.py
echo "### DONE"
