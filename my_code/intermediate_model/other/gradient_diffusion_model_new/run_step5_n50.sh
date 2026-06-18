#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ~/myenv/bin/activate
python3 run_arm.py x0_progress_logmag --epochs 4500 --seed 42 --device cuda --n_cases 50
