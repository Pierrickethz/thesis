#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source ~/myenv/bin/activate
python3 pipeline_cp96.py --regimes 50 --seeds 42 43 44 --models both --force --skip-plot
