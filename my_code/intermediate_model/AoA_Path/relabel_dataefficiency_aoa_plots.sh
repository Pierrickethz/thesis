#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/cluster/home/pdeboer/thesis/my_code/intermediate_model/AoA_Path}"
PYTHON_BIN="${PYTHON_BIN:-python}"

cd "${ROOT}"

OVERWRITE="${OVERWRITE:-0}" "${PYTHON_BIN}" relabel_dataefficiency_aoa_plots.py
