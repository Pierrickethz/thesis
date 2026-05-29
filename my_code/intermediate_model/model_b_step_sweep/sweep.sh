#!/usr/bin/env bash
# sweep.sh — Step-compression sweep for model_b_step_sweep
#
# Tests:
#   - Uniform steps 1..10  (each model trained + rolled out with one fixed step size)
#   - Multi-step [1..10]   (one model trained on all step sizes, step_compression as condition)
#
# Reuses the existing AE checkpoint (MODEL_B_LOAD_AE=1, no AE retraining).
# Set MODEL_B_DDM_TRAIN_EPOCHS to override (default 300).
#
# Usage:
#   bash sweep.sh                        # full sweep
#   bash sweep.sh --steps 1 3 5          # only specific uniform steps
#   bash sweep.sh --multi-only           # only the multi-step run
#   bash sweep.sh --epochs 150           # faster sweep with 150 epochs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"
EPOCHS="${MODEL_B_DDM_TRAIN_EPOCHS:-300}"
UNIFORM_STEPS=(1 2 3 4 5 6 7 8 9 10)
RUN_MULTI=1
RUN_UNIFORM=1

# Parse args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --steps)
            shift
            UNIFORM_STEPS=()
            while [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; do
                UNIFORM_STEPS+=("$1")
                shift
            done
            ;;
        --multi-only)
            RUN_UNIFORM=0; shift ;;
        --uniform-only)
            RUN_MULTI=0; shift ;;
        --epochs)
            EPOCHS="$2"; shift 2 ;;
        *)
            echo "Unknown arg: $1"; exit 1 ;;
    esac
done

echo "========================================"
echo " model_b_step_sweep"
echo " epochs per run : $EPOCHS"
echo " uniform steps  : ${UNIFORM_STEPS[*]}"
echo " multi-step run : $RUN_MULTI"
echo "========================================"

run_one() {
    local tag="$1"
    shift
    echo ""
    echo "--- [$tag] ---"
    env "$@" \
        MODEL_B_LOAD_AE=1 \
        MODEL_B_DDM_TRAIN_EPOCHS="$EPOCHS" \
        MODEL_B_RUN_VARIANT_TAG="sweep_${tag}" \
        "$PYTHON" "$SCRIPT_DIR/pipeline.py"
    echo "--- [$tag] done ---"
}

# ── Uniform step runs ──────────────────────────────────────────────────────
if [[ $RUN_UNIFORM -eq 1 ]]; then
    for s in "${UNIFORM_STEPS[@]}"; do
        tag=$(printf "step_%02d" "$s")
        run_one "$tag" \
            MODEL_B_STEP_COMPRESSION="$s" \
            MODEL_B_MULTI_STEP_COMPRESSIONS="$s" \
            MODEL_B_APPEND_STEP_COMPRESSION=0
    done
fi

# ── Multi-step run ─────────────────────────────────────────────────────────
if [[ $RUN_MULTI -eq 1 ]]; then
    MULTI_LIST=$(IFS=,; echo "${UNIFORM_STEPS[*]}")  # e.g. "1,2,3,4,5,6,7,8,9,10"
    MIN_STEP="${UNIFORM_STEPS[0]}"
    run_one "multi_step" \
        MODEL_B_STEP_COMPRESSION="$MIN_STEP" \
        MODEL_B_MULTI_STEP_COMPRESSIONS="$MULTI_LIST" \
        MODEL_B_APPEND_STEP_COMPRESSION=1
fi

echo ""
echo "========================================"
echo " Sweep complete. Results in:"
echo "   $SCRIPT_DIR/outputs/"
echo "========================================"
