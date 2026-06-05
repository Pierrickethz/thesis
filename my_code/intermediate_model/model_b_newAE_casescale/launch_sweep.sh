#!/bin/bash
# launch_sweep.sh — Create W&B sweep and launch multiple agents in background
#
# Usage:
#   # First time: create the sweep and launch agents
#   bash launch_sweep.sh
#
#   # Resume existing sweep
#   bash launch_sweep.sh <SWEEP_ID>
#
# The script launches N_AGENTS parallel agents, each running RUNS_PER_AGENT runs.
# Total runs = N_AGENTS × RUNS_PER_AGENT (aim for 200 total).

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

WANDB_PROJECT="final_model_b_newAE_kopie"
WANDB_ENTITY="pdeboer-ethz"          # W&B username/team
N_AGENTS=10                          # parallel sweep agents
RUNS_PER_AGENT=20                    # runs per agent → 10×20 = 200 total
LOG_DIR="$SCRIPT_DIR/logs/sweep"
mkdir -p "$LOG_DIR"

# ── Step 1: Create sweep (or use existing) ───────────────────────────────────
if [ -z "$1" ]; then
    echo "Creating new W&B sweep..."
    SWEEP_ID=$(wandb sweep sweep_config.yaml \
        --project "$WANDB_PROJECT" \
        --entity  "$WANDB_ENTITY" 2>&1 \
        | grep "wandb agent" | awk '{print $NF}')
    if [ -z "$SWEEP_ID" ]; then
        echo "ERROR: Could not parse sweep ID. Run manually:"
        echo "  wandb sweep sweep_config.yaml --project $WANDB_PROJECT --entity $WANDB_ENTITY"
        exit 1
    fi
    echo "Sweep created: $SWEEP_ID"
else
    SWEEP_ID="$1"
    echo "Using existing sweep: $SWEEP_ID"
fi

echo "Launching $N_AGENTS agents × $RUNS_PER_AGENT runs = $((N_AGENTS * RUNS_PER_AGENT)) total runs"
echo "Project: $WANDB_PROJECT | Sweep: $SWEEP_ID"
echo ""

# ── Step 2: Launch agents in background ─────────────────────────────────────
for i in $(seq 1 $N_AGENTS); do
    LOG_FILE="$LOG_DIR/agent_${i}.log"
    echo "Starting agent $i → log: $LOG_FILE"
    nohup python3 run_sweep_agent.py \
        --sweep_id "$SWEEP_ID" \
        --count    "$RUNS_PER_AGENT" \
        > "$LOG_FILE" 2>&1 &
    echo "  PID: $!"
    sleep 3   # stagger starts to avoid checkpoint conflicts
done

echo ""
echo "All $N_AGENTS agents launched in background."
echo "Monitor at: https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT"
echo ""
echo "To check progress:"
echo "  tail -f $LOG_DIR/agent_1.log"
echo ""
echo "To kill all agents:"
echo "  pkill -f run_sweep_agent.py"
