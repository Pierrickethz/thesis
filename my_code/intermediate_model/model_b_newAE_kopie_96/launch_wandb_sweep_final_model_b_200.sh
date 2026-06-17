#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

WANDB_ENTITY="${WANDB_ENTITY:-}"
# W&B sweep IDs have the form entity/project/sweep_id. Keep the project slug
# shell/URL-safe; this is the canonical project for "sweep final model b".
WANDB_PROJECT="${WANDB_PROJECT:-sweep-final-model-b}"
SWEEP_CONFIG="${SWEEP_CONFIG:-sweep_config_final_model_b.yaml}"
# Safe default: one training process per node. The previous 20-agent default
# starts 20 full trainings on the same node and typically gets killed with
# exit code -9 (OOM/resource kill). For multiple nodes, launch this script once
# per node or set a small N_AGENTS value explicitly.
N_AGENTS="${N_AGENTS:-1}"
RUNS_PER_AGENT="${RUNS_PER_AGENT:-200}"
MONITOR="${MONITOR:-1}"
LOG_DIR="$SCRIPT_DIR/logs/wandb_final_model_b"

mkdir -p "$LOG_DIR"

ENTITY_ARGS=()
if [[ -n "$WANDB_ENTITY" ]]; then
  ENTITY_ARGS=(--entity "$WANDB_ENTITY")
fi

if [[ -n "${1:-}" ]]; then
  SWEEP_ID="$1"
  echo "[wandb] using existing sweep: $SWEEP_ID"
else
  echo "[wandb] creating sweep in project: $WANDB_PROJECT"
  CREATE_LOG="$LOG_DIR/create_sweep_$(date +%Y%m%d_%H%M%S).log"
  wandb sweep "$SWEEP_CONFIG" \
    --project "$WANDB_PROJECT" \
    "${ENTITY_ARGS[@]}" 2>&1 | tee "$CREATE_LOG"
  SWEEP_ID="$(grep "wandb agent" "$CREATE_LOG" | awk '{print $NF}' | tail -1 || true)"
  if [[ -z "$SWEEP_ID" ]]; then
    echo "ERROR: could not parse sweep id from $CREATE_LOG"
    echo "Run manually:"
    echo "  wandb sweep $SWEEP_CONFIG --project \"$WANDB_PROJECT\""
    echo "  # or, if you know your W&B entity:"
    echo "  WANDB_ENTITY=<your-entity> wandb sweep $SWEEP_CONFIG --project \"$WANDB_PROJECT\" --entity <your-entity>"
    exit 1
  fi
fi

TOTAL_RUNS=$((N_AGENTS * RUNS_PER_AGENT))
echo "[wandb] sweep id: $SWEEP_ID"
echo "[wandb] launching $N_AGENTS agents x $RUNS_PER_AGENT runs = $TOTAL_RUNS W&B jobs"
echo "[wandb] logs: $LOG_DIR"

for i in $(seq 1 "$N_AGENTS"); do
  LOG_FILE="$LOG_DIR/agent_${i}.log"
  echo "[wandb] start agent $i/$N_AGENTS -> $LOG_FILE"
  nohup wandb agent \
    --count "$RUNS_PER_AGENT" \
    --project "$WANDB_PROJECT" \
    "${ENTITY_ARGS[@]}" \
    "$SWEEP_ID" \
    > "$LOG_FILE" 2>&1 &
  echo "  pid=$!"
  sleep 2
done

echo
echo "[wandb] project:"
if [[ -n "$WANDB_ENTITY" ]]; then
  echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT"
else
  echo "  using default entity from: wandb whoami"
fi
echo "[wandb] monitor commands:"
echo "  tail -f $LOG_DIR/agent_1.log"
echo "  ps -u pdeboer -f | grep \"wandb agent\""
echo "  grep -R \"\\[wandb-final-b\\] done\" $LOG_DIR | wc -l"
echo "  # smoke test before a full launch:"
echo "  # N_AGENTS=1 RUNS_PER_AGENT=1 MONITOR=0 bash launch_wandb_sweep_final_model_b_200.sh"
echo "  # safe full launch on one node:"
echo "  # N_AGENTS=1 RUNS_PER_AGENT=200 MONITOR=1 bash launch_wandb_sweep_final_model_b_200.sh <sweep-id>"
echo

if [[ "$MONITOR" == "1" ]]; then
  echo "[wandb] live monitor is active. Stop only the monitor with Ctrl-C; agents keep running."
  while true; do
    echo
    echo "===== $(date '+%F %T') ====="
    RUNNING="$(pgrep -af "wandb agent" | wc -l | tr -d ' ')"
    DONE="$(grep -R "\\[wandb-final-b\\] done" "$LOG_DIR" 2>/dev/null | wc -l | tr -d ' ')"
    FAILED="$(grep -R "\\[wandb-final-b\\] failed" "$LOG_DIR" 2>/dev/null | wc -l | tr -d ' ')"
    echo "agents_running=$RUNNING  completed_runs=$DONE/$TOTAL_RUNS  failed_runs=$FAILED"
    echo "--- latest agent output ---"
    tail -20 "$LOG_DIR"/agent_*.log 2>/dev/null | tail -80 || true
    sleep 60
  done
fi
