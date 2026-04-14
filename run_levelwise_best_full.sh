#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/robot/QueST"
EXP_NAME="levelwise_best_full_origcfg_v3"
VARIANT="cotracker_agentview_hi"
LOG_DIR="${ROOT}/run_logs"
LOG_FILE="${LOG_DIR}/${EXP_NAME}.log"
STATUS_FILE="${LOG_DIR}/${EXP_NAME}_status.json"
STAGE0_CKPT="${ROOT}/experiments/libero/LIBERO_OBJECT/quest_tramoe/moe_full_stage0_100_stage1_100_20260308/stage_0/multitask_model.pth"

mkdir -p "${LOG_DIR}"

cd "${ROOT}"
export CUDA_VISIBLE_DEVICES=1

TRAIN_CMD=(
  python -u train.py --config-name=train_prior.yaml
  task=libero_object
  algo=quest_levelwise_best
  exp_name="${EXP_NAME}"
  variant_name="${VARIANT}"
  checkpoint_path="${STAGE0_CKPT}"
  training.auto_continue=false
  training.use_tqdm=false
  rollout.enabled=false
  train_dataloader.num_workers=6
  train_dataloader.persistent_workers=true
  seed=0
)

setsid "${TRAIN_CMD[@]}" >> "${LOG_FILE}" 2>&1 < /dev/null &
TRAIN_PID=$!
echo "${TRAIN_PID}" > "${LOG_DIR}/${EXP_NAME}.pid"
cat > "${STATUS_FILE}" <<EOF
{"running": true, "phase": "train", "exp_name": "${EXP_NAME}", "log": "${LOG_FILE}", "pid": ${TRAIN_PID}, "checkpoint_path": "${STAGE0_CKPT}"}
EOF
echo "${TRAIN_PID}"
