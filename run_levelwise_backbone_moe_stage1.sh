#!/usr/bin/env bash
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true

ROOT="/home/robot/QueST"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/combined}"
BASE_CKPT="${BASE_CKPT:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/libero/LIBERO_OBJECT/quest_tramoe/moe_full_stage0_100_stage1_100_20260308/stage_0/multitask_model.pth}"
EXP_NAME="${EXP_NAME:-levelwise_backbone_moe_stage1}"
VARIANT_NAME="${VARIANT_NAME:-block_32_ds_4/0}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-1}"
EPOCHS="${EPOCHS:-32}"
SAVE_INTERVAL="${SAVE_INTERVAL:-4}"
NUM_WORKERS="${NUM_WORKERS:-6}"
DRY_RUN="${DRY_RUN:-0}"

if [[ ! -e "${BASE_CKPT}" ]]; then
  echo "Base checkpoint not found: ${BASE_CKPT}" >&2
  exit 1
fi

CMD=(
  python -u train.py --config-name=train_prior.yaml
  task=libero_object
  algo=quest_levelwise_backbone_moe_mainline
  stage=1
  exp_name="${EXP_NAME}"
  variant_name="${VARIANT_NAME}"
  output_prefix="${OUTPUT_PREFIX}"
  checkpoint_path="${BASE_CKPT}"
  device="${DEVICE}"
  seed="${SEED}"
  make_unique_experiment_dir=false
  training.n_epochs="${EPOCHS}"
  training.save_interval="${SAVE_INTERVAL}"
  training.use_tqdm=false
  training.progress_log_interval=1000
  training.resume=false
  training.resume_optimizers=false
  training.auto_continue=false
  rollout.enabled=false
  logging.mode=disabled
  train_dataloader.num_workers="${NUM_WORKERS}"
  train_dataloader.persistent_workers=true
)

cd "${ROOT}"
if [[ "${DRY_RUN}" == "1" ]]; then
  printf '%q ' "${CMD[@]}"
  printf '\n'
  exit 0
fi

"${CMD[@]}"
