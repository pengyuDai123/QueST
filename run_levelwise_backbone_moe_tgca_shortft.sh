#!/usr/bin/env bash
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true

ROOT="/home/robot/QueST"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/combined}"
BASE_CKPT="${BASE_CKPT:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/libero/LIBERO_OBJECT/quest/final/block_32_ds_4/0/stage_1/multitask_model_epoch_0100.pth}"
EXP_NAME="${EXP_NAME:-levelwise_backbone_moe_softmix_tgca_shortft}"
VARIANT_NAME="${VARIANT_NAME:-block_32_ds_4/0}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-1}"
EPOCHS="${EPOCHS:-3}"

if [[ ! -e "${BASE_CKPT}" ]]; then
  echo "Base checkpoint not found: ${BASE_CKPT}" >&2
  exit 1
fi

cd "${ROOT}"
python -u train.py --config-name=train_prior.yaml \
  task=libero_object \
  algo=quest_levelwise_backbone_moe_softmix_tgca \
  stage=1 \
  exp_name="${EXP_NAME}" \
  variant_name="${VARIANT_NAME}" \
  output_prefix="${OUTPUT_PREFIX}" \
  checkpoint_path="${BASE_CKPT}" \
  device="${DEVICE}" \
  seed="${SEED}" \
  make_unique_experiment_dir=false \
  training.n_epochs="${EPOCHS}" \
  training.save_interval=1 \
  training.log_interval=50 \
  training.progress_log_interval=20 \
  training.use_tqdm=false \
  training.only_train_learnable_tgca=true \
  training.resume=false \
  training.resume_optimizers=false \
  training.load_obs=true \
  training.cut=0 \
  rollout.enabled=false \
  logging.mode=disabled \
  algo.lr=1e-4
