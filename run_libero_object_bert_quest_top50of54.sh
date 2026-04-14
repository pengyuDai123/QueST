#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/robot/QueST"
TASK_NAME="${TASK_NAME:-libero_object}"
ALGO_NAME="${ALGO_NAME:-quest}"
EXP_NAME="${EXP_NAME:-bert_top50of54}"
VARIANT_NAME="${VARIANT_NAME:-block_32_ds_4}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda:1}"
DATA_PREFIX="${DATA_PREFIX:-/home/robot/QueST/data}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/libero/LIBERO_OBJECT/quest/final/block_32_ds_4/0/stage_1/multitask_model_epoch_0100.pth}"
NUM_PARALLEL_ENVS="${NUM_PARALLEL_ENVS:-5}"
TOP_M="${TOP_M:-54}"
TOP_K="${TOP_K:-50}"

cd "${ROOT}"
GPU_ID="${DEVICE#cuda:}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
# LIBERO offscreen rendering expects EGL to target the same physical GPU.
export MUJOCO_EGL_DEVICE_ID="${GPU_ID}"
export PYTHONUNBUFFERED=1

if [[ ! -f "${CHECKPOINT_PATH}" ]]; then
  echo "Missing BERT checkpoint: ${CHECKPOINT_PATH}" >&2
  exit 1
fi

python -u evaluate_success_verbose.py \
  task="${TASK_NAME}" \
  algo="${ALGO_NAME}" \
  exp_name="${EXP_NAME}" \
  variant_name="${VARIANT_NAME}" \
  output_prefix="${OUTPUT_PREFIX}" \
  data_prefix="${DATA_PREFIX}" \
  device="cuda:0" \
  checkpoint_path="${CHECKPOINT_PATH}" \
  rollout.num_parallel_envs="${NUM_PARALLEL_ENVS}" \
  rollout.rollouts_per_env="${TOP_M}" \
  task.env_runner.metric_rollouts_per_env="${TOP_K}" \
  task.env_runner.rollout_selection=topk \
  seed="${SEED}"
