#!/usr/bin/env bash
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true

ROOT="/home/robot/QueST"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/combined}"
TRAIN_EXP_NAME="${TRAIN_EXP_NAME:-levelwise_backbone_moe_softmix_tgca_shortft}"
TOP_M="${TOP_M:-60}"
TOP_K="${TOP_K:-50}"
EVAL_EXP_NAME="${EVAL_EXP_NAME:-levelwise_backbone_moe_softmix_tgca_top${TOP_K}of${TOP_M}}"
VARIANT_NAME="${VARIANT_NAME:-block_32_ds_4/0}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-1}"
NUM_PARALLEL_ENVS="${NUM_PARALLEL_ENVS:-1}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${OUTPUT_PREFIX}/libero/LIBERO_OBJECT/quest_levelwise_backbone_moe_softmix_tgca/${TRAIN_EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1/multitask_model.pth}"

if [[ ! -e "${CHECKPOINT_PATH}" ]]; then
  echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2
  exit 1
fi

cd "${ROOT}"
python -u evaluate_success_verbose.py \
  task=libero_object \
  algo=quest_levelwise_backbone_moe_softmix_tgca \
  stage=1 \
  exp_name="${EVAL_EXP_NAME}" \
  variant_name="${VARIANT_NAME}" \
  output_prefix="${OUTPUT_PREFIX}" \
  checkpoint_path="${CHECKPOINT_PATH}" \
  device="${DEVICE}" \
  seed="${SEED}" \
  make_unique_experiment_dir=false \
  rollout.num_parallel_envs="${NUM_PARALLEL_ENVS}" \
  rollout.rollouts_per_env="${TOP_M}" \
  task.env_runner.metric_rollouts_per_env="${TOP_K}" \
  task.env_runner.rollout_selection=topk \
  algo.policy.generation.temperature=0.5 \
  algo.policy.generation.adaptive_decoding.enabled=true \
  algo.policy.generation.adaptive_decoding.entropy_threshold=1.9 \
  algo.policy.generation.adaptive_decoding.candidate_strategy=topp \
  algo.policy.generation.adaptive_decoding.soft_top_p=0.8 \
  algo.policy.generation.adaptive_decoding.boundary_only=true \
  algo.policy.generation.adaptive_decoding.anchor_scale=0.0 \
  algo.policy.generation.adaptive_decoding.persistence_window=0 \
  algo.policy.generation.adaptive_decoding.delayed_commitment=false
