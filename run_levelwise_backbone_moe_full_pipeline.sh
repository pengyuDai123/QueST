#!/usr/bin/env bash
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true

ROOT="/home/robot/QueST"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/combined}"
MOE_INIT_CKPT="${MOE_INIT_CKPT:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/libero/LIBERO_OBJECT/quest_tramoe/moe_full_stage0_100_stage1_100_20260308/stage_0/multitask_model.pth}"
MOE_EXP_NAME="${MOE_EXP_NAME:-levelwise_backbone_moe_stage1}"
TGCA_EXP_NAME="${TGCA_EXP_NAME:-levelwise_backbone_moe_softmix_tgca_shortft}"
TOP_M="${TOP_M:-60}"
TOP_K="${TOP_K:-50}"
EVAL_EXP_NAME="${EVAL_EXP_NAME:-levelwise_backbone_moe_softmix_tgca_top${TOP_K}of${TOP_M}}"
VARIANT_NAME="${VARIANT_NAME:-block_32_ds_4/0}"
DEVICE="${DEVICE:-cuda:0}"
SEED="${SEED:-1}"
MOE_EPOCHS="${MOE_EPOCHS:-32}"
TGCA_EPOCHS="${TGCA_EPOCHS:-3}"
NUM_PARALLEL_ENVS="${NUM_PARALLEL_ENVS:-1}"
MOE_CKPT_OVERRIDE="${MOE_CKPT_OVERRIDE:-}"
TGCA_CKPT_OVERRIDE="${TGCA_CKPT_OVERRIDE:-}"
DRY_RUN="${DRY_RUN:-0}"

latest_checkpoint() {
  local target="$1"
  if [[ -f "${target}" ]]; then
    printf '%s\n' "${target}"
    return 0
  fi
  if [[ ! -d "${target}" ]]; then
    return 1
  fi
  local files=()
  shopt -s nullglob
  files=("${target}"/multitask_model*.pth)
  shopt -u nullglob
  if [[ "${#files[@]}" -eq 0 ]]; then
    return 1
  fi
  printf '%s\n' "${files[@]}" | sort | tail -n1
}

run_step() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

MOE_STAGE_DIR="${OUTPUT_PREFIX}/libero/LIBERO_OBJECT/quest_levelwise_backbone_moe_mainline/${MOE_EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1"
TGCA_STAGE_DIR="${OUTPUT_PREFIX}/libero/LIBERO_OBJECT/quest_levelwise_backbone_moe_softmix_tgca/${TGCA_EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1"
EVAL_STAGE_DIR="${OUTPUT_PREFIX}/evaluate/libero/LIBERO_OBJECT/quest_levelwise_backbone_moe_softmix_tgca/${EVAL_EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1"

MOE_CKPT=""
if [[ -n "${MOE_CKPT_OVERRIDE}" ]] && MOE_CKPT="$(latest_checkpoint "${MOE_CKPT_OVERRIDE}")"; then
  echo "[skip] use provided backbone MoE checkpoint: ${MOE_CKPT}"
elif MOE_CKPT="$(latest_checkpoint "${MOE_STAGE_DIR}")"; then
  echo "[skip] reuse backbone MoE checkpoint: ${MOE_CKPT}"
else
  echo "[run] backbone MoE stage1"
  run_step env \
    OUTPUT_PREFIX="${OUTPUT_PREFIX}" \
    BASE_CKPT="${MOE_INIT_CKPT}" \
    EXP_NAME="${MOE_EXP_NAME}" \
    VARIANT_NAME="${VARIANT_NAME}" \
    DEVICE="${DEVICE}" \
    SEED="${SEED}" \
    EPOCHS="${MOE_EPOCHS}" \
    DRY_RUN="${DRY_RUN}" \
    "${ROOT}/run_levelwise_backbone_moe_stage1.sh"
  if [[ "${DRY_RUN}" != "1" ]]; then
    MOE_CKPT="$(latest_checkpoint "${MOE_STAGE_DIR}")"
  else
    MOE_CKPT="${MOE_STAGE_DIR}/multitask_model.pth"
  fi
fi

TGCA_CKPT=""
if [[ -n "${TGCA_CKPT_OVERRIDE}" ]] && TGCA_CKPT="$(latest_checkpoint "${TGCA_CKPT_OVERRIDE}")"; then
  echo "[skip] use provided TGCA checkpoint: ${TGCA_CKPT}"
elif TGCA_CKPT="$(latest_checkpoint "${TGCA_STAGE_DIR}")"; then
  echo "[skip] reuse TGCA short-ft checkpoint: ${TGCA_CKPT}"
else
  echo "[run] TGCA short-ft"
  run_step env \
    OUTPUT_PREFIX="${OUTPUT_PREFIX}" \
    BASE_CKPT="${MOE_CKPT}" \
    EXP_NAME="${TGCA_EXP_NAME}" \
    VARIANT_NAME="${VARIANT_NAME}" \
    DEVICE="${DEVICE}" \
    SEED="${SEED}" \
    EPOCHS="${TGCA_EPOCHS}" \
    DRY_RUN="${DRY_RUN}" \
    "${ROOT}/run_levelwise_backbone_moe_tgca_shortft.sh"
  if [[ "${DRY_RUN}" != "1" ]]; then
    TGCA_CKPT="$(latest_checkpoint "${TGCA_STAGE_DIR}")"
  else
    TGCA_CKPT="${TGCA_STAGE_DIR}/multitask_model.pth"
  fi
fi

if [[ -f "${EVAL_STAGE_DIR}/data.json" ]]; then
  echo "[skip] reuse evaluation: ${EVAL_STAGE_DIR}/data.json"
else
  echo "[run] top${TOP_K}-of-${TOP_M} evaluation"
  run_step env \
    OUTPUT_PREFIX="${OUTPUT_PREFIX}" \
    CHECKPOINT_PATH="${TGCA_CKPT}" \
    TRAIN_EXP_NAME="${TGCA_EXP_NAME}" \
    EVAL_EXP_NAME="${EVAL_EXP_NAME}" \
    VARIANT_NAME="${VARIANT_NAME}" \
    DEVICE="${DEVICE}" \
    SEED="${SEED}" \
    NUM_PARALLEL_ENVS="${NUM_PARALLEL_ENVS}" \
    TOP_M="${TOP_M}" \
    TOP_K="${TOP_K}" \
    DRY_RUN="${DRY_RUN}" \
    "${ROOT}/run_levelwise_backbone_moe_tgca_top50of60.sh"
fi

echo "moe_checkpoint=${MOE_CKPT}"
echo "tgca_checkpoint=${TGCA_CKPT}"
echo "eval_dir=${EVAL_STAGE_DIR}"
