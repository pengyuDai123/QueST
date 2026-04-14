#!/usr/bin/env bash
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true

ROOT="/home/robot/QueST"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/formal_moe_tgca_softmix_ablation}"
MOE_INIT_CKPT="${MOE_INIT_CKPT:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments/libero/LIBERO_OBJECT/quest_tramoe/moe_full_stage0_100_stage1_100_20260308/stage_0/multitask_model.pth}"
VARIANT_NAME="${VARIANT_NAME:-block_32_ds_4/0}"
DEVICE="${DEVICE:-cuda:1}"
SEED="${SEED:-1}"
MOE_EPOCHS="${MOE_EPOCHS:-32}"
TGCA_EPOCHS="${TGCA_EPOCHS:-3}"
NUM_PARALLEL_ENVS="${NUM_PARALLEL_ENVS:-5}"
TOP_M="${TOP_M:-60}"
TOP_K="${TOP_K:-50}"
ROLL_OUTS_PER_ENV="${ROLL_OUTS_PER_ENV:-${TOP_M}}"
METRIC_ROLLOUTS_PER_ENV="${METRIC_ROLLOUTS_PER_ENV:-${TOP_K}}"
DRY_RUN="${DRY_RUN:-0}"

MOE_EXP_NAME="${MOE_EXP_NAME:-formal_ablation_moe_stage1}"
TGCA_EXP_NAME="${TGCA_EXP_NAME:-formal_ablation_moe_tgca_shortft}"
EVAL_MOE_NOSOFT_EXP_NAME="${EVAL_MOE_NOSOFT_EXP_NAME:-formal_ablation_moe_nosoft_top${TOP_K}of${TOP_M}}"
EVAL_MOE_SOFT_EXP_NAME="${EVAL_MOE_SOFT_EXP_NAME:-formal_ablation_moe_softmix_top${TOP_K}of${TOP_M}}"
EVAL_TGCA_NOSOFT_EXP_NAME="${EVAL_TGCA_NOSOFT_EXP_NAME:-formal_ablation_moe_tgca_nosoft_top${TOP_K}of${TOP_M}}"
EVAL_TGCA_SOFT_EXP_NAME="${EVAL_TGCA_SOFT_EXP_NAME:-formal_ablation_moe_tgca_softmix_top${TOP_K}of${TOP_M}}"

SOFT_TEMPERATURE="${SOFT_TEMPERATURE:-0.5}"
SOFT_ENTROPY_THRESHOLD="${SOFT_ENTROPY_THRESHOLD:-1.9}"
SOFT_TOP_P="${SOFT_TOP_P:-0.8}"
SOFT_CANDIDATE_STRATEGY="${SOFT_CANDIDATE_STRATEGY:-topp}"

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

run_eval() {
  local algo_name="$1"
  local exp_name="$2"
  local checkpoint_path="$3"
  shift 3
  local eval_dir="${OUTPUT_PREFIX}/evaluate/libero/LIBERO_OBJECT/${algo_name}/${exp_name}/${VARIANT_NAME}/${SEED}/stage_1"
  if [[ -f "${eval_dir}/data.json" ]]; then
    echo "[skip] reuse evaluation: ${eval_dir}/data.json"
    return 0
  fi

  echo "[run] evaluation ${exp_name}"
  run_step python -u "${ROOT}/evaluate_success_verbose.py" \
    task=libero_object \
    "algo=${algo_name}" \
    stage=1 \
    "exp_name=${exp_name}" \
    "variant_name=${VARIANT_NAME}" \
    "output_prefix=${OUTPUT_PREFIX}" \
    "checkpoint_path=${checkpoint_path}" \
    "device=${DEVICE}" \
    "seed=${SEED}" \
    make_unique_experiment_dir=false \
    "rollout.num_parallel_envs=${NUM_PARALLEL_ENVS}" \
    "rollout.rollouts_per_env=${ROLL_OUTS_PER_ENV}" \
    "task.env_runner.metric_rollouts_per_env=${METRIC_ROLLOUTS_PER_ENV}" \
    task.env_runner.rollout_selection=topk \
    "$@"
}

if [[ ! -e "${MOE_INIT_CKPT}" ]]; then
  echo "MoE init checkpoint not found: ${MOE_INIT_CKPT}" >&2
  exit 1
fi

cd "${ROOT}"

MOE_STAGE_DIR="${OUTPUT_PREFIX}/libero/LIBERO_OBJECT/quest_levelwise_backbone_moe_mainline/${MOE_EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1"
TGCA_STAGE_DIR="${OUTPUT_PREFIX}/libero/LIBERO_OBJECT/quest_levelwise_backbone_moe_softmix_tgca/${TGCA_EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1"

if MOE_CKPT="$(latest_checkpoint "${MOE_STAGE_DIR}")"; then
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
  if [[ "${DRY_RUN}" == "1" ]]; then
    MOE_CKPT="${MOE_STAGE_DIR}/multitask_model.pth"
  else
    MOE_CKPT="$(latest_checkpoint "${MOE_STAGE_DIR}")"
  fi
fi

if TGCA_CKPT="$(latest_checkpoint "${TGCA_STAGE_DIR}")"; then
  echo "[skip] reuse TGCA checkpoint: ${TGCA_CKPT}"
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
  if [[ "${DRY_RUN}" == "1" ]]; then
    TGCA_CKPT="${TGCA_STAGE_DIR}/multitask_model.pth"
  else
    TGCA_CKPT="$(latest_checkpoint "${TGCA_STAGE_DIR}")"
  fi
fi

run_eval \
  quest_levelwise_backbone_moe_mainline \
  "${EVAL_MOE_NOSOFT_EXP_NAME}" \
  "${MOE_CKPT}" \
  algo.policy.generation.adaptive_decoding.enabled=false

run_eval \
  quest_levelwise_backbone_moe_mainline \
  "${EVAL_MOE_SOFT_EXP_NAME}" \
  "${MOE_CKPT}" \
  "algo.policy.generation.temperature=${SOFT_TEMPERATURE}" \
  algo.policy.generation.adaptive_decoding.enabled=true \
  "algo.policy.generation.adaptive_decoding.entropy_threshold=${SOFT_ENTROPY_THRESHOLD}" \
  "algo.policy.generation.adaptive_decoding.candidate_strategy=${SOFT_CANDIDATE_STRATEGY}" \
  "algo.policy.generation.adaptive_decoding.soft_top_p=${SOFT_TOP_P}" \
  algo.policy.generation.adaptive_decoding.boundary_only=true \
  algo.policy.generation.adaptive_decoding.anchor_scale=0.0 \
  algo.policy.generation.adaptive_decoding.persistence_window=0 \
  algo.policy.generation.adaptive_decoding.delayed_commitment=false

run_eval \
  quest_levelwise_backbone_moe_softmix_tgca \
  "${EVAL_TGCA_NOSOFT_EXP_NAME}" \
  "${TGCA_CKPT}" \
  algo.policy.generation.adaptive_decoding.enabled=false

run_eval \
  quest_levelwise_backbone_moe_softmix_tgca \
  "${EVAL_TGCA_SOFT_EXP_NAME}" \
  "${TGCA_CKPT}" \
  "algo.policy.generation.temperature=${SOFT_TEMPERATURE}" \
  algo.policy.generation.adaptive_decoding.enabled=true \
  "algo.policy.generation.adaptive_decoding.entropy_threshold=${SOFT_ENTROPY_THRESHOLD}" \
  "algo.policy.generation.adaptive_decoding.candidate_strategy=${SOFT_CANDIDATE_STRATEGY}" \
  "algo.policy.generation.adaptive_decoding.soft_top_p=${SOFT_TOP_P}" \
  algo.policy.generation.adaptive_decoding.boundary_only=true \
  algo.policy.generation.adaptive_decoding.anchor_scale=0.0 \
  algo.policy.generation.adaptive_decoding.persistence_window=0 \
  algo.policy.generation.adaptive_decoding.delayed_commitment=false

if [[ "${DRY_RUN}" != "1" ]]; then
  export OUTPUT_PREFIX VARIANT_NAME SEED
  export EVAL_MOE_NOSOFT_EXP_NAME EVAL_MOE_SOFT_EXP_NAME
  export EVAL_TGCA_NOSOFT_EXP_NAME EVAL_TGCA_SOFT_EXP_NAME
  python - <<'PY'
import json
import os
from pathlib import Path

output_prefix = Path(os.environ["OUTPUT_PREFIX"])
variant_name = os.environ["VARIANT_NAME"]
seed = os.environ["SEED"]
summary_path = output_prefix / "formal_ablation_summary.json"
rows = []
jobs = [
    ("moe_no_softmix", "quest_levelwise_backbone_moe_mainline", os.environ["EVAL_MOE_NOSOFT_EXP_NAME"]),
    ("moe_softmix", "quest_levelwise_backbone_moe_mainline", os.environ["EVAL_MOE_SOFT_EXP_NAME"]),
    ("moe_tgca_no_softmix", "quest_levelwise_backbone_moe_softmix_tgca", os.environ["EVAL_TGCA_NOSOFT_EXP_NAME"]),
    ("moe_tgca_softmix", "quest_levelwise_backbone_moe_softmix_tgca", os.environ["EVAL_TGCA_SOFT_EXP_NAME"]),
]
for label, algo_name, exp_name in jobs:
    data_path = output_prefix / "evaluate" / "libero" / "LIBERO_OBJECT" / algo_name / exp_name / variant_name / seed / "stage_1" / "data.json"
    if not data_path.exists():
        continue
    payload = json.load(open(data_path))
    rollout = payload["rollout"]
    rows.append({
        "label": label,
        "algo_name": algo_name,
        "exp_name": exp_name,
        "data_path": str(data_path),
        "overall_success_rate": rollout["overall_success_rate"],
        "overall_average_reward": rollout["overall_average_reward"],
        "environments_solved": rollout["environments_solved"],
        "candidate_rollouts_per_env": rollout["candidate_rollouts_per_env"],
        "selected_rollouts_per_env": rollout["selected_rollouts_per_env"],
        "rollout_selection": rollout["rollout_selection"],
    })
with open(summary_path, "w") as f:
    json.dump({"results": rows}, f, indent=2)
print(summary_path)
PY
fi

echo "moe_checkpoint=${MOE_CKPT}"
echo "tgca_checkpoint=${TGCA_CKPT}"
echo "summary_path=${OUTPUT_PREFIX}/formal_ablation_summary.json"
