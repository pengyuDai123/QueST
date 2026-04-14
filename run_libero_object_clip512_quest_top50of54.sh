#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/robot/QueST"
TASK_NAME="${TASK_NAME:-libero_object}"
ALGO_NAME="${ALGO_NAME:-quest}"
EXP_NAME="${EXP_NAME:-clip512_final}"
VARIANT_NAME="${VARIANT_NAME:-block_32_ds_4}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cuda:1}"
DATA_PREFIX="${DATA_PREFIX:-/home/robot/QueST/data}"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/experiments/experiments}"
CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-/media/robot/4fd26838-c0a6-4483-a642-7e6c0b988221/dpy/clip-vit-base-patch32}"
NUM_WORKERS="${NUM_WORKERS:-6}"
NUM_PARALLEL_ENVS="${NUM_PARALLEL_ENVS:-5}"
TOP_M="${TOP_M:-54}"
TOP_K="${TOP_K:-50}"
TRAIN_STAGE0="${TRAIN_STAGE0:-1}"
TRAIN_STAGE1="${TRAIN_STAGE1:-1}"
RUN_EVAL="${RUN_EVAL:-1}"
EVAL_EXP_NAME="${EVAL_EXP_NAME:-clip512_top50of54}"

BENCHMARK_NAME="LIBERO_OBJECT"
STAGE0_DIR="${OUTPUT_PREFIX}/libero/${BENCHMARK_NAME}/${ALGO_NAME}/${EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_0"
STAGE1_DIR="${OUTPUT_PREFIX}/libero/${BENCHMARK_NAME}/${ALGO_NAME}/${EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1"
EVAL_DIR="${OUTPUT_PREFIX}/evaluate/libero/${BENCHMARK_NAME}/${ALGO_NAME}/${EVAL_EXP_NAME}/${VARIANT_NAME}/${SEED}/stage_1"

cd "${ROOT}"
export CUDA_VISIBLE_DEVICES="${DEVICE#cuda:}"
export QUEST_CLIP_MODEL_PATH="${CLIP_MODEL_PATH}"
unset QUEST_TASK_EMB_PAD_TO_DIM

if [[ ! -d "${DATA_PREFIX}/libero/libero_object" ]]; then
  echo "Missing LIBERO_OBJECT data directory: ${DATA_PREFIX}/libero/libero_object" >&2
  exit 1
fi

if [[ ! -d "${CLIP_MODEL_PATH}" ]]; then
  echo "Missing CLIP model directory: ${CLIP_MODEL_PATH}" >&2
  exit 1
fi

COMMON_OVERRIDES=(
  "task.task_embedding_format=clip"
  "task.shape_meta.task.dim=512"
)

if [[ "${TRAIN_STAGE0}" == "1" && ! -f "${STAGE0_DIR}/multitask_model_epoch_0100.pth" ]]; then
  python -u train.py --config-name=train_autoencoder.yaml \
    task="${TASK_NAME}" \
    algo="${ALGO_NAME}" \
    exp_name="${EXP_NAME}" \
    variant_name="${VARIANT_NAME}" \
    output_prefix="${OUTPUT_PREFIX}" \
    data_prefix="${DATA_PREFIX}" \
    device="cuda:0" \
    "${COMMON_OVERRIDES[@]}" \
    training.use_tqdm=true \
    training.save_all_checkpoints=true \
    training.use_amp=false \
    train_dataloader.persistent_workers=true \
    train_dataloader.num_workers="${NUM_WORKERS}" \
    make_unique_experiment_dir=false \
    algo.skill_block_size=32 \
    algo.downsample_factor=4 \
    seed="${SEED}"
fi

if [[ "${TRAIN_STAGE1}" == "1" && ! -f "${STAGE1_DIR}/multitask_model_epoch_0100.pth" ]]; then
  python -u train.py --config-name=train_prior.yaml \
    task="${TASK_NAME}" \
    algo="${ALGO_NAME}" \
    exp_name="${EXP_NAME}" \
    variant_name="${VARIANT_NAME}" \
    output_prefix="${OUTPUT_PREFIX}" \
    data_prefix="${DATA_PREFIX}" \
    device="cuda:0" \
    "${COMMON_OVERRIDES[@]}" \
    training.use_tqdm=true \
    training.save_all_checkpoints=true \
    training.use_amp=false \
    train_dataloader.persistent_workers=true \
    train_dataloader.num_workers="${NUM_WORKERS}" \
    make_unique_experiment_dir=false \
    algo.skill_block_size=32 \
    algo.downsample_factor=4 \
    training.auto_continue=true \
    rollout.num_parallel_envs="${NUM_PARALLEL_ENVS}" \
    rollout.rollouts_per_env=5 \
    seed="${SEED}"
fi

if [[ "${RUN_EVAL}" == "1" ]]; then
  python -u evaluate_success_verbose.py \
    task="${TASK_NAME}" \
    algo="${ALGO_NAME}" \
    exp_name="${EVAL_EXP_NAME}" \
    variant_name="${VARIANT_NAME}" \
    output_prefix="${OUTPUT_PREFIX}" \
    data_prefix="${DATA_PREFIX}" \
    device="cuda:0" \
    "${COMMON_OVERRIDES[@]}" \
    checkpoint_path="${STAGE1_DIR}/multitask_model_epoch_0100.pth" \
    rollout.num_parallel_envs="${NUM_PARALLEL_ENVS}" \
    rollout.rollouts_per_env="${TOP_M}" \
    task.env_runner.metric_rollouts_per_env="${TOP_K}" \
    task.env_runner.rollout_selection=topk \
    seed="${SEED}"
fi

printf 'stage0_dir=%s\nstage1_dir=%s\neval_dir=%s\n' "${STAGE0_DIR}" "${STAGE1_DIR}" "${EVAL_DIR}"
