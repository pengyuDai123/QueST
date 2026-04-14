## Level-Wise Best Runbook

This runbook fixes the current best-performing structured supervision setup:

- `algo=quest_levelwise_best`
- `policy_prior.prediction_mode=level`
- `level_ordinal_loss_weight=0.1`

### Stage 0

```bash
python train.py --config-name=train_autoencoder.yaml \
  task=libero_object \
  algo=quest \
  exp_name=levelwise_best_full_origcfg_v2 \
  variant_name=cotracker_agentview_hi \
  algo.skill_block_size=32 \
  algo.downsample_factor=4 \
  training.use_amp=false \
  train_dataloader.num_workers=6 \
  seed=0
```

### Stage 1

```bash
CUDA_VISIBLE_DEVICES=1 python train.py --config-name=train_prior.yaml \
  task=libero_object \
  algo=quest_levelwise_best \
  exp_name=levelwise_best_full_origcfg_v2 \
  variant_name=cotracker_agentview_hi \
  checkpoint_path=/home/robot/QueST/experiments/libero/LIBERO_OBJECT/quest_tramoe/moe_full_stage0_100_stage1_100_20260308/stage_0/multitask_model.pth \
  training.auto_continue=false \
  training.use_tqdm=false \
  rollout.enabled=false \
  train_dataloader.num_workers=6 \
  train_dataloader.persistent_workers=true \
  seed=0
```

### Final Eval50

```bash
CUDA_VISIBLE_DEVICES=1 python evaluate.py \
  task=libero_object \
  algo=quest_levelwise_best \
  exp_name=levelwise_best_full_origcfg_v2_eval50 \
  variant_name=cotracker_agentview_hi \
  checkpoint_path=/home/robot/QueST/experiments/libero/LIBERO_OBJECT/quest_levelwise_best/levelwise_best_full_origcfg_v2/cotracker_agentview_hi/0/stage_1/multitask_model_epoch_0100.pth \
  rollout.rollouts_per_env=50 \
  rollout.num_parallel_envs=1 \
  rollout.n_video=0 \
  seed=0
```
