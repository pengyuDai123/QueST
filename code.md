<!-- 
  2. Stage-0（autoencoder，通常先用 quest）

  python train.py --config-name=train_autoencoder.yaml \
    task=libero_object \
    algo=quest \
    exp_name=tramoe_full_v1 \
    variant_name=cotracker_agentview_hi \
    algo.skill_block_size=32 \
    algo.downsample_factor=4 \
    training.use_amp=false \
    train_dataloader.num_workers=6 \
    seed=0
  3. Stage-1（quest_tramoe）

  python train.py --config-name=train_prior.yaml \
    task=libero_object \
    algo=quest_tramoe \
    variant_name=cotracker_agentview_hi \
    algo.skill_block_size=32 \
    algo.downsample_factor=4 \
    checkpoint_path=./experiments/libero/LIBERO_OBJECT/quest/tramoe_full_v4/cotracker_agentview_hi/0/stage_0 \
    training.auto_continue=false \
    training.use_amp=false \
    train_dataloader.num_workers=6 \
    train_dataloader.persistent_workers=true \
    rollout.num_parallel_envs=5 \
    seed=0
  4. Stage-2（finetune）

  python train.py --config-name=train_fewshot.yaml \
    task=libero_object \
    algo=quest_tramoe \
    exp_name=tramoe_full_v4 \
    variant_name=cotracker_agentview_hi \
    algo.skill_block_size=32 \
    algo.downsample_factor=4 \
    algo.l1_loss_scale=10 \
    training.auto_continue=true \
    training.use_amp=false \
    train_dataloader.num_workers=6 \
    train_dataloader.persistent_workers=true \
    rollout.num_parallel_envs=5 \
    rollout.rollouts_per_env=5 \
  5. 评估（比如评估 stage-2）

    stage=2 \
    rollout.rollouts_per_env=50 \
    rollout.num_parallel_envs=5 \
    seed=0
  如果你重复同一个实验名导致目录占用，改 exp_name/variant_name 或加 make_unique_experiment_dir=true。 -->



  (quest) u2024111050@n1:~/DPY/QueST$ /home/u2024111050/DPY/QueST/scripts/quest/main.sh
[robosuite WARNING] No private macro file found! (macros.py:53)
[robosuite WARNING] It is recommended to use a private macro file (macros.py:54)
[robosuite WARNING] To setup, run: python /home/u2024111050/.conda/envs/quest/lib/python3.10/site-packages/robosuite/scripts/setup_macros.py (macros.py:55)
starting from scratch
Error executing job with overrides: []
Traceback (most recent call last):
  File "/home/u2024111050/DPY/QueST/train.py", line 3954, in main
    dataset = instantiate(cfg.task.dataset)
  File "/home/u2024111050/.conda/envs/quest/lib/python3.10/site-packages/hydra/_internal/instantiate/_instantiate2.py", line 220, in instantiate
    OmegaConf.resolve(config)
omegaconf.errors.InterpolationKeyError: Interpolation key 'task.demos_per_env' not found

Set the environment variable HYDRA_FULL_ERROR=1 for a complete stack trace.
[robosuite WARNING] No private macro file found! (macros.py:53)
[robosuite WARNING] It is recommended to use a private macro file (macros.py:54)
[robosuite WARNING] To setup, run: python /home/u2024111050/.conda/envs/quest/lib/python3.10/site-packages/robosuite/scripts/setup_macros.py (macros.py:55)
Error executing job with overrides: ['task=libero_object', 'algo=quest_tramoe', 'variant_name=cotracker_agentview_hi', 'algo.skill_block_size=32', 'algo.downsample_factor=4', 'checkpoint_path=./experiments/libero/LIBERO_OBJECT/quest/tramoe_full_v1/cotracker_agentview_hi/0/stage_0', 'training.auto_continue=false', 'training.use_amp=false', 'train_dataloader.num_workers=6', 'train_dataloader.persistent_workers=true', 'rollout.num_parallel_envs=5', 'seed=49']
Traceback (most recent call last):
  File "/home/u2024111050/DPY/QueST/train.py", line 3932, in main
    checkpoint_path = utils.get_latest_checkpoint(checkpoint_path)
  File "/home/u2024111050/DPY/QueST/quest/utils/utils.py", line 681, in get_latest_checkpoint
    onlyfiles = [f for f in os.listdir(checkpoint_dir) if os.path.isfile(os.path.join(checkpoint_dir, f))]
FileNotFoundError: [Errno 2] No such file or directory: './experiments/libero/LIBERO_OBJECT/quest/tramoe_full_v1/cotracker_agentview_hi/0/stage_0'

Set the environment variable HYDRA_FULL_ERROR=1 for a complete stack trace.


python evaluate.py \
    task=libero_object \
    algo=quest_tramoe \
    exp_name=tramoe_full_v4 \
    variant_name=cotracker_agentview_hi \
    stage=2 \
    rollout.rollouts_per_env=50 \
    rollout.num_parallel_envs=5 \
    training.use_tqdm=false \
    seed=49

  如果要评估指定权重，再加一项：

  checkpoint_path=./experiments/libero/LIBERO_OBJECT/quest_tramoe/tramoe_full_v4/cotracker_agentview_hi/49/stage_2/multitask_model_epoch_0100.pth

  放到同一条 python evaluate.py ... 命令末尾即可。



参考点 A：从稀疏到稠密的架构 (Figure 3b)
现状： CoTracker 只能跟踪视频中的几个点，或者帧率较低。
论文做法：
Tokenizer： 将稀疏的轨迹点Θ（Sparse Trajectory）进行 Token 化。
Feature Fusion： 提取视频的 Visual Features。
Cross-Attention： 将“稀疏轨迹 Token”作为 Query，去 Cross-Attend “视频特征”。
Feed Forward： 输出高频、平滑的 Dense Trajectory。
对你的启发：
不要直接把 CoTracker的(u,v)坐标简单拼接到 QueST 里。
你可以构建一个小的 "Trajectory Adapter"（类似论文中的 Decoder）。
输入： CoTracker 的 2D 轨迹 + 当前图像特征。
输出： 一个与图像特征对齐的、隐含了运动趋势的 Trajectory Embedding。
好处：这能让你的 QueST 模型利用图像上下文，自动补全 CoTracker 丢失的细节或平滑抖动。
 


 # Stage-0: 训练 autoencoder
    algo=quest \
    algo.skill_block_size=32 \
    algo.downsample_factor=4 \
    training.use_amp=false \
    train_dataloader.num_workers=6 \
    seed=0

  # Stage-1: 训练 prior + 轨迹适配器
  python train.py --config-name=train_prior.yaml \
    task=libero_object \
    algo=quest_tramoe_adapter \
    exp_name=tramoe_adapter_v1 \
    variant_name=cotracker_agentview_hi \
    algo.skill_block_size=32 \
    algo.downsample_factor=4 \
    checkpoint_path=./experiments/libero/LIBERO_OBJECT/quest/tramoe_adapter_v1/cotracker_agentview_hi/0/stage_0 \
    training.auto_continue=false \
    training.use_amp=false \
    train_dataloader.num_workers=6 \
    train_dataloader.persistent_workers=true \
    rollout.num_parallel_envs=5 \
    seed=0