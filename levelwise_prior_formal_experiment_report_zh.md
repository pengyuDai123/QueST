# Level-Wise Prior 正式实验报告

## 1. 实验目的

验证在**不修改 tokenizer / decoder** 的前提下，仅将 `Stage 1` 的 prior 训练目标从 packed token 分类改为 level-wise 分类，是否能够缓解你已经观察到的监督失配问题。

本次实验对应你的核心假设：

- 现有 packed token one-hot 监督会把“局部 level 偏差”当作“完全错类”；
- 若改成每个 FSQ 维度单独预测，prior 应该更容易学习局部几何结构；
- 即使 exact packed token match 不一定上升，动作误差仍可能下降。

## 2. 实现内容

### 2.1 代码改动

核心改动文件：

- [`quest/algos/quest_modules/skill_gpt.py`](/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py)
- [`quest/algos/quest.py`](/home/robot/QueST/quest/algos/quest.py)
- [`quest/algos/quest_modules/skill_vae.py`](/home/robot/QueST/quest/algos/quest_modules/skill_vae.py)
- [`config/algo/quest.yaml`](/home/robot/QueST/config/algo/quest.yaml)
- [`analyze_token_stability.py`](/home/robot/QueST/analyze_token_stability.py)

### 2.2 结构设计

实现方式不是把 token 序列改成更长的 level 序列，而是：

- 仍使用 packed token 作为 prior 的输入序列；
- `SkillGPT` 输出时改成“每个 FSQ 维度一个分类 head”；
- 推理时把各 level 的预测重新打包成 packed index，再送给 autoencoder decoder。

因此，这个版本只改 prior 的监督几何，不改 tokenizer 的离散化方式。

## 3. 实验设置

### 3.1 基线

基线结果来自：

- [`baseline summary.txt`](/home/robot/QueST/experiments/token_stability_analysis/libero/LIBERO_OBJECT/quest_tramoe/training_ablation_short_v1/baseline_ds4_cb1000/stage_1/summary.txt)

### 3.2 Level-Wise Prior

正式实验结果：

- [`levelwise summary.txt`](/home/robot/QueST/experiments/token_stability_analysis/libero/LIBERO_OBJECT/quest_tramoe/levelwise_prior_formal_short_v1/levelwise_only/0/stage_1/summary.txt)

训练 checkpoint：

- [`levelwise checkpoint`](/home/robot/QueST/experiments/libero/LIBERO_OBJECT/quest_tramoe/levelwise_prior_formal_short_v1/levelwise_only/0/stage_1/multitask_model.pth)

### 3.3 预算

与前面的短程基线保持一致：

- 同一个 FSQ `Stage 0` tokenizer checkpoint 初始化
- 只重训 `Stage 1`
- `n_epochs = 6`
- `cut = 50`
- `batch_size = 64`
- `rollout = false`

因此结论针对的是“机制是否有效”，不是最终 fully-converged 上界。

## 4. 结果

### 4.1 Tokenizer 指标

基线：

- `packed_flip_rate = 0.285897`
- `level_flip_rate = 0.101923`
- `oracle_recon_mae = 0.097929`

Level-wise：

- `packed_flip_rate = 0.285897`
- `level_flip_rate = 0.102244`
- `oracle_recon_mae = 0.097929`

结论：

- tokenizer 完全没有本质变化；
- 说明这次提升如果存在，一定来自 prior 目标本身，而不是 tokenizer 变好了。

### 4.2 Prior 动作误差

基线：

- `oracle_action_mae = 0.077734`
- `prior_action_mae = 0.119607`
- `prior_minus_oracle_mae_gap = 0.041873`

Level-wise：

- `oracle_action_mae = 0.077734`
- `prior_action_mae = 0.109703`
- `prior_minus_oracle_mae_gap = 0.031969`

相对基线变化：

- `prior_action_mae` 下降 `0.009904`
- `prior_minus_oracle_mae_gap` 下降 `0.009904`

这是当前最关键的结果。  
因为 `oracle_action_mae` 完全没变，所以提升不是 decoder 变强，而是 prior 预测出来的 token 更适合生成动作。

### 4.3 Teacher Forcing / Autoregressive 指标

基线：

- `teacher_forcing_token_nll = 2.418471`
- `teacher_forcing_token_accuracy = 0.457002`
- `autoregressive_token_match_rate = 0.365430`
- `autoregressive_level_match_rate = 0.704221`

Level-wise：

- `teacher_forcing_token_nll = 2.196724`
- `teacher_forcing_token_accuracy = 0.458955`
- `autoregressive_token_match_rate = 0.358916`
- `autoregressive_level_match_rate = 0.727693`

解释：

- `teacher_forcing NLL` 明显下降；
- `teacher_forcing accuracy` 小幅上升；
- `packed token exact match` 略降；
- `level match rate` 明显上升。

这组组合非常有解释力：

- prior 并没有更擅长命中“完全相同的 packed token”；
- 但它更擅长命中“局部正确的 level 组合”；
- 正是这种几何上更接近的错误，使最终动作误差下降。

### 4.4 Hybrid Prefix

基线：

- `prefix_0 = 0.119607`
- `prefix_2 = 0.114594`
- `prefix_4 = 0.101375`
- `prefix_6 = 0.092361`
- `prefix_8 = 0.077734`

Level-wise：

- `prefix_0 = 0.109703`
- `prefix_2 = 0.106076`
- `prefix_4 = 0.098485`
- `prefix_6 = 0.091078`
- `prefix_8 = 0.077734`

结论：

- 在 `prefix=0` 时 improvement 最大；
- 前缀越长，两者越接近；
- 这说明 level-wise prior 的收益主要来自“自回归预测阶段的 token 几何更合理”，而不是 oracle decoder 端的变化。

## 5. 结论

这次正式实验支持如下判断：

1. `level-wise prior` 是有效的。
2. 它的收益不来自 tokenizer 改善，而来自 prior 监督目标更贴合 FSQ 几何结构。
3. packed exact match 并不是最重要指标；更关键的是 level 级别的局部正确性。
4. 你的原始判断是对的：很多 packed token 错误其实只是局部 level 偏差，用 one-hot packed CE 会过度惩罚这些“近错”。

## 6. 当前最合理的下一步

基于这次结果，优先级建议如下：

1. 保留 `level-wise prior`，因为它已经给出明确正收益。
2. 将它和你前面做过的连续 residual/refiner 组合。
3. 如果继续往前推，可以尝试：
   - level-wise loss 加权
   - packed + level 联合监督
   - 邻域感知的 soft target

当前证据已经足够说明：  
相比继续折腾量化器，**改 prior 目标**才是更有价值的主线。
