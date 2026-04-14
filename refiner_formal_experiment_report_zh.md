# 离散高层 Token + 连续 Residual Refinement 正式实验报告

## 1. 实验目的

验证第三条方案是否有效：

- 保留现有 FSQ 离散高层技能 token；
- 不修改 tokenizer；
- 在 `Stage 1` 的 token prior 之后，增加一个连续 residual/refinement head，
  用于在动作空间对离散解码动作做小幅修正。

核心问题是：该方案能否在**不改善 token 稳定性**的情况下，仅通过动作空间细化，缩小 `oracle token` 与 `prior token` 之间的性能差距。

## 2. 实现方式

### 2.1 新增模块

新增 [`quest/algos/quest_modules/action_refiner.py`](/home/robot/QueST/quest/algos/quest_modules/action_refiner.py)：

- 输入：
  - `coarse_actions`
  - `context`
- 结构：
  - 对 `context` 做 token 维度平均池化
  - 与每个时间步的 `coarse_action` 拼接
  - 送入逐时间步 MLP
  - 输出 `tanh` 限幅 residual
- 输出：
  - `refined_actions = coarse_actions + residual`

### 2.2 主模型接入

相关改动：

- [`quest/algos/quest.py`](/home/robot/QueST/quest/algos/quest.py)
- [`config/algo/quest.yaml`](/home/robot/QueST/config/algo/quest.yaml)
- [`analyze_token_stability.py`](/home/robot/QueST/analyze_token_stability.py)

接入逻辑：

- `sample_actions` 改为通过 `decode_indices_to_actions(...)`
- 先由 autoencoder 将 token 解码为 coarse action
- 若启用 refiner，则再用 context 做连续 residual 修正
- `Stage 1` 增加 `action_refiner_loss`

## 3. 实验设置

### 3.1 对照组

基线模型：

- [`baseline_ds4_cb1000/stage_1/summary.txt`](/home/robot/QueST/experiments/token_stability_analysis/libero/LIBERO_OBJECT/quest_tramoe/training_ablation_short_v1/baseline_ds4_cb1000/stage_1/summary.txt)

### 3.2 Refiner 变体

两组正式实验：

1. `refine_rs025_ls1`
   - `residual_scale = 0.25`
   - `action_refiner_loss_scale = 1.0`
2. `refine_rs050_ls1`
   - `residual_scale = 0.5`
   - `action_refiner_loss_scale = 1.0`

结果文件：

- [`refine_rs025_ls1 summary.txt`](/home/robot/QueST/experiments/token_stability_analysis/libero/LIBERO_OBJECT/quest_tramoe/refiner_formal_short_v1/refine_rs025_ls1/stage_1/summary.txt)
- [`refine_rs050_ls1 summary.txt`](/home/robot/QueST/experiments/token_stability_analysis/libero/LIBERO_OBJECT/quest_tramoe/refiner_formal_short_v1/refine_rs050_ls1/stage_1/summary.txt)
- 汇总：
  [`refiner_formal_summary.txt`](/home/robot/QueST/experiments/token_stability_analysis/libero/LIBERO_OBJECT/quest_tramoe/refiner_formal_short_v1/refiner_formal_summary.txt)

### 3.3 训练预算

与前面短程训练消融保持一致：

- 基于同一个 `Stage 0` FSQ tokenizer checkpoint
- 只重训 `Stage 1`
- `n_epochs = 6`
- `cut = 50`
- `batch_size = 64`

因此，这组实验用于验证**机制方向是否正确**，不代表最终充分收敛性能。

## 4. 结果

### 4.1 Tokenizer 侧指标

基线：

- `barcode_oracle_recon_mae = 0.097929`
- `barcode_packed_flip = 0.285897`
- `barcode_level_flip = 0.101923`

`refine_rs025_ls1`：

- `barcode_oracle_recon_mae = 0.097929`
- `barcode_packed_flip = 0.285897`
- `barcode_level_flip = 0.102244`

`refine_rs050_ls1`：

- `barcode_oracle_recon_mae = 0.097929`
- `barcode_packed_flip = 0.285897`
- `barcode_level_flip = 0.101923`

结论：

- tokenizer 指标基本不变；
- 说明 refiner 没有改变离散 token 的稳定性；
- 这符合设计预期，因为该模块只在动作解码后做连续修正。

### 4.2 Prior 与动作误差

基线：

- `prior_action_mae = 0.119607`
- `prior_gap = 0.041873`

`refine_rs025_ls1`：

- `prior_action_mae = 0.117157`
- `prior_gap = 0.039916`

相对基线变化：

- `delta_prior_action_mae = -0.002450`
- `delta_prior_gap = -0.001958`

`refine_rs050_ls1`：

- `prior_action_mae = 0.119327`
- `prior_gap = 0.042154`

相对基线变化：

- `delta_prior_action_mae = -0.000280`
- `delta_prior_gap = +0.000281`

结论：

- `residual_scale = 0.25` 有小幅正向收益；
- `residual_scale = 0.5` 基本无效，且 `prior_gap` 略变差；
- 说明 residual 修正存在有效范围，过大 residual 反而不稳定。

### 4.3 Token 预测指标

基线：

- `teacher_acc = 0.457002`
- `autoreg_match = 0.365430`

`refine_rs025_ls1`：

- `teacher_acc = 0.456348`
- `autoreg_match = 0.353232`

`refine_rs050_ls1`：

- `teacher_acc = 0.456270`
- `autoreg_match = 0.354570`

结论：

- refiner 没有改善 token 预测；
- token 监督难度仍然存在；
- 因此它的收益来自**动作空间后修正**，而不是让离散 prior 更容易学。

## 5. 解释

这组实验支持如下判断：

1. 你的主问题仍然是离散 token 拓扑不稳定和硬分类监督不匹配。
2. 连续 residual/refinement head 无法修复 token 本身。
3. 但它能在动作空间上补一层纠偏，因此对 `prior_action_mae` 有小幅收益。
4. 目前最优的 tested setting 是 `residual_scale = 0.25`，不是更大的 residual。

换句话说，这条路线是**可行但增益有限**：

- 它不能取代 prior 目标改造；
- 但可以作为一个低风险的动作细化补偿模块保留下来。

## 6. 最终结论

第三条方案经过正式实验后，结论是：

- **可以做，并且方向是对的**；
- **但当前收益是小幅改进，不是根本性改善**；
- 最优已测配置为 `residual_scale=0.25`；
- 它改善的是动作输出误差，而不是 token 预测质量。

因此，更合理的后续路线是：

1. 保留当前 refiner 作为动作空间补偿头；
2. 同时继续推进 prior 目标改造，例如：
   - level-wise prior
   - soft target / 邻域感知损失
   - packed token 与 level token 的联合监督

这会比单独依赖 residual head 更有机会形成实质性提升。
