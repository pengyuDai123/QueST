# 离散技能量化的拓扑稳定性分析

## 实验目标

本文关注的问题不是一个笼统的“离散量化是否会损失动作精度”，而是将其拆分为两类不同机制：

1. 表征失真：连续动作片段经过 `encoder -> FSQ -> decoder` 后，是否已经无法较好重建。
2. 拓扑不稳定：连续且平滑的动作片段在离散 token 空间中是否被切成不稳定的硬标签，从而抬高 `SkillGPT` 的学习难度。

为此，我们围绕 QueST 的两阶段链路设计实验：

- `stage_0`：仅分析 autoencoder / tokenizer，验证 token 条形码是否在平滑动作上异常跳变。
- `stage_2`：分析 `SkillGPT` 对 token 的建模，验证这种离散标签是否会进一步伤害先验学习和自回归 rollout。

实验在 `LIBERO_OBJECT / quest_tramoe` 上完成。`stage_0` 使用 10 个任务各自最长的单条 demo 做全窗口滑动分析；`stage_2` 在全数据集 `74,507` 个样本上做 `oracle token vs prior token` 对照。

## 第一轮结果：问题不只是重建误差

### 1. 平滑动作上存在明显 token 跳变

`stage_0` 的跨任务平均结果显示，原始离散 token 在连续轨迹上存在明显的不稳定性：

- `oracle_recon_mae = 0.0328`
- `packed flip rate = 0.4563`
- `level flip rate = 0.1499`

更关键的是，在每个任务中仅保留最平滑的 `10%` 相邻窗口后，平均动作差阈值只有 `0.00789`，但仍然出现：

- `smooth10 packed flip rate = 0.2636`
- `smooth10 level flip rate = 0.0738`
- `smooth10 decoded_action_mae = 0.00694`

这说明在局部几乎不变的动作区域内，decoder 解出的连续动作依然非常接近，但 token 却频繁翻转。因此，这里的主要矛盾并不是“decoder 已经无法还原动作”，而是“离散 token 对局部连续结构不稳定”。

### 2. Prior 的额外误差真实存在

`stage_2` 全数据集结果进一步表明，离散标签的不稳定性会直接传递到先验学习中：

- `oracle_action_mae = 0.02517`
- `prior_action_mae = 0.02778`
- `prior_minus_oracle_mae_gap = 0.00262`
- 相对误差增加 `10.39%`

同时，token 预测指标表现为：

- `teacher-forcing token accuracy = 81.25%`
- `autoregressive token match rate = 76.29%`
- `autoregressive level match rate = 92.30%`

这里最值得注意的是，`level match rate` 远高于 `packed token match rate`。这意味着大量 prior “预测错误”并不是完全预测到了无关技能，而是仅在若干 FSQ level 上发生了局部偏移。decoder 往往仍能把这些相邻离散码映射为相近动作，但标准交叉熵必须将其视为完全互斥的类别错误。这正体现了连续动作几何与硬离散分类目标之间的监督失配。

## 第二轮消融：进一步区分“动作变粗”与“标签变坏”

第二轮实验加入了两组消融。

### 1. Coarsen 消融：把原始 FSQ level 进一步合并

我们对原始 FSQ token 做后处理合并，构造两组更粗的离散方案：

- `fsq_4333`，等效码本大小 `108`
- `fsq_2222`，等效码本大小 `16`

`stage_0` 聚合结果如下：

- 原始 token：
  - `oracle_recon_mae = 0.03280`
  - `packed_flip = 0.45631`
  - `smooth10_packed_flip = 0.26360`
  - `smooth10_decoded_action_mae = 0.00694`
- `fsq_4333`：
  - `oracle_recon_mae = 0.07548`
  - `packed_flip = 0.25898`
  - `smooth10_packed_flip = 0.11552`
  - `smooth10_decoded_action_mae = 0.00897`
- `fsq_2222`：
  - `oracle_recon_mae = 0.12228`
  - `packed_flip = 0.12496`
  - `smooth10_packed_flip = 0.08846`
  - `smooth10_decoded_action_mae = 0.03402`

这个结果非常说明问题。随着 token 被进一步合并，条形码跳变显著下降，但重建误差同步上升，尤其在极粗的 `fsq_2222` 下，平滑窗口的 `decoded_action_mae` 也明显恶化。这说明：

1. 原始 FSQ 的确存在拓扑切分过碎的问题，否则 coarsen 不会显著降低 flip rate。
2. 但过度 coarsen 也会让动作表征变粗，导致真实的重建失真迅速增加。

因此，QueST 当前的瓶颈不是简单的“token 越粗越好”或“token 越细越好”，而是原始离散化在局部拓扑稳定性与重建精度之间没有取得理想平衡。

### 2. Hybrid Prefix 消融：测量自回归误差累积

为区分“token 监督本身有多难”和“错误会如何沿时间累积”，我们构造 hybrid rollout：前若干 token 使用 oracle，剩余 token 由 prior 自回归生成。结果如下：

- `oracle_prefix_0`: `mae = 0.02778`
- `oracle_prefix_2`: `mae = 0.02706`
- `oracle_prefix_4`: `mae = 0.02640`
- `oracle_prefix_6`: `mae = 0.02581`
- `oracle_prefix_8`: `mae = 0.02517`

相对 `prefix_0`，误差改善分别为：

- `prefix_2`: `2.60%`
- `prefix_4`: `4.98%`
- `prefix_6`: `7.10%`
- `prefix_8`: `9.42%`

随着更多前缀 token 被 oracle 固定，动作误差单调下降，并在 `prefix_8` 时回到 oracle 下界。这表明 prior 的误差并非只集中在某一个位置，而是会沿着 token 序列自回归累积。换言之，即使很多 token 偏差只是局部 FSQ level 误差，只要在前部发生，后续 rollout 仍会被持续放大。

### 3. Stage 2 的 coarse-group 对照

在 `stage_2` 上，如果直接把 token 按更粗的 group 来评价，会观察到：

- 原始 token：
  - `teacher_forcing token accuracy = 0.81245`
  - `autoregressive token match = 0.76293`
- `fsq_4333` group：
  - `teacher_forcing group accuracy = 0.90563`
  - `autoregressive group match = 0.87154`
- `fsq_2222` group：
  - `teacher_forcing group accuracy = 0.94823`
  - `autoregressive group match = 0.92725`

但与此同时，对应的动作误差下界也会显著变差：

- 原始 token：`oracle_action_mae = 0.02517`
- `fsq_4333`：`oracle_action_mae = 0.06323`
- `fsq_2222`：`oracle_action_mae = 0.08838`

这再次说明，更粗的 group 确实更容易学，但它是靠牺牲动作表达能力换来的。问题的本质因此不是“直接把标签做粗即可解决”，而是现有 one-hot token 监督缺少局部邻域结构，导致大量“近邻错误”被当作“远离错误”惩罚。

## 总结

综合两轮实验，可以得到以下结论：

1. QueST 中的离散量化问题并不只是重建误差。原始 FSQ token 在平滑动作区域上仍会频繁翻转，表现出明显的局部拓扑不稳定。
2. 这种不稳定在 decoder 端往往还能被容忍，因为相邻离散码仍可对应相近连续动作；但在 `SkillGPT` 端，这些离散码会被当成硬互斥类别，从而抬高 token 条件熵并增加先验学习难度。
3. 第二轮消融表明，单纯把 token 做粗确实能降低 flip rate、提高 group-level 匹配率，但会显著恶化动作重建。这说明现有瓶颈是“离散边界过硬、邻域结构缺失”，而不是简单的“码本太大”或“模型太弱”。
4. Hybrid Prefix 结果表明 prior 误差具有明显的自回归累积性质，因此改善 token 几何结构或训练目标，很可能比单纯增大模型容量更有效。

基于这些结果，一个更准确的表述应当是：QueST 当前的主要问题不是离散化后动作完全无法重建，而是 FSQ 在连续动作流形上产生了拓扑不稳定的离散标签；这些标签对 decoder 仍可映射为相近动作，但对自回归 prior 却构成高熵、硬边界的监督目标，最终损害了 token 预测与动作生成性能。
