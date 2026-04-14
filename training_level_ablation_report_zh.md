# 训练级短程消融报告

## 实验设置

为验证“离散量化问题究竟主要来自时序压缩、量化拓扑，还是 prior 建模能力”这一判断，我们做了一组受控的短程重训消融。三组实验共享相同随机种子与训练预算：

- `stage_0`：`n_epochs=6`，`training.cut=50`，`batch_size=256`
- `stage_1`：`n_epochs=6`，`training.cut=50`，`batch_size=64`
- 数据集：`LIBERO_OBJECT`
- 算法：`quest_tramoe`

三组变体如下：

1. `baseline_ds4_cb1000`
   - `downsample_factor=4`
   - 默认 FSQ，等效 codebook 约 `1000`
   - token 长度 `8`
2. `ds2_cb1000`
   - `downsample_factor=2`
   - 默认 FSQ，等效 codebook 约 `1000`
   - token 长度 `16`
3. `coarse512_ds4`
   - `downsample_factor=4`
   - 训练时直接使用更小的 FSQ：`[8, 4, 4, 4]`
   - codebook `512`
   - token 长度 `8`

这里的目标不是比较最终收敛性能，而是在相同短预算下观察机制性趋势。

## 一、Tokenizer 层面：减小时序压缩确实更稳

以 `task_index=0` 的最长 demo 做 barcode 分析，结果如下：

### `baseline_ds4_cb1000`

- `oracle_recon_mae = 0.09793`
- `packed_flip_rate = 0.28590`
- `level_flip_rate = 0.10192`
- `smooth10 packed_flip_rate = 0.07500`
- `smooth10 decoded_action_mae = 0.00515`

### `ds2_cb1000`

- `oracle_recon_mae = 0.09194`
- `packed_flip_rate = 0.25577`
- `level_flip_rate = 0.08181`
- `smooth10 packed_flip_rate = 0.05938`
- `smooth10 decoded_action_mae = 0.00429`

### `coarse512_ds4`

- `oracle_recon_mae = 0.09397`
- `packed_flip_rate = 0.29872`
- `level_flip_rate = 0.09327`
- `smooth10 packed_flip_rate = 0.09375`
- `smooth10 decoded_action_mae = 0.00806`

这一组结果支持两点：

1. 把 `downsample_factor` 从 `4` 降到 `2`，确实改善了 tokenizer 的局部稳定性。`ds2` 在重建误差、packed flip、level flip 和最平滑窗口上的 decoded-action MAE 上都优于基线。
2. 直接训练一个更小的码本 `coarse512`，并没有复现“后处理 coarsen”那种稳定性收益。它的 `packed_flip_rate` 甚至高于基线，说明“把已学好的细码后处理合并”与“从头训练一个更小码本”不是同一个操作。

因此，第一轮实验里的判断依然成立：原始 QueST 的确存在时序压缩过强带来的 tokenizer 不稳定问题；但“简单缩小码本”并不能自动修好这个问题。

## 二、Prior 层面：更好的 tokenizer 不会自动带来更好的自回归控制

短程 `stage_1` 的 prior 结果如下：

### `baseline_ds4_cb1000`

- `oracle_action_mae = 0.07773`
- `prior_action_mae = 0.11961`
- `prior_minus_oracle_mae_gap = 0.04187`
- `teacher_forcing_token_accuracy = 0.45700`
- `autoregressive_token_match_rate = 0.36543`
- `autoregressive_level_match_rate = 0.70422`

### `ds2_cb1000`

- `oracle_action_mae = 0.07321`
- `prior_action_mae = 0.16179`
- `prior_minus_oracle_mae_gap = 0.08858`
- `teacher_forcing_token_accuracy = 0.52300`
- `autoregressive_token_match_rate = 0.29250`
- `autoregressive_level_match_rate = 0.71004`

### `coarse512_ds4`

- `oracle_action_mae = 0.07440`
- `prior_action_mae = 0.12531`
- `prior_minus_oracle_mae_gap = 0.05092`
- `teacher_forcing_token_accuracy = 0.41949`
- `autoregressive_token_match_rate = 0.32908`
- `autoregressive_level_match_rate = 0.70536`

最值得注意的是 `ds2`：

- 它的 `oracle_action_mae` 最好，说明 tokenizer 本身确实更干净。
- 它的 `teacher_forcing_token_accuracy` 也最高，说明在“看真前缀”的条件下，token 序列并不更难预测。
- 但它的 `autoregressive_token_match_rate` 最差，`prior_action_mae` 也最差。

这说明 `ds2` 的主要问题不在 teacher forcing，而在 rollout。原因很直接：`downsample_factor=2` 让 token 长度从 `8` 增加到 `16`。虽然每个 token 更稳定，但 prior 需要自回归生成的步数翻倍了，因此暴露偏差更容易累积。

换句话说，`ds2` 改善了 tokenizer，却恶化了“序列长度带来的 prior 难度”。这组结果说明我们不能只看 token 质量，还必须把 prior 的序列建模代价一起算进去。

## 三、Hybrid Prefix 进一步证明：`ds2` 更差主要是因为 rollout 更长

对 `ds2` 额外补跑了更完整的 hybrid-prefix 分析，prefix 长度设为 `[0, 4, 8, 12, 16]`，结果为：

- `oracle_prefix_0: 0.161789`
- `oracle_prefix_4: 0.154230`
- `oracle_prefix_8: 0.130981`
- `oracle_prefix_12: 0.102763`
- `oracle_prefix_16: 0.073208`

这条曲线有两个含义：

1. `ds2` 的 prior 误差会随着 token 序列向后显著累积。
2. 一旦把完整 `16` 个 token 都替换为 oracle，动作误差会准确回到 `oracle_action_mae` 下界 `0.073208`。

因此，`ds2` 不是因为 tokenizer 变坏而差，恰恰相反，它的 tokenizer 更好；真正拖累它的是“token 数变多之后，自回归 prior 在固定训练预算下更难学”。

## 四、这组训练级消融对原始假设的修正

结合前面的全量分析与这次短程重训，可以把结论收紧为下面这版：

1. QueST 的问题确实不只是重建精度，而是 tokenizer 的局部拓扑稳定性有问题。
2. 但单纯减小时序压缩也不是免费收益，因为它会拉长 token 序列，从而显著增加 prior 的自回归难度。
3. 单纯缩小码本也不是有效解法。训练一个更小码本并不会自动得到更稳定的离散拓扑，说明问题不只是“vocab 太大”，而是“离散边界如何切分连续动作流形”。

因此，当前最准确的工程判断不是“把 FSQ 做粗一点”或者“把 downsample_factor 调小一点”，而是：

- 需要联合优化 tokenizer 几何与 prior 可建模性；
- 既要减少局部条形码闪烁，又不能把 token 序列长度推得太长；
- 也不能指望单纯缩小码本自动修复拓扑问题。

## 五、下一步最值得尝试的方向

基于这组结果，后续改法的优先级建议是：

1. 保留较稳定的 tokenizer，同时降低 prior 的长序列压力  
   例如：层次化 prior、chunk 内并行预测、或只对高层 token 自回归。

2. 给离散监督加入邻域结构  
   例如：level-wise 预测、soft target、group-aware loss，而不是纯 packed-token one-hot。

3. 不要把“更小码本”当成默认答案  
   因为训练级结果已经表明，小码本本身不会自动带来更平滑的 token 几何。

## 备注

这是一组短程、同预算的训练级消融，主要用于验证机制，不应和完整 `100 epoch` 收敛模型直接做最终性能比较。它最有价值的地方在于把两个耦合因素区分开了：

- `downsample_factor` 影响 tokenizer 稳定性；
- token 长度影响 prior 的 rollout 难度。

也就是说，你原本的判断需要保留，但要再补半句：QueST 的瓶颈不仅是“离散化切坏了动作拓扑”，还是“任何试图修复拓扑的办法，都必须同时考虑 prior 的序列长度代价”。
