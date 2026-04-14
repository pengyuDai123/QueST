你的 SkillVAE 和 SkillGPT 都是用一套参数处理所有可能的动作模式。
虽然 FSQ 和 Transformer 有一定的容量，但如果你的机器人任务非常复杂（比如包含多个异构的子技能），你的 Encoder 和 GPT 可能会面临同样的梯度冲突问题。
ActionCodec 论文提到的“High-frequency noise”和“Artifact Entropy”其实也可以看作是一种“优化困难”的表现——模型在试图同时拟合高频噪声和低频语义时产生了混乱。


想深入分析你的 QueST 为什么在某些长任务上失败，你可以复现这个实验：
把你的长任务切分成几个阶段。
计算每个阶段对 SkillGPT 参数的梯度。
画出梯度相似度矩阵。
如果发现大量负值，说明你的模型确实存在梯度冲突，这就为你引入 MoE 提供了完美的理由。



实验设计：梯度余弦相似度热力图
1. 实验设置 (Setup)
对象：你的 SkillGPT 网络（Prior Policy）。
数据：选择 LIBERO-Goal 或 LIBERO-Spatial 中的 3-5 个差异较大的子任务（例如：Open Drawer, Pick Apple, Push Button）。或者选择一个长任务的 3 个阶段（接近、抓取、放置）。
目标：绘制一个N×N的热力图，其中N是任务数量。
2. 实验步骤 (Procedure)
冻结更新：在训练循环中，暂时暂停 optimizer.step()，我们只计算梯度，不更新参数。
分任务计算梯度：
取一个 Batch 的数据，这个 Batch 里必须包含多种任务的数据。
不要把所有 loss 加起来 backward。
而是按task_id 分组。对于任务 A 的数据，计算 loss_A，执行 loss_A.backward()，提取出梯度向量gA，然后清空梯度。
对于任务 B 的数据，计算 loss_B，执行 loss_B.backward()，提取出梯度向量 gB，清空梯度。
计算相似度：计算gA和gB的余弦相似度。
统计平均：重复上述步骤多次（例如 100 个 Batch），取平均值以消除随机噪声。