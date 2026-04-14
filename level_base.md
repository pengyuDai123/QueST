先说你当前 QueST 的原始链路。

  [8,5,5,5] 这种量化结构，代码在 skill_vae.py (/home/robot/QueST/quest/algos/quest_modules/skill_vae.py#L18) 和 skill_vae.py (/home/robot/QueST/quest/
  algos/quest_modules/skill_vae.py#L94)。
  也就是说，prior 看到的一个 packed token z_t，本质上可写成：
  其中每个 l_t^d 是某个 FSQ level 维度上的离散值。对应的索引互转在 skill_vae.py (/home/robot/QueST/quest/algos/quest_modules/skill_vae.py#L206) 和
  quest.py (/home/robot/QueST/quest/algos/quest.py#L282)。
  你原来的 prior 训练方式是：
  - 输入仍是 packed token 序列；
  - 用 packed token one-hot 做交叉熵。
  这等价于把两个 token 之间“只差一个 level”的情况，也当成“和完全不相关 token 一样错”。这就是你前面实验里一直在抓到的监督失配来源，结论在

  核心思想
  - 输入仍然是 packed token，自回归结构不变。
  - 但输出时不再直接预测 p(z_t | context, z_{<t})。
  - 而是改成分别预测每个 level：

  在实现上，就是给每个 FSQ 维度单独建一个 head，位置在 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L260) 和 skill_gpt.py (/
  home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L291)。

  如果写成方法公式，原始 packed 目标是：

  改成 level-wise 后是：


  为什么这对你的模型有效
  这套方法之所以适合你的模型，不是偶然，而是因为它正好击中了你当前 prior 的主矛盾。
  第一，它修正了 FSQ token 的几何误读。
  FSQ token 本来就是多维量化坐标，但 packed CE 把它当成平坦类别。于是“近错”与“远错”代价完全一样。level-wise prior 则允许模型在一部分 level 上预测正确、另

  你没有动 tokenizer，也没有动 action decoder，实验报告里 oracle_action_mae 完全不变，而 prior_action_mae 明显下降，这说明收益确实来自 prior 本身，见

  第三，它更适合自回归 rollout。
  你的问题不是 teacher forcing 下完全学不会，而是 rollout 时误差沿 token 序列累积。level-wise prior 虽然不一定提高 packed exact match，但会提高 level
  levelwise_prior_formal_experiment_report_zh.md (/home/robot/QueST/levelwise_prior_formal_experiment_report_zh.md#L109) 和

  方法流程

  1. 用原始 SkillVAE 编码动作块，得到 packed token 序列。
  2. 保持 prior 的输入仍为 packed token，避免把序列长度膨胀成 level 序列。
  4. 对每个 FSQ level 维度建立一个独立分类头，分别输出该维度的 logits，见 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L275)。
  5. 训练时，把 packed target 还原成 level target，再逐维求和作为 prior loss，见 quest.py (/home/robot/QueST/quest/algos/quest.py#L411)。
  6. 推理时，对每个维度独立采样或贪心，再重新打包成 packed index，送回原先的 token embedding 和 decoder，见 skill_gpt.py (/home/robot/QueST/quest/algos/
  7. 最终动作解码链路完全不变，见 quest.py (/home/robot/QueST/quest/algos/quest.py#L270)。

  所以它是一个很干净的 prior-side 改造：
  - 不改 action decoder 才能证明收益来自 prior；

  如果把它上升到方法论层面，你可以这样概括：

  原始 QueST prior 学的是“平坦离散类别预测”，而 level-wise prior 学的是“结构化离散坐标预测”。

  这带来三层改进：

  - 表示层：把 packed token 还原成可解释的多维离散坐标。
  - 监督层：把 one-hot 硬错类改成分维度监督，减少对近邻错误的过惩罚。
  - rollout 层：让 autoregressive 错误更可能表现为局部 level 偏移，而不是整 token 跳错，从而降低动作误差扩散。

  因此，它不是单纯提升分类 accuracy，而是在重定义“什么叫一个合理的 token 错误”。

  你代码里已经留出的进一步扩展
  你现在实现里还留了几个增强项，它们可以被看作 level-wise prior 的方法扩展，而不是另一个方法：

  - soft target / 邻域平滑：让相邻 level 类别得到部分概率质量，见 quest.py (/home/robot/QueST/quest/algos/quest.py#L303)。
  - ordinal loss：显式惩罚预测期望位置和真实 level 的距离，见 quest.py (/home/robot/QueST/quest/algos/quest.py#L343)。
  - level contrastive loss：让 level 相近的 token hidden 更接近，见 quest.py (/home/robot/QueST/quest/algos/quest.py#L365)。

  但严格说，你目前最核心、已经被实验验证有效的版本，是配置里这个最简形式：
  prediction_mode: level

  见 quest_tramoe_levelwise_best.yaml (/home/robot/QueST/config/algo/quest_tramoe_levelwise_best.yaml#L7)。

  最简洁的论文式表述
  如果压成一段方法论摘要，可以这样写：

  level-wise prior 针对 QueST 中 packed token one-hot 监督与 FSQ 几何结构不匹配的问题，提出在保持 tokenizer、decoder 与自回归输入序列不变的前提下，将每个
  packed skill token 分解为多个 FSQ level 维度，并对各维度分别进行条件分类。该方法将原始平坦类别预测改写为结构化离散坐标预测，使 prior 的训练目标更贴近量
  化空间的局部几何，从而减少对“局部 level 偏差”的过度惩罚，并在不改变 oracle reconstruction 下界的情况下，降低 autoregressive rollout 中的动作误差累积。`

  如果你愿意，我下一步可以继续把这套内容进一步整理成更正式的论文 Method 小节写法，包括：

  - 问题定义
  - 数学公式
  - 与 packed prior 的对比
  - 为什么它特别适合和你的 MoE 主线结合




6. 推理时，对每个维度独立采样或贪心，再重新打包成 packed index，送回原先的 token embedding 和 decoder，见 skill_gpt.py (  请详细告诉我在推理过程中是如
  何进行的

• 我把推理链路从 sample_actions 一直追到 SkillGPT 的 level-wise 生成分支，按实际执行顺序给你拆开说明，重点讲“每一步输入是什么、输出是什么、为什么最后还能
• Explored

─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
• 在你当前这版实现里，level-wise prior 的推理过程可以概括成一句话：

  打包成一个 packed token index，再像原始 QueST 一样继续喂回 prior，并最终送给 decoder 生成动作。
  下面我按真实执行路径，把整个推理过程拆开讲。

  1. 推理入口：先构造 context
  这里会先做三件事：
  1. 编码观测，得到 obs_emb
  2. 取任务嵌入 task_emb

  这个 context 就是整个 skill prior 在当前时刻生成 skill token 时所依赖的条件。

  sampled_indices = self.policy_prior.get_indices_top_k(context, self.codebook_size)

  也就是说，接下来 prior 的任务是：
  给定 context，生成一串 skill token indices。

  在 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L593) 的 get_indices_top_k 里，你会看到：
  如果 self.is_levelwise == True，它直接走：


  这点非常重要：
  你当前实现里，level-wise prior 推理时没有走 adaptive soft decoding 那套“软 token feedback”逻辑；它仍然是标准自回归，只不过每一步的输出不是单个 packed

  ———


  ———

  3. 自回归初始化：先放一个 start token
  在 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L457)：
  x = torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token
  这里的 x 是当前已经生成出来的 token 前缀。

  - x 的形状是 (B, 1)


  进入循环后，每一步都会执行：
  logits = self.forward(x, context)

  见 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L464)。


  - output_from_hidden(hidden, context)
  先看 encode_hidden，在 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L323)：

  1. 把当前前缀 x 做 token embedding
  2. 加 positional encoding
  4. 送入 causal Transformer

  所以对第 t 步来说，Transformer 实际建模的是：
  p(z_t | context, z_<t>)


5. level-wise 的关键：一个 hidden，对多个 level 分别分类
  quest_modules/skill_gpt.py#L260)。
  比如你的 FSQ levels 是 [8,5,5,5]，那么会建 4 个 head：
  - 第 1 个 head：8 类
  - 第 2 个 head：5 类
  - 第 3 个 head：5 类



  - logits_1: (B, t, 8)
  - logits_2: (B, t, 5)
  - logits_3: (B, t, 5)

  注意这里的含义：
  它不是先预测第 1 个 level，再条件于第 1 个 level 预测第 2 个 level。

  所以它隐含的建模假设是：


  6. 只取最后一个时刻的 logits，再对每个 level 单独采样或贪心

  这里做的事非常直接：


  2. 如果是 greedy，就 argmax

  对应代码在 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L392)。
  所以如果当前 step 生成结果是：
  - level 1 选到 3
  - level 2 选到 1

  [3, 1, 4, 0]





  得到 [3, 1, 4, 0] 之后，还不能直接送回原先系统，因为你的 token embedding 表和 decoder 仍然是按 packed index 工作的。
  所以这一步会调用：
  见 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L358)。
  它本质上做的是一个基数展开：
  packed = l1 * b1 + l2 * b2 + ... + lD * bD
  其中 b_d 是每一维对应的进位基底。
  这和 skill_vae.py (/home/robot/QueST/quest/algos/quest_modules/skill_vae.py#L213) 里的 level_indices_to_indices 是同一件事。

  这一步非常关键，因为它保证了：
  虽然 prior 输出方式改成了 level-wise，但整个系统对外仍然使用原来的 packed token 接口。


  打包后的结果会被 unsqueeze(-1)，形成 (B,1) 的 next token，见 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L401)。
  然后在 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L476)：
  x = torch.cat([x, next_indices], dim=1)

  于是下一步生成时，x 就从：


  [start, z1]
  再下一步变成
  [start, z1, z2]
  这里的 z1, z2 都已经是 packed indices 了，不是 level tuple。
  所以从第二步开始，Transformer 看到的历史 token 前缀和原始 QueST 一样，仍然是 packed token 序列。
  这也是为什么我前面一直说：



  循环会重复 block_size 次，见 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L463)。


  见 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L484)。
  去掉前面的 start_token 后，得到完整的 skill token 序列：
  形状是 (B, T_skill)。

  这串序列虽然是通过 level-wise 分类得到的，但它的每个元素都已经重新变回 packed index 了。

  10. 再走原来的 decoder：packed index -> codes -> actions

  pred_actions = self.decode_indices_to_actions(sampled_indices, context=context)
  其中 decode_indices_to_actions 会先调用 autoencoder 的 decode_actions，见 quest.py (/home/robot/QueST/quest/algos/quest.py#L270)。
  在 skill_vae.py (/home/robot/QueST/quest/algos/quest_modules/skill_vae.py#L198)：

  2. codes 被送入原始 decoder
  也就是说，后半段完全没变：
  packed index -> quantized code -> action chunk


  ———

  11. 这套推理机制的本质是什么
  如果把它抽象成方法论，level-wise 推理本质上是在做这件事：

  - 时序上，仍然是 packed token 的自回归生成；
  - 表达上，当前位置 token 不再作为一个整体类别一次决定；
  - 而是先在共享 hidden 上做多维 level 判别；
  - 再把多维 level 折叠回一个 packed token，保持与原系统兼容。

  所以它既保留了原始 QueST 的推理框架，又把“单个 token 的生成”从平坦分类改成了结构化分类。


 12. 当前实现里一个很重要的限制
  你现在这版代码里，level-wise 推理没有接入 adaptive soft decoding。

  因为 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py#L597) 明确写了：

  - 如果 is_levelwise，直接走 _generate_standard_indices
  - 不走 _generate_adaptive_packed_indices

  这意味着目前的 level-wise 推理仍然是“硬离散生成”，只是“每步先按 level 分开决定，再打包”。

  所以如果以后你想把 level-wise prior 和你前面的 soft skill mixing 彻底结合，还需要再设计“level-wise logits 下的 soft feedback 形式”。当前代码里这件事还
  没做。

  一句话总结
  你现在的 level-wise prior 推理流程是：

  context -> 自回归 Transformer hidden -> 各 FSQ level 独立分类 -> 重新打包成 packed token -> packed token 回喂下一步 -> 最终 packed token 序列送入原始
  decoder 生成动作

  如果你愿意，我下一步可以继续把这个过程画成一版“变量级别”的推导说明，比如从 x_t、h_t、l_t^d、z_t 到最终 a_{1:H} 的整套数学流程。
