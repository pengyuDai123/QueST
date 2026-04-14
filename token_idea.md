可以统一成一个更完整的问题表述：
  统一问题
  你的 QueST/SkillGPT 的核心失败模式，不是普通的单步动作误差，而是：
  - 在技能切换边界处，模型处于高不确定状态
  - 这会导致 observation 脱节的技能承诺，并在后续 chunk 中持续累积放大
  也就是把你前面的两个问题合起来看：
  1. 边界处最容易失去 grounding
      - 这里本来就是“重新选择技能/子计划”的时刻
      - 当前观测稍有变化，就可能让多个 skill mode 同时变得可行或不可行
  2. 硬离散选择会把这种不确定性错误固化
      - 这会把本来多峰的 skill 后验，强行坍缩成单一技能模式
      - 最终表现为轨迹抖动、动作不连贯、物理不可执行、错误持续累积


  - 观测变化或物理扰动
    ->
  - 模型对多个候选 skill mode 同时不确定
  - 硬采样强行做单点离散承诺
    ->
  - 选中的 token 可能只是统计上顺滑，而不是当前状态下最可执行
  - 后续 autoregressive token 和动作 decoder 在错误技能模式上继续展开
  - 误差跨 chunk 累积，导致 rollout 后期失控

  这就把“transition failure”和“discrete collapse”统一成了一个问题：
  - high-entropy skill transition under hard discrete commitment
  更抽象一点的统一说法

  - 你的模型缺的不是“生成能力”，而是在高不确定技能切换时刻的延迟决策与重新 grounding 机制。

  也就是说，当前 QueST 的问题不是它不会生成 skill token，而是：

  - 它在最应该“保留多个候选并等待更多状态证据”的时刻，
  - 却采用了最激进的“立即选一个离散 token 并承诺执行”的策略。

  统一后的幻觉定义

  你前面说的“幻觉”也可以统一定义为：

  - Skill hallucination：
    在高熵技能切换点，模型生成了一个与当前观测和物理可执行性不一致、但在训练分布上看似合理的离散 skill token，并由此触发后续错误动作展开。

  这个定义比单纯说“采样错了”更强，因为它包含了三个条件：

  - 发生在切换点
  - 与当前观测脱节
  - 由离散承诺放大为后续控制错误

  统一后的方法假设
  如果你以后要把它写成方法动机，最自然的假设就是：

  - 在 skill boundary 的高熵时刻，应该避免立即做硬离散选择；
  - 应当暂时保留多个候选技能模式，并引入当前 observation 重新校正；
  - 只有当不确定性下降后，再收敛到单一 skill token。

  这就把你的两个问题自然合并成一个完整方向：

  - 问题 1 给出“何时干预”
  - 问题 2 给出“为什么原方法会累积失控”
  - 两者合起来决定“应该如何干预”

  一句话统一版

  你这两个问题可以统一成一句话：

  - QueST 的主要错误来源，是在高熵的技能切换边界处，模型被迫进行硬离散技能承诺，导致与当前观测脱节的错误技能模式被选中，并在后续 autoregressive 生成与动
    作执行中持续放大。

  如果你愿意，我下一步可以继续帮你把这段统一表述整理成更像论文 motivation / method overview 的写法。








  <!-- ----------------添加两个推理过程的思路 ----------------------------->
  问题假设：QueST 的主要错误来自“高熵 skill transition + 硬离散承诺”，并在后续 chunk 中累积放大。

  先只做 推理期实验，不要先改训练。
  原因是你的问题本质上更像 decoding / rollout 问题，先看 inference-time 改动能不能带来提升。


  - benchmark 固定
  - use_init_state_obs=false
  - init_wait_steps=10
  - num_parallel_envs 固定

  配置入口用你现在这套：

  - evaluate.yaml (/home/robot/QueST/config/evaluate.yaml)
  第一阶段：先做诊断，不改模型
  目标：证明“错误主要发生在 chunk transition 的首 token”。
  做 3 个日志指标：
  1. 记录每个生成位置的 token entropy
  2. 标记哪些位置是 chunk boundary，尤其是“下一个 chunk 的第一个 token”
  3. 统计失败 episode 里，高熵位置是否显著集中在 boundary
  你要看的现象：
  - 成功 episode：boundary entropy 较低，或虽然高但很快收敛
  - 失败 episode：boundary entropy 显著更高
  - 失败前最后一次错误，常常出现在新 chunk 首 token

  - 先选 3 到 5 个最容易失败的任务
  - 每个任务 50 到 100 rollout


  目标：证明不是普通错误，而是离散坍缩在放大错误。


  2. top-k / multinomial，你当前默认
  3. 低温采样，比如更低 temperature

  你要看的不是单纯最终成功率，而是：

  - boundary 首 token 的 entropy
  - 首 token 选定后，后续 chunk 的动作稳定性
  - rollout 后期是否更容易抖动或偏航

  如果你观察到：

  - greedy 更稳定但有时更僵硬
  - multinomial 更容易在边界处失控
  - 错误一旦发生会跨 chunk 扩散

  那就说明“硬离散选择”确实是关键问题。

  第三阶段：最小可行方法实验

  实验组建议按这个顺序来：
  1. Boundary-Only Trigger
      - 只在 chunk boundary 检查 entropy
      - 非 boundary 位置完全保持原 decoding
      - 这是最重要的 first step
  2. Soft Skill Mixing
      - 只有当 boundary entropy 超过阈值时
      - 改为对 top-n token 的 embedding 做概率加权
  3. Observation Anchor Injection
      - 不要每一步都注入，避免持续干扰
      - 一旦进入 soft mode，至少持续 w 个 token 或直到 entropy 下降
      - 避免 discrete / soft 来回抖动
  5. Delayed Commitment
      - 看是否能减少错误 chunk 的不可逆展开

  你至少要跑这 5 组：

  1. Baseline
  2. Boundary Trigger Only
     只检测高熵边界，不做 soft mixing
     用来验证“检测本身”的分布特征
  3. Boundary + Soft Mixing
     验证“保留多候选 skill 语义”是否有效
  4. Boundary + Soft Mixing + Obs Anchor
     验证 observation re-grounding 是否进一步减少脱节
  5. Boundary + Soft Mixing + Obs Anchor + Persistence


  - 收益来自 soft 表示本身
  - 还是来自 persistence 防抖

  不要只看最终 success rate。建议同时看：

  1. official success
      - 正常固定口径的成功率
      - 你现在已经在用的辅助上限指标
      - 失败 episode 中，第一次不可恢复错误是否出现在 boundary
  4. boundary entropy
      - 成功 vs 失败的边界熵对比
  5. recovery rate
  6. trajectory stability

  如果只看 success rate，你很难知道提升到底来自：
  - 更好地切换技能
  - 还是只是更保守

  第六阶段：实验顺序
  最省资源的执行顺序是：
  1. 先做诊断日志
  3. 如果有明显收益，再扩到完整 LIBERO_OBJECT
  4. 最后再决定是否扩到 LIBERO_GOAL / LIBERO_SPATIAL

  建议任务优先选你现在本来就难的：
  - ketchup
  - bbq_sauce

  这些任务更容易暴露 transition 失控问题。

  第七阶段：参数 sweep 建议
  最值得扫的不是一大堆超参，而是这几个：
  1. entropy threshold
  2. top-n 候选 token 数
  4. persistence window 长度
  5. 只在 chunk 首 token 触发，还是 chunk 前 2 到 3 个 token 都可触发


  - top-n: 2 / 4 / 8


  第八阶段：成功标准
  如果你的方法成立，应该看到这几个现象同时出现：

  - chunk boundary entropy 对失败更有预测性
  - soft mixing 能降低 boundary 后的错误扩散
  - obs anchor 能减少“统计上顺滑但物理上错误”的 chunk 切换
  - 完整方法在 official success 上提升
  - 在 top50-of-M 上也提升，说明它不只是对“难状态”更稳，也能提高上限

  最简可执行版本
  如果你现在只想做一个最小闭环实验，我建议只做这三步：

  1. 记录 boundary entropy，验证失败是否集中在新 chunk 首 token
  2. 只在高熵 boundary 把硬采样改成 top-n embedding 加权
  3. 再加一次 observation anchor 注入

  这已经足够验证你的核心假设，不需要先做完整大工程。

  如果你要，我下一步可以继续帮你把这份方案收缩成一版更具体的 实验表格，包括：

  - 实验编号
  - 改动点
  - 预期现象
  - 需要记录的指标
  - 成功/失败判据










我先把当前这套改进在代码里的挂载点和实际行为再核一遍，然后给你一个完整的方法说明，重点说清楚“为什么这样做”和“它在你模型里具体发生在哪里”。
• Explored
           libero_runner.py
    Search configure_sampling|configure_adaptive_decoding|_generate_adaptive_packed_indices|_soft_token_embedding|top_p_sampling|top_p_probs|
soft_feedback|


• 你这部分改进的核心，不是“换一个采样器”这么简单，而是把 QueST 的 skill token 解码，从固定的硬离散决策，改成了“基于不确定性的动态解码”。
  方法动机
  你的原始模型里，SkillGPT 在每个 chunk 生成 skill tokens 时，本质上做的是标准自回归离散采样。问题在于两个地方：

  - 在新 chunk 开始时，尤其是前几个 token，模型熵会升高，说明它对“接下来该走哪种 skill mode”并不确定。
  - 原始 top-k / multinomial 仍然会强行选出一个离散 token，这会把本来还没消歧的多模态 skill 分布，过早压成单一路径。

  所以你现在的方法不是直接改训练，而是改推理期的 token feedback 机制：

  - 高不确定时，不立刻完全信任单个离散 token，而是临时保留多个候选 token 的语义，用一个“软 embedding”继续往后推理。

  这和 LEAD 的精神一致，但你这里不是语言 hallucination，而是skill transition 的 mode collapse。
  它在你的模型里是怎么工作的
  挂载点在 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py)。
  第一层改动是把普通采样抽象成可配置接口：
  - configure_sampling(...)，见 skill_gpt.py (/home/robot/QueST/quest/algos/quest_modules/skill_gpt.py)
  - 也就是你现在可以控制“最终离散 token 是怎么选出来的”


  - _generate_adaptive_packed_indices(...)
  这里的逻辑是：

  1. 每一步先算当前 token 的 entropy
  3. 如果没进入，就按原来方式离散采样
  5. _soft_token_embedding(...) 会把多个候选 token 的 embedding 按概率加权，形成一个连续的“软 skill 表示”
  6. 这个软表示只作用于下一步 GPT 的输入反馈
  7. 最终输出给外部的 token 仍然是普通离散 token，不是把整个系统改成连续 token 生成器

  所以本质上你改的是：

  - 不是 what token is emitted
  - 而是 what representation is fed back into the autoregressive loop



你不是只做了一个方法，而是做了一整套 ablation。

  先做的是 boundary trigger：

  - 非边界位置保持原解码
  这个单独用没有收益，说明“只检测不修正”不够。
  然后你加了 soft skill mixing：
  - 高熵时，用多个候选 token 的 embedding 加权，而不是直接只信一个 token
  - 这是目前最有效的一步


      - 想在高熵时再加一个 observation/visual anchor
      - 当前版本是负收益，说明你现在的 anchor 形式或强度不对
      - soft mode 进入后，强制持续若干 token
  - delayed commitment
      - soft mode 结束后再回到离散
      - 比 persistence 好，但仍没超过纯 soft mixing
  所以你当前最优不是整套全开，而是一个更克制的版本：
  - boundary-only trigger
  - 不加 anchor
  - 不加 persistence
  - 不加 delayed commitment


  - 高熵时，候选 skill mode 的数量本来就不是固定的


  1. hard top-p
  - 直接拿 nucleus sampling 替代普通硬采样

  2. soft top-p

  - 而是把它作为 soft mixing 的候选集合
  而是把它作为 soft mixing 的候选集合

  这个方向是有效的。


  - candidate_strategy = topp
  对应结果在 decoding_mode_comparison.csv (/tmp/libero_adapt/evaluate/libero/LIBERO_OBJECT/quest/topp_proxy_compare/decoding_mode_comparison.csv) 里，


  配套接入。
  第一层在 libero_runner.py (/home/robot/QueST/quest/env_runner/libero_runner.py)：

  - rollout 时把每个 chunk 的 generation diagnostics 拉出来
  - 记录 entropy、margin，以及是否用了 soft_feedback、是否是 soft_entry、是否有 anchor_injected、是否 forced_commit

  第二层在 analyze_skill_transition_entropy.py (/home/robot/QueST/analyze_skill_transition_entropy.py)：

  - 这样你就不是只看 success rate，而是能看到“为什么 success 变了”

  也就是说，你现在这套方法不是黑盒调参，而是：
  - 同时建立了对应的诊断链路
  - 能验证它究竟是在减少边界高熵、降低后期抖动，还是只是在碰运气

  你现在这套方法可以概括为：

  而当前最优的具体落地版本是：

  - Boundary-triggered soft skill mixing with top-p nucleus candidates

  如果你愿意，我下一步可以继续把这套思路整理成更像论文 method 一节的写法，包括：

  - 问题定义
  - 方法公式化
  - 推理流程
  - 和 baseline 的差异点