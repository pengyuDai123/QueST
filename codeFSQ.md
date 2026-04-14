这张图表明：
  连续动作的变化很小，但离散 token 仍然会明显跳变。
  具体地，它画的是：

  - 纵轴：token 变化率
      - Packed token flip rate
      - FSQ level flip rate

  定义在 analyze_token_stability.py:674 (/home/robot/QueST/analyze_token_stability.py#L674) 到 analyze_token_stability.py:693 (/home/robot/QueST/
  analyze_token_stability.py#L693)。

  所以这张图主要想说明的是：

  1. 如果横轴很小时，纵轴仍然不低，说明动作几乎没变，但 token 已经变了。
  2. 这意味着离散 skill token 对局部连续动作不稳定，存在边界敏感或量化抖动。
  3. 因而把 packed token 当成单一 one-hot 类别来监督会过硬，因为很多“很接近”的动作被强行分成了不同类别。

  它更偏向问题诊断图，用来支撑你为什么要做 level-wise prior：

  - 不是因为模型完全不会预测 token
  - 而是因为原始 packed-token 监督没有尊重 token 内部的局部结构

  一句话讲给别人听就是：

  这张图说明原始离散 token 表征没有很好保留连续动作的局部平滑性，因此 packed-token one-hot supervision 过于刚性。

  需要注意的是，这张图不是直接证明 level-wise prior 提升成功率的结果图；它是证明“为什么原来的监督形式有问题”的动机图。

 