共享 basis（最推荐先做）

这是最接近你那篇论文精神的方案。论文最核心的地方就是：不是修补单个 code，而是把 codebook 改写成 
𝐶
𝑊
CW，再主要优化 basis 
𝑊
W。

核心想法

把 expert 私有参数的一部分，改写成：

𝑊
𝑒
=
𝑊
𝑒
,
0
+
𝑈
 
d
i
a
g
(
𝑠
𝑒
)
 
𝑉
⊤
W
e
	​

=W
e,0
	​

+Udiag(s
e
	​

)V
⊤

其中：

𝑊
𝑒
,
0
W
e,0
	​

：expert 原始参数骨架
𝑈
,
𝑉
U,V：所有 expert 共享的 basis
𝑠
𝑒
s
e
	​

：expert 专属系数

这相当于：

保留 expert 差异
但让 expert 的一部分更新先汇聚到同一个共享空间里
最建议插入的位置

一开始不要改整个 expert FFN，先改一处：

起步版

只改 expert FFN 的 down projection

风险最低
参数最少
更容易看出“共享空间是否有用”
第二版

再改 up projection + down projection

如果你用的是 SwiGLU/GeGLU 结构，一开始不要同时改 gate 和 up/down，变量太多。

具体实验流程
Exp-B1：最小版共享 basis
训练一个标准 MoE baseline

在 expert down projection 上加：

𝑊
𝑒
𝑑
𝑜
𝑤
𝑛
=
𝑊
𝑒
,
0
𝑑
𝑜
𝑤
𝑛
+
𝑈
 
d
i
a
g
(
𝑠
𝑒
)
 
𝑉
⊤
W
e
down
	​

=W
e,0
down
	​

+Udiag(s
e
	​

)V
⊤
初始化：
𝑈
,
𝑉
U,V 用小随机值或正交初始化
𝑠
𝑒
=
0
s
e
	​

=0
这样初始模型和 baseline 等价
训练时：
冻结 
𝑊
𝑒
,
0
W
e,0
	​

只训练 
𝑈
,
𝑉
,
𝑠
𝑒
U,V,s
e
	​

 和原有共享主干、router

加一个轻量正交正则：

𝜆
(
∥
𝑈
⊤
𝑈
−
𝐼
∥
𝐹
2
+
∥
𝑉
⊤
𝑉
−
𝐼
∥
𝐹
2
)
λ(∥U
⊤
U−I∥
F
2
	​

+∥V
⊤
V−I∥
F
2
	​

)
为什么先冻结骨架

因为论文里一个特别关键的结论就是：
如果原有“直接负责降 loss 的那条路径”和 basis 同时放开，basis 很容易被忽略；他们在 SimVQ 里因此采用了“冻结 
𝐶
C、只优化 
𝑊
W”的非对称策略。

在 MoE 里，对应的 safest 版本就是：

冻结大部分 expert 原参数
让 basis 真正承担协调更新的职责
Exp-B2：半解冻版

在 B1 的基础上：

前 70% step 冻结 
𝑊
𝑒
,
0
W
e,0
	​

后 30% step 以 0.1x 学习率 解冻 
𝑊
𝑒
,
0
W
e,0
	​


这个实验的目的不是追求最稳，而是看：

共享 basis 先把空间“摆正”后
少量释放 expert 自由度会不会进一步提升主指标
Exp-B3：全解冻反例组

同样结构，但从头开始：

𝑊
𝑒
,
0
W
e,0
	​

 可训练
𝑈
,
𝑉
,
𝑠
𝑒
U,V,s
e
	​

 也可训练

这个实验是必要的。
如果它明显不如 B1/B2，说明你的系统里也出现了和论文类似的现象：basis 被原始直连路径旁路掉