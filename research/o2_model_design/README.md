# O2 模型设计调研：不同来源的证据应当回看同一句吗？

目标是提高多模态对话情绪识别分数。优先检验第一层中跨模态信息如何进入时间注意力。下文为待验证设计，尚无新模型分数。文末按原论文列出筛选依据。范围为定向检索，无法据此主张首创。

## 为什么不把简单融合当作贡献

[SimBaMM](https://arxiv.org/abs/2512.22991) 已在 9 个数据集上比较 19 种方法。它没有覆盖这里两个对话数据集。[CubeMLP](https://arxiv.org/abs/2207.14087) 已有三轴混合。[MulT](https://aclanthology.org/P19-1656/) 有定向跨模态时间注意力，[TiVaT](https://arxiv.org/abs/2410.01531) 已联合处理时间与变量。[MMDAG](https://aclanthology.org/2022.lrec-1.733/) 则把跨话语边限定在同模态。创新空间要落实到可检验的具体约束。

## 本地证据

- [旧 M2 对 M4](../../results/dialogue_css_m_axis_controls_20261211/README.md) 保持 Value 投影和分类头，允许跨模态系数后，三种子 Test 峰值 WF1 的平均增量为 IEMOCAP +0.711、MELD +0.029。由各自 history.json 先取末十轮均值再平均种子，差值为 +1.797、−0.040。该对照属于 [O0](../../results/dialogue_css_block_order_20261211/README.md)，不能移作 O2 消融。
- [O2 冻结干预](../../results/o2_axes/DIAGNOSTICS.md) 让第一层 L 的 V 改读 M 前向量，两个数据集分别下降 1.505、0.432 分。只替换 K 则为 −0.154、+0.009。说明已训练模型对 V 的来源敏感，不能由此推断新结构一定有效。
- [O2 第一层移除 M 重训](../../results/o2_stages_20261212/README.md) 在 IEMOCAP 平均下降 0.799，三种子同向。删除同时改变 dropout 随机数消耗。所有历史峰值经过 Test 选轮，只作探索。

## 首选候选：保留总权重，重新分配跨模态历史证据

假设当前人回复“没事”。某个头可能通过上一句追问理解语义，而对方更早的一句重音才有助于判断对话气氛。现有 O2 允许不同头、不同目标槽回看不同位置。不过同一层、同一目标槽、同一头和同一说话人关系内，已经写进该槽的多种来源共用一个时间分布。不同头和第二层有可能已充分弥补这一约束。

先只改第一层。对固定目标 i、目标槽 m、来源 n、头和说话人关系，取原因果注意力 a，令 J 为该关系下严格历史中 m、n 均存在的位置。用同一个目标 Q 和来源槽 K 算分数，沿用原距离偏置，仅在 J 上 softmax 得到 b。令 p 为 a 在 J 上的总质量。用 M 前来源 n 的表示复用 L 的 V 投影，得到 v。对原 L 的每头结果追加

    sum_{n != m} g[m,n] * sum_{j in J} (p * b[j] - a[j]) * v[j,n]

六个有向系数在头和关系之间共享，从零开始。差值在 dropout 前计算，J 少于两项时返回零。保留原始 M、当前句、说话人门控、第二层、分类头和 CE。该式只保证新增系数在有效历史上的和为零。无法保证输出向量范数不变，也不能声称精确拆开经过 LayerNorm 的原始混合项。额外注意力有计算成本。第一轮可用向量化 QK，避免复制六套投影。

[旧联合算子](../../results/o2_axes/README.md) 先混合 Value 再共享时间权重。[Lag36](../../results/o2_lag36/README.md) 看固定近三句。[N5](../../results/dialogue_css_mechanisms_20261210/README.md) 把对方历史先融合，且改变同说话人掩码。这里检验同一个目标能否按来源重新分配已有历史权重。[Differential Transformer](https://arxiv.org/abs/2410.05258) 和[情绪识别中的差分注意力](https://arxiv.org/abs/2603.25752) 均是近邻，单纯两张注意力图相减没有新颖性保证。

## 最小验证

1. 在训练划分先统计每条边有效历史至少两句的覆盖率、p 和两种分布的差异。覆盖不足时，特别是 MELD，不应期待普遍改善。
2. 固定 O2，以三个种子比较原版、来源 K、同一个来源 V 但 b 改用均匀分布的等参数对照。先验证初始输出相同、无未来泄漏、缺失输入不生效、常量 V 更新为零。记录 WF1、逐种子差、延迟与长短历史分组。不能用关掉分支的冻结推理代替重训。
3. 训练内按对话留出验证或固定轮数，保持输入、调参预算、选轮规则一致。若只超过均匀对照而未超过 O2，停止扩展。若稳定超过二者，再检验说话人关系是否必要。历史 Test 已反复使用，正式声明需要独立确认。

## 降级候选：按文本检索同一说话人的声学基线

[CPU 探针](probe.py) 只用现有训练输入，MELD 沿用合并划分。对至少有两条有效同说话人历史的目标，用原始 CSS 文本余弦寻找最接近的历史，比较预测当前声学向量的均方误差。以同说话人历史声学均值的误差为 1。按对话重采样 2000 次，种子 42。[原始汇总](probe.json)

|数据集|覆盖|最近一句|文本近邻|75% 均值 + 25% 近邻|相对均值误差变化的 95% 区间|
|---|---:|---:|---:|---:|---:|
|IEMOCAP|5330/5810|1.612|1.545|0.9978|−0.63% 到 +0.17%|
|MELD|5693/11098|1.104|1.334|0.9956|−0.85% 到 −0.06%|

原始音频维度的尺度影响均方误差。文本相似度不保证语义相同。这个结果不测情绪识别，也不能排除学习式关联记忆。暂不优先实现。

## 论文筛选记录

- [Fusion or Confusion? Multimodal Complexity Is Not All You Need](https://arxiv.org/abs/2512.22991) (arXiv 2025) — 19 种方法、9 个数据集，统一调参和统计比较。表 1 没有 IEMOCAP 或 MELD。

- [Does my multimodal model learn cross-modal interactions? It’s harder to tell than you might think!](https://aclanthology.org/2020.emnlp-main.62/) (EMNLP 2020) — EMAP 从已有预测函数中去掉非加性交互，检验七个图文任务是否依赖交互。

- [TSMixer: An All-MLP Architecture for Time Series Forecasting](https://arxiv.org/abs/2303.06053) (TMLR 2023) — 跨变量混合的收益依任务变化。零售 M5 还包含辅助变量，不能把全部增益归给混合。

- [MetaFormer Is Actually What You Need for Vision](https://openaccess.thecvf.com/content/CVPR2022/papers/Yu_MetaFormer_Is_Actually_What_You_Need_for_Vision_CVPR_2022_paper.pdf) (CVPR 2022) — 保留骨架，用恒等、固定随机矩阵、池化和深度卷积替换混合器，区分允许通信与学习通信。

- [Are Language Models Actually Useful for Time Series Forecasting?](https://proceedings.neurips.cc/paper_files/paper/2024/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html) (NeurIPS 2024) — 对三种方法分别删除或替换语言模型，检验结论能否跨骨架复现。

- [Simplifying Graph Convolutional Networks](https://proceedings.mlr.press/v97/wu19e.html) (ICML 2019) — 去掉非线性后合并连续权重，得到固定低通滤波与线性分类。O2 含非线性，不能直接套用等价性。

- [How Much Does Attention Actually Attend? Questioning the Importance of Attention in Pretrained Transformers](https://aclanthology.org/2022.findings-emnlp.101/) (Findings of EMNLP 2022) — PAPA 用跨输入平均注意力替换动态注意力。可借鉴到 L 轴，需按说话人关系、因果和长度掩码重新归一化。

- [Are Transformers Effective for Time Series Forecasting?](https://arxiv.org/abs/2205.13504) (AAAI 2023) — 表 5 用序列打乱检验时间依赖。迁移时要保持目标句、预测时间边界和有效长度。

- [Exploring the Role of Context in Utterance-level Emotion, Act and Intent Classification in Conversations: An Empirical Study](https://aclanthology.org/2021.findings-acl.124/) (Findings of ACL-IJCNLP 2021) — 已有对话研究分析乱序和说话人依赖，单做历史打乱的创新性有限。

- [CubeMLP: An MLP-based Model for Multimodal Sentiment Analysis and Depression Estimation](https://arxiv.org/abs/2207.14087) (ACM MM 2022) — 已有序列、模态、通道三轴混合。需明确对话级因果历史和说话人条件下的研究增量。

- [TabM: Advancing Tabular Deep Learning with Parameter-Efficient Ensembling](https://arxiv.org/abs/2410.24210) (ICLR 2025) — 共享多数参数的多预测集成，联合评价分数和成本。它与多步串行共享的计算成本不同。

- [Multimodal Transformer for Unaligned Multimodal Language Sequences](https://aclanthology.org/P19-1656/) (ACL 2019) — 定向跨模态跨时间注意力已有先例。

- [MMDAG: Multimodal Directed Acyclic Graph Network for Emotion Recognition in Conversation](https://aclanthology.org/2022.lrec-1.733/) (LREC 2022) — 跨句只连接同模态，同句允许音频和视觉流向文本。

- [TiVaT: A Transformer with a Single Unified Mechanism for Capturing Asynchronous Dependencies in Multivariate Time Series Forecasting](https://arxiv.org/abs/2410.01531) (arXiv 2024) — 联合时间和变量注意力已有设计。

- [Relational graph-driven differential denoising and diffusion attention fusion for multimodal conversation emotion recognition](https://arxiv.org/abs/2603.25752) (arXiv 2026) — 说话人条件下模态内及跨模态关系图已有预印本。

- [Linear Transformers Are Secretly Fast Weight Programmers](https://proceedings.mlr.press/v139/schlag21a.html) (ICML 2021) — 可修正的键值关联提供在线记忆思路，先检查能否预测新证据。

- [ICON: Interactive Conversational Memory Network for Multimodal Emotion Detection](https://aclanthology.org/D18-1280/) (EMNLP 2018) — 说话人记忆及其交互已有先例。

- [Multimodal Contrastive Learning via Uni-Modal Coding and Cross-Modal Prediction for Multimodal Sentiment Analysis](https://arxiv.org/abs/2210.14556) (arXiv 2022) — 跨模态预测本身已用于情感学习。

- [Differential Transformer](https://arxiv.org/abs/2410.05258) (arXiv 2024) — 两张注意力图相减已有先例。
