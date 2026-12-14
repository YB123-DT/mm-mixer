# O2 候选情绪蒸馏文献对照

[English](README.en.md) · [候选实验](../../results/o2_candidate/summary.csv) · [排序修正](../../results/o2_rival/README.md)

下列 O2 分数为 IEMOCAP / MELD 三种子测试峰值 WF1 均值，仅用于探索。K1 完整概率平均为 73.35 / 66.66，K3 保留真类与最强其他类概率、均分尾部为 73.34 / 66.29。K4 和 K5 保持每条样本的熵相同，把剩余概率分给最强或随机其他类，分别得到 73.11 / 66.40 和 70.58 / 65.90。候选身份有价值，最强候选未必是三位教师的共识。

## 原文证据与可迁移范围

1. [Agree to Disagree，NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/91c77393975889bd08f301c9e13a44b7-Paper.pdf)。命题 1 说明交叉熵对教师概率线性。等权平均三个正向 KL 与蒸馏均值相差一个学生无关常数。式 15 在每批上寻找离学生概率最近的教师加权组合，权重非负、和为 1 且有上限。表 2 的五个 ResNet56 教师与同构学生在 CIFAR-100 上，AVER 和 AE-KD 准确率分别为 74.39 和 74.88。学生偏差可能降低纠错力度。
2. [DeepKD，2025 预印本](https://arxiv.org/pdf/2505.15133)。第 3 节与算法 2 逐渐放开类别。表 6 单独启用动态掩码时作用于含真类的全部 logits，CIFAR-100 普通 KD 准确率从 73.33 到 74.89。完整方法另有分离动量。六七类情绪的筛选空间更小。
3. [TelME，NAACL 2024](https://aclanthology.org/2024.naacl-long.5/)。对话情绪识别中用 Pearson 相关传递类别间和样本间关系，文本教师指导弱模态。任务相关，未检验三个同构教师怎样组合。
4. [RLD，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Sun_Knowledge_Distillation_with_Refined_Logits_ICCV_2025_paper.pdf)。用标签修正教师 logits 并保留类别关系。与本地概率投影研究的问题接近，算法不同。
5. [Nam 等，ICML 2022](https://proceedings.mlr.press/v162/nam22a.html)。学生子网络权重平均和输入扰动需要额外训练设计，排在复用已有教师概率的方法之后。

## 建议对照，尚未运行

先固定 K1 教师、学生和预算，每批仅取有效话语，按式 15 求三个教师的权重并停止权重梯度。上限 1/3 必须复现 K1，另设 2/3 允许自适应。同步记录真类概率与首选竞争类变化。若有收益，匹配真类概率且保留 K1 的非真类条件分布，隔离候选重分配的影响。

独立测试前 30% 用 K3、中间 40% 保留前两名竞争类、最后 30% 用 K1。始终保留真类质量并均分剩余尾部。这是受 DeepKD 启发的软目标改法。加反序对照以区分学习顺序与目标总量。正式检验需独立验证选轮并重建同协议基线。
