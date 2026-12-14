# O2 三教师蒸馏的精度加权对照

[逐种子峰值](peaks.csv) · [汇总](summary.csv) · [教师正确票数分组](votes.csv) · [训练脚本](../../experiments/o2_beta/beta.py)

IEMOCAP 用 Session 1–4 训练、5 测试，100 轮。MELD 合并 train/dev 训练，50 轮。沿用原始 O2 两层因果模型、CSS 输入、32 对话批次、AdamW 余弦衰减和三个种子 0、1、42。各自取测试 WF1 最高轮，ACC 与分组统计也取该轮。教师选轮和学生比较都用过测试集，属于探索性结果。学生训练只读取训练集软标签，推理只运行一个学生。

## 对照定义

复用 B0 硬标签 CE、B1 三教师平均概率纯 KL、fixed 等权 CE 与平均概率 KL。三种新增方案在 [Beta-KD 原文第 13–15 式](https://openaccess.thecvf.com/content/CVPR2026/papers/Sun_Uncertainty-Aware_Knowledge_Distillation_for_Multimodal_Large_Language_Models_CVPR_2026_paper.pdf#page=5) 基础上适配情绪分类。温度 1，损失为

    0.5 × (CE + mean[β × KL(teacher || student) − γ × log β])

- B2 将三教师均值视作一个监督通道，学习一个全局 β。
- B3 各教师单独计算 KL，学习三个跨话语共享的 β。
- B4 对每个话语的每位教师，用同一线性层读取该教师概率、逐类偏离平均概率的绝对值及归一化熵，输出 β。没有用测试标签或模态干预信号预测 β。

设 γ=(类别数−1)/2，采用概率单纯形的自由维数。β 用 softplus 参数化，初始为 1，独立参数组初始学习率 0.01，无权重衰减。学生初始学习率 IEMOCAP 5e-4、MELD 6.25e-5。B3/B4 通道损失取均值。上述维度、参数化、学习率和通道构造均为本次适配选择。三组初始学生 logits 梯度均与 fixed 一致，训练中 β 可改变整体蒸馏强度，比较 B3/B4 时不能将变化全归因于教师之间的相对权重。训练专用 β 参数独立于学生，学生检查点用于推理，未保存可恢复训练的 β 参数。peaks.csv 中 beta_means_min_max 为峰值轮训练集各通道平均权重、全局最小值和最大值。

votes.csv 按三个原始 O2 教师在测试集上的正确个数分组。n 是话语数，fixed_vs_B1 和 broken_vs_B1 是相对同种子纯蒸馏学生的纠正和新增错误，累计三次。net 为两者之差，反映正确次数，无法直接分解 WF1。

## 复跑记录

biggpu 目录 O2_Beta_20261214，源版本 fb8afa3，存档哈希见服务器 hashes。将 experiments/o2_seedkd/kd.py、experiments/o2_beta 下脚本放在空目录，iemocap 和 meld 分别软链接到同级 O2_KDHigh_20261213 下同名目录。IEMOCAP fixed 取自同级 O2_KDGrid_20261213。使用 reproduction_envs/s0 环境和每套数据存档的 code。逐组设置 PYTHONPATH 后运行 python beta.py iemocap B2 0 check 等六组检查。tmux 会话 o2beta 执行 bash launch.sh >queue.log 2>&1，宿主卡 0、1、2、3 按 UUID 限制，训练和独立 CPU 重载核验完成后执行 python report.py。服务器保留日志和权重。

## 峰值 WF1

| 方案 | IEMOCAP | MELD |
|---|---:|---:|
| B0 无蒸馏 | 71.84 ± 0.19 | 66.35 ± 0.10 |
| B1 纯蒸馏 | 73.35 ± 0.05 | 66.66 ± 0.11 |
| fixed | 72.94 ± 0.19 | 66.52 ± 0.21 |
| B2 全局 | 73.14 ± 0.15 | 66.64 ± 0.11 |
| B3 每位教师 | 73.08 ± 0.19 | 66.64 ± 0.11 |
| B4 每句话每位教师 | 73.26 ± 0.10 | 66.65 ± 0.06 |

B4 六次配对全部超过 B0 和 fixed，只有 MELD 种子 0 超过 B1。MELD 上 B2 与 B3 各种子的峰值预测文件哈希逐对相同，B3 三个教师权重最大差距不到 0.026。仅一位教师判对时，B4 对比 B1 累计净正确次数在 IEMOCAP 为 −20，在 MELD 为 0。暂未观察到自适应权重比纯蒸馏更善于保留少数教师的正确判断。
