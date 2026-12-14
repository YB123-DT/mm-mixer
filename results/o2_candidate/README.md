# 最强候选情绪对照

[逐种子峰值与轮次](peaks.csv) · [三种子均值和样本标准差](summary.csv) · [按教师候选一致性分组的测试 ACC](groups.csv) · [目标代码](../../experiments/o2_candidate/candidate.py)

## 设计

设 p 为三位因果 O2 教师训练集预测的算术平均，y 为训练真类，j 为排除 y 后 p 最大的类别。j 在所有样本上定义，三位教师不一定都支持它。三位教师的首选非真类一致时，j 一定是该共同候选。保留 p[y] 涉及训练真值，没有另外添加硬标签 CE 项。

| 编号 | 监督目标 |
|---|---|
| K0 | 硬标签 CE，无蒸馏 |
| K1 | 完整 p |
| K2 | 保留 p[y]，剩余质量均分至 C−1 类 |
| K3 | 保留 p[y] 与 p[j]，剩余质量均分至 C−2 类 |
| K4 | 保留 p[y]，剩余质量全部给 j |
| K5 | 保留 p[y]，剩余质量全部给随机一个非真类 |

K5 用独立的 CPU 随机数流，种子 20261214 加学生种子，逐句从非真类中均匀抽一次，训练期间固定。允许抽到 j。K4、K5 对每条话语排序后的概率向量逐项相等，熵相同。K3 与 K2 同时改变候选身份和概率集中度。K3 对 K1 检查保留最强竞争类后，其他非真类的相对分配是否仍重要。tv 为相对 K1 的平均总变差距离。match_top_other 是选中 j 的训练样本数。

沿用原始 CSS 特征、两层因果 O2、AdamW、余弦衰减、对话批量 32。IEMOCAP Session 1–4 训练、5 测试，100 轮，初始学习率 5e-4。MELD 合并 train/dev 训练，50 轮，6.25e-5。K1–K5 均使用 T=1、λ=1 的前向 KL。K0–K2 复用存档，K3–K5 共新训 18 个学生。种子 0、1、42。报告各自测试 WF1 峰值及同轮 ACC，选轮和历史探索均用过测试集，不构成独立泛化评估。

groups.csv 仅为事后诊断。按三位教师在测试话语上排除真类后的首选是否相同分组，n 是话语数。标签仅用于评测分组，不作为学生推理输入。改变训练目标覆盖所有话语，不能单凭测试分组把性能变化归因于训练时的共识样本。

## 运行记录

biggpu 的 O2_Candidate_20261214，源版本 78441ac，复用同级 O2_KDHigh_20261213 和 O2_KDUniform_20261214。s0 环境，在新目录放入 experiments/o2_candidate 下脚本和 experiments/o2_seedkd/kd.py。按数据集、编号和种子创建如 iemocap_K3_0 的工作目录和 runs 子目录，链接 O2_KDHigh_20261213 中相应数据集下的 base、code 和 source_commit.txt。OMP、MKL、OpenBLAS 线程均为 1。各工作目录内 PYTHONPATH 指向 code，在 CPU 执行 python ../candidate.py iemocap K3 0 prepare 等，检查通过后 touch ready。回到运行根目录，所有准备结束后 touch prep_done，执行 python launch.py。训练队列 tmux o2candidate，设备 UUID 与 PID 记录在 queue.log。每次独立重载检查点核对全部测试预测和峰值。分组脚本 groups.py 在 O2_KDHigh_20261213 对应数据集目录内使用相同 PYTHONPATH 在 CPU 执行，参数为数据集名，输出重定向到运行根目录下的 iemocap.groups.json 或 meld.groups.json。最后在运行根目录执行 python report.py。仅上传汇总记录。

## 峰值 WF1

| 目标 | IEMOCAP | MELD |
|---|---:|---:|
| K0 | 71.84 ± 0.19 | 66.35 ± 0.10 |
| K1 | 73.35 ± 0.05 | 66.66 ± 0.11 |
| K2 | 71.59 ± 0.55 | 66.02 ± 0.12 |
| K3 | 73.34 ± 0.06 | 66.29 ± 0.10 |
| K4 | 73.11 ± 0.11 | 66.40 ± 0.09 |
| K5 | 70.58 ± 0.36 | 65.90 ± 0.06 |

K3 相对 K2 在 IEMOCAP 提升 1.75 个百分点，MELD 提升 0.27。K3 与 K1 的平均目标总变差距离分别为 0.0082、0.0356，IEMOCAP 的简化标签本来就更接近完整标签。K4 对 K5 六次均提高，IEMOCAP 提升 2.53，MELD 提升 0.51。相对 K5 的收益包括避免注入随机错误信息，不能直接解释为相对硬标签的收益。

[对话配对重抽样](paired.csv) 用固定的三个种子，在每个数据集对整段测试对话有放回抽样 3000 次，每次重算各个种子的 WF1 再平均。low 和 high 为 A−B 的 2.5% 与 97.5% 分位数。K4 减 K5 在 IEMOCAP 为 [0.43, 4.94]，在 MELD 为 [−0.27, 1.27]。仅反映对话抽样波动，未控制测试选轮、重复比较、说话人相关性或重训变异。复现时 PYTHONPATH 指向 iemocap_K3_0/code，在运行根目录以 CPU 执行 python paired.py。
