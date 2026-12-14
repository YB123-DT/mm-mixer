# 三教师 O2 对话内关系蒸馏

[逐种子结果](scores.csv) · [训练与数值检查](../../experiments/o2_seedkd/relation.py) · [教师统计 IEMOCAP](iemocap.json) · [MELD](meld.json)

沿用 O2_KDHigh_20261213 的冻结三教师，种子 0、1、42。IEMOCAP 教师轮次 30、15、14，MELD 为 11、21、9。历史教师按测试峰值选取，因此本轮结果仅供探索。学生同样使用三个种子，各自从头训练，三组共享教师、配置、输入顺序和优化预算。训练完成后统一重载半程与末轮学生，没有搜索学生测试峰值。请勿与历史学生峰值直接相减。

令 P_k 为每段对话中第 k 个教师的 L×C 类别概率，Q 为三个 P_k 的均值，S 为学生概率。三组均使用温度 1 的逐句正向 KL(Q‖S)，不加硬标签损失。

- kd 只使用 KL。
- mean_first 增加关系均方误差，目标为 Q Qᵀ。
- gram_first 采用相同损失，目标为三个 P_k P_kᵀ 的均值。

学生关系为 S Sᵀ。仅保留有效话语对 j<i，每批按有效对数平均，权重 1。长对话贡献的样本对更多。学生前向只看当前和历史，训练时两端概率均参与梯度。内积表示预测分布重叠，无法区分关系方向或直接归因到特定模态。

两种关系目标相差三个 (P_k−Q)(P_k−Q)ᵀ 的均值。脚本以双精度验证恒等式，并对照逐对计算、无效位置梯度与单句对话。IEMOCAP 154216 对的差值绝对值均值 0.00741，MELD 67311 对为 0.00102。绝对差大于 0.01 的比例分别为 14.45% 和 1.64%。

biggpu 的 O2_RelKD_20261214，基础版本 5cbb7f4，s0 环境。IEMOCAP Session 1–4 训练、5 测试，MELD 合并训练与开发集。用同级 O2_KDHigh_20261213/iemocap 下的 base 和 code 链接，校验两套特征、教师、单教师及平均概率缓存。设 PYTHONPATH 为存档 code，OMP、MKL、OPENBLAS 线程数均为 1。先在 CPU 运行 python -m experiments.o2_seedkd.relation prepare，再运行 python experiments/o2_seedkd/relation_queue.py 和 python experiments/o2_seedkd/relation_report.py。tmux relkd 使用宿主 0、1、3 卡 UUID，任务 PID 见 queue.log，逐轮记录及配置留在服务器。

|WF1 均值 ± 样本标准差|IEMOCAP 50|IEMOCAP 100|MELD 25|MELD 50|
|---|---:|---:|---:|---:|
|kd|72.30 ± 0.26|72.53 ± 0.22|66.31 ± 0.08|66.49 ± 0.14|
|mean_first|72.04 ± 0.09|72.23 ± 0.25|66.29 ± 0.06|66.51 ± 0.15|
|gram_first|72.15 ± 0.25|72.20 ± 0.22|66.29 ± 0.06|66.49 ± 0.14|

末轮 gram_first 相对 kd 在 IEMOCAP 三个种子均下降，在 MELD 均值变化不足 0.01 个百分点。当前权重下没有观察到稳定收益。
