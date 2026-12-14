# O2 三教师概率聚合与候选顺序

[逐种子 WF1、轮次及同轮 ACC](peaks.csv) · [权重和均值](summary.txt) · [实现](../../experiments/o2_e) · [文献与设计](../../research/o2_kd_alternatives)

三种子 0、1、42 各自测试峰值 WF1，均值 ± 样本标准差。原教师与学生均按测试集选轮，结果仅供探索。

|训练目标|IEMOCAP|MELD|
|---|---:|---:|
|E0 概率均值（复用 K1）|73.35 ± 0.05|66.66 ± 0.11|
|E1 每批自适应权重|72.77 ± 0.32|66.39 ± 0.04|
|E2 逐步增加候选|73.43 ± 0.23|66.42 ± 0.19|
|E3 反向顺序|73.38 ± 0.29|66.60 ± 0.15|

E1 借鉴 AE-KD 式 15，在每批有效话语上最小化教师混合概率和学生概率的平方距离，三个非负权重和为 1，上限 2/3，停止权重梯度。三次训练中 IEMOCAP 的教师 0 平均权重均低于 0.1%，MELD 的教师 1 均低于 1.4%。E1 六个配对均下降，不能据此单独确定权重偏斜的因果作用。

E2 借鉴 DeepKD 的课程思路。按 30%、40%、30% 轮数依次保留最强一个、两个、全部竞争类，真类与选中类概率不变，其余均分。E3 顺序反转。IEMOCAP 的 E2 峰值在 38、53、48 轮，均在两候选阶段。按峰值比较时各阶段实际暴露量不相等。MELD 的 E1 至 E3 所有配对均低于 E0。

## 复现

biggpu 的 /data2/yb/multimodalERC/O2_E_20261214，实验版本见 experiment_commit，tmux o2e，宿主卡 0、1、2、5、7。queue.log 记录 UUID、PID，environment.txt 和 hashes 记录环境与脚本。训练配置、模型与数据哈希保存在每个 runs 子目录。O2_KDHigh_20261213 同级新目录放入 experiments/o2_e 下脚本、experiments/o2_seedkd/kd.py、experiments/o2_candidate/candidate.py。执行 bash run.sh 后使用 s0 环境运行 python report.py。沿用 K1 两层因果 O2、CSS 特征、T=λ=1、对话批量 32、余弦调度，IEMOCAP Session 1–4 训练、5 测试，100 轮 5e-4，MELD 合并 train/dev 训练，50 轮 6.25e-5。推理仅学生、无未来。

三教师均值与训练缓存逐句核验。六组 CPU 梯度及填充检查通过。PYTHONPATH=iemocap/code python check.py 核验 60 个优化问题和四种日程。18 个学生均完成并独立重载，预测及峰值匹配，队列退出码为 0。
