# 固定三教师平均，改变非真类条件 KL 权重

[逐种子与选轮](strength.csv) · [损失与梯度核验](../../experiments/o2_e/strength.py)

对训练真类 y，三教师平均概率为 q，学生概率为 p。设 r 为 q 在 y 以外的总概率。标准 KL 等于真类对其余类的二元 KL 加 r 倍其余类条件 KL。保留二元项，改变第二项系数。T=1，纯蒸馏，无额外硬标签 CE。为避免从 1 减去接近 1 的数，直接累加其余类概率。原始 r 的训练均值和中位数分别为 IEMOCAP 0.1361、0.0316 和 M3ED④ 0.1146、0.0144。固定系数 1 同时改变相对尺度及样本间权重。

|条件 KL 系数|IEMOCAP 测试峰值|M3ED④ 测试峰值|M3ED④ 验证选轮后测试|
|---|---:|---:|---:|
|r 原始|73.35 ± 0.05|51.62 ± 0.51|51.30 ± 0.34|
|0.5r|73.25 ± 0.27|51.65 ± 0.43|51.21 ± 0.15|
|2r|73.23 ± 0.29|51.52 ± 0.33|51.36 ± 0.37|
|4r|73.36 ± 0.11|51.45 ± 0.20|51.29 ± 0.33|
|1|73.01 ± 0.27|51.46 ± 0.29|51.31 ± 0.26|

种子 0、1、42 的 WF1 均值 ± 样本标准差。测试峰值用于探索。IEMOCAP 教师也使用过测试选轮。4r 在 IEMOCAP 上仅比原始高 0.0031 个百分点，只有 seed 0 提升。数据未支持统一放大非真类条件项。未匹配总梯度范数，也未检验逐样本自适应权重。

biggpu 的 O2_Strength_20261214，tmux kdstrength，queue.log 记录宿主 GPU、UUID 与 PID。experiment_commit、hashes、environment.txt 和逐任务配置记录版本与环境。复用 O2_KDHigh_20261213、O2_E_20261214、O2_M3E_20261214 和 O2_M3ED_F4Peak_20261214。新同级目录中复制 experiments/o2_e 的 strength.py、strength.sh、strength_report.py、launch.py、agreement.py、m3.py、study.py、conditional_report.py 和 experiments/o2_seedkd/kd.py，执行 bash strength.sh 和 python3 strength_report.py。两套训练缓存和各任务首批数据核对 KL 分解、梯度与掩码。24 项共 1800 轮，IEMOCAP 每项 100 轮、M3ED④ 每项 50 轮，检查点重载通过，队列退出码 0。
