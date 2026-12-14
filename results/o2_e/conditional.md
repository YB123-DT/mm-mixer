# 真类概率和竞争情绪分配的解耦对照

[逐种子峰值及验证选轮](conditional.csv) · [训练目标变化](edits.csv) · [代码](../../experiments/o2_e/conditional.py)

每位教师的非真类概率和为 r，除以 r 后的条件分布为 u。概率平均的非真类部分为 mean(r u)，解耦目标为 mean(r) mean(u)，差异对应逐类协方差。实际计算保留原真类概率和原剩余质量，用训练标签区分真类。温度与蒸馏权重均为 1。学生推理无标签或教师输入。

|训练目标|IEMOCAP 峰值|M3ED④ 峰值|M3ED④ 验证选轮后测试|
|---|---:|---:|---:|
|mean 原始平均|73.35 ± 0.05|51.62 ± 0.51|51.30 ± 0.34|
|all 全量解耦|73.47 ± 0.32|51.62 ± 0.50|51.17 ± 0.19|
|gate 选择性解耦|73.35 ± 0.12|51.65 ± 0.48|51.33 ± 0.31|
|random 匹配随机对照|73.20 ± 0.23|51.61 ± 0.52|51.35 ± 0.31|

种子 0、1、42，测试 WF1 均值 ± 样本标准差。测试选峰仅供探索。IEMOCAP 沿用历史测试选轮教师。全量解耦的 IEMOCAP 增益主要来自种子 0，M3ED④ 未复现。选择性解耦在 M3ED④ 验证选轮下低于随机对照。未验证稳定收益。

gate 只在排除真类后三教师首选为两票对一票、概率平均首选与多数不同的训练话语上执行解耦。分别处理 256 和 915 条，208 和 492 条回到多数首选。多数首选不等于正确。random 在两票对一票、原均值已符合多数的互斥池内，按同真类、剩余质量最近三条中随机挑一条，无放回匹配。匹配固定一次，三个种子共享，未匹配概率变化幅度。选择性修改的全训练集平均总变差距离仅 0.000596 和 0.000199。

biggpu 的 O2_Conditional_20261214，tmux condkd、condretry，queue.log、retry.log 记录卡号、UUID 与 PID。源版本见 experiment_commit、retry_commit 及最终修复，环境见 environment.txt。初次 M3ED 读错目标路径，在更新前被哈希拦截，修复后独立重启九项。重试队列退出时计数变量未定义，修复后按 verified 标记重验 18 项并重跑报告，final.exit 为 0。九个 IEMOCAP 学生各 100 轮，九个 M3ED④ 学生各 50 轮，均重载检查点，M3ED④ 另核对验证最佳预测。

同级新目录放入 experiments/o2_e 的 conditional.py、conditional.sh、conditional_report.py、agreement.py、m3.py、study.py、launch.py 及 experiments/o2_seedkd/kd.py。保留同级原缓存与基线目录，执行 bash conditional.sh，然后 python3 conditional_report.py。未上传模型与样本数据。
