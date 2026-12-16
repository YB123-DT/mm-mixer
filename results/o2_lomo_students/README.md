# 四视角 Brier 蒸馏对照

[三种子结果](summary.csv) · [选轮及逐类 F1](records.json) · [权重](weights.json) · [目标核验](audit.json) · [脚本](../../experiments/o2_lomo_students)

|数据配置|Mean|Full|Mass|Mass − Full|
|---|---:|---:|---:|---:|
|iemocap|73.35 ± 0.05|73.34 ± 0.28|73.45 ± 0.26|+0.11|
|meldA|66.66 ± 0.11|66.51 ± 0.08|66.64 ± 0.12|+0.13|
|meldB|66.66 ± 0.11|66.69 ± 0.15|66.68 ± 0.13|-0.01|
|f1|53.48 ± 0.18|53.90 ± 0.31|53.92 ± 0.14|+0.02|
|f4|51.30 ± 0.34|55.21 ± 0.04|54.72 ± 0.48|-0.49|

M3ED④ 上 Full 三个种子都高于 Mass。IEMOCAP 和 MELD-A 则三个种子都由 Mass 领先 Full。未观察到跨设置一致的解耦优势。

## 设计

- Mean 复用原始 TAV 三教师概率均值。Full 以固定 Brier 权重混合 TAV、TV、TA、AV 的完整分布。Mass 逐句保留 Full 的真类概率，其余概率按 TAV 均值排除真类后的相对比例分配。两种方法共用四个视角，每个视角取独立训练的 0、1、42 号教师的概率均值。T=1，蒸馏权重为 1。每个学生使用 TAV 输入，推理只需要单个因果 O2。
- 权重估计沿用单种子 42，权重顺序见上。IEMOCAP 用 Session 4，MELD-A 用内部留出对话，见[内部拟合](../o2_lomo_brier)。MELD-B 另训四个仅用官方 Train 的教师，在 1,109 条官方 Dev 上选轮和拟合。M3ED①、④ 使用[官方验证集 Brier 权重](../o2_view_quality/simplex.csv)。两种 M3ED 输入共用同一批对话，音频分别为 IS10、wav2vec。
- 正式 IEMOCAP 教师与学生用 Session 1–4，MELD 两组正式教师与学生都用 Train + Dev。沿用 CSS 历史测试 WF1 选轮，分数可能偏高，仅供探索。M3ED 按官方 Dev WF1 选轮，表中为相应 Test WF1。不同于按测试最高轮次统计的历史表格。
- 每组报告三个学生的均值及样本标准差。两种 MELD 权重方案共享同一批学生基线和教师。Full 与 Mass 的比较只改变非真类分配。与 Mean 相比还增加了教师数量，无法单独归因于 Brier。未使用额外人工投票。

## 复现记录

biggpu 的 /data2/yb/multimodalERC/O2_LOMOStudents_20261216，GPU 3、5 按 UUID 绑定。训练基于 efe0003 和归档 O2 训练器。tmux 会话 lomo_dev16、lomo_spec16、lomo_targets16、lomo_student16。服务器保存配置、哈希、环境、预测和权重，日志为 dev.log、teachers.log、targets.log、students.log，各任务日志按名称分开。

在同级私有新目录放入本组脚本及 experiments/o2_lomo_brier/teacher.py、experiments/o2_view_quality/simplex.py 和 results/o2_view_quality/simplex.csv。保留已归档的教师和数据目录，执行 bash reproduce.sh。复现脚本按阶段顺序运行，原始调度允许就绪的数据集提前训练。未上传私有数据。
