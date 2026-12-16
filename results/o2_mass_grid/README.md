# Mass 权重对照

只改变 TV 教师在真实类别上的权重。三位 TAV 和三位 TV 教师各自先取预测概率均值。真实标签 y 的概率为 (1−α) TAV(y) + α TV(y)。其余概率按 TAV 在非目标类别间的条件分布分配。学生保留完整输入，温度和 KL 权重均为 1。使用数据集主标签，不需要额外投票。这里的 α 是 TV 比例，代码中 kd_alpha 仍为 1。

[各组均值与配对变化](summary.csv) · [各次选轮、逐类 F1 与哈希](records.json) · [实验脚本](../../experiments/o2_mass_grid)

## 三种子 WF1

|TV 权重|IEMOCAP|MELD|M3ED④|M3ED④ 验证|
|---|---|---|---|---|
|0.0|73.35 ± 0.05|66.66 ± 0.11|51.30 ± 0.34|55.82|
|0.1|73.31 ± 0.17|66.63 ± 0.14|51.99 ± 0.19|56.39|
|0.2|73.27 ± 0.02|66.61 ± 0.12|52.70 ± 0.24|57.38|
|0.3|73.21 ± 0.02|66.53 ± 0.03|53.48 ± 0.24|58.18|
|0.4|73.43 ± 0.15|66.45 ± 0.07|53.85 ± 0.12|59.18|
|0.5|73.45 ± 0.12|66.40 ± 0.17|54.48 ± 0.29|60.10|

36 次新训练重载通过，另核验 18 条端点记录。M3ED④ 的验证均值在本轮最高权重 0.5 处最大，尚未检验更高权重。降低 TV 权重时 MELD 均值回升，IEMOCAP 无单调趋势。四个中间点均未同时改善三个数据集。

## 口径

- 预设 0.1、0.2、0.3、0.4。复用原有 0 和 0.5 两个端点。每组学生种子 0、1、42，共用固定教师池。标准差按三个学生计算。每个条件均报告，不能按测试最高分给三个数据集分别挑超参数。
- IEMOCAP 第五场测试，100 轮，学习率 0.0005，dropout 0.5，模态失活 0.1。MELD 合并训练和开发集，50 轮，学习率 0.0000625，dropout 0.4，模态失活 0。英语沿用历史测试 WF1 选轮，结果可能偏高，仅用于探索。M3ED④ 用相同的微调 wav2vec 特征，50 轮，学习率 0.0000625，dropout 0.4，按验证 WF1 选轮。只用 M3ED④ 的三种子平均验证 WF1 比较系数。三库 batch 均为 32 段对话。
- 逐类顺序分别为 IEMOCAP 的 Happy/Sad/Neutral/Angry/Excited/Frustrated，MELD 的 Neutral/Surprise/Fear/Sadness/Joy/Disgust/Anger，以及 M3ED④ 的 Happy/Neutral/Sad/Disgust/Anger/Fear/Surprise。

## 复现

biggpu 的 /data2/yb/multimodalERC/O2_MassGrid_20261216，tmux mass_grid16，宿主机 3 和 5，按 UUID 指定，每卡 3 个进程。基于 78836d3，沿用 O2_ViewFactor_20261215 (b88576a) 的模型、缓存与训练代码。在同级新目录复制本组脚本后执行 bash setup.sh，再用 python3 collect.py 导出 records.json。训练目录保留 environment.txt、devices.csv、queue.log 和各次配置与日志。原始特征、单条预测和模型权重留在服务器。复制 records.json 回本目录，在仓库根目录运行 python experiments/o2_mass_grid/report.py。脚本逐一对照两端历史记录并计算三种子统计。
