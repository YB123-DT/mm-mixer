# O2 正反向并行对照

[模型](../../experiments/o2_parallel/model.py) · [训练](../../experiments/o2_parallel/run.py) · [逐种子分数及检查点哈希](scores.csv)

每个模型用一个交叉熵目标联合训练。past 是原始单向 O2，both 在同一注意力内开放两个方向。fr 在投影后分支，各自使用独立的两层 M→L→D。正向仅允许 j≤i，反向仅允许 j≥i。两路按原话语位置拼接后共用一个 Linear(1536,C)。ff 与 fr 参数量一致，第二路也只看过去和当前。双路从相同初值出发，梯度独立，投影和输入掩码共享。both 和 fr 在推理时需要未来话语，只适用于离线。因果性检查针对预提取特征输入之后的计算。

CSS 特征，IEMOCAP Session 1–4 训练、5 测试，MELD 合并训练与开发集。每批 32 段对话，AdamW，余弦衰减，梯度裁剪 1，权重衰减 0.0001。IEMOCAP 100 轮，LR 0.0005，dropout 0.5，模态 dropout 0.1。MELD 50 轮，LR 0.0000625，dropout 0.4，模态 dropout 0。每组重训种子 0、1、42，预定训练进度 20% 和末轮，训练结束才重载评测。没有蒸馏或测试峰值选轮。新训练使用统一的独立 O2 实现和对话批次打乱顺序，历史最佳结果不可直接作对照。

biggpu 上 O2_TwoWay_20261214，基础提交 5528dfe。沿用相邻 O2_KDMean_20261214 的 base 和 code 链接及 s0 环境。复制本分支 experiments/o2_parallel、o2_architecture、o2_seedkd、o2_m3ed 到新目录，PYTHONPATH 指向存档 code。CPU 运行 python -m experiments.o2_parallel.check 复核双向掩码、缺失模态、梯度、参数更新和单向输出。tmux o2two 内运行 python experiments/o2_parallel/queue_runs.py，限宿主 0、1、3 的 UUID，OMP、MKL、OPENBLAS 线程数均为 1。执行 python experiments/o2_parallel/report.py 核查产物并导出 scores.csv。命令日志 queue.log、各任务配置、哈希和检查点留在服务器。

## 隐藏宽度对照

[加宽逐种子成绩](wide.csv)。在 O2_TwoWayWide_20261214（tmux o2wide）运行相同队列和报告脚本，两条命令都附加 --wide。单路宽度从 256 增至 384，头数 8 不变，每头 32→48，FFN 内层 1024→1536，投影、M 轴和分类头随宽度变化。未单独调学习率。下表为三种子 WF1 均值。

|方案|IEMOCAP 第20轮|第100轮|MELD 第10轮|第50轮|
|---|---:|---:|---:|---:|
|past|70.35|69.47|65.90|65.08|
|both|70.12|68.37|65.50|64.55|
|ff|70.53|69.49|65.56|65.00|
|fr|68.01|69.04|65.44|64.99|
|past384|70.63|68.92|65.48|64.58|
|both384|68.83|68.29|65.14|64.30|
