# 固定 T=1、λ=1 后的逐句诊断

[逐类](class_delta.csv) · [翻转](flips.csv) · [共同错误](errors.csv) · [脚本](../../../experiments/o2_seedkd/pure_diagnosis.py)

按种子 0、1、42 将原始 O2 与同种子的纯蒸馏学生配对。各学生均使用三位原始教师的平均训练概率。这里的教师一致指测试时三个最高概率类别相同。教师全错允许预测类别不同。n 是独立话语数，fixed、broken、changes、recovered 是三次评测累计的预测次数。各分组有重叠，不能直接相加。测试峰值选轮，分组分析为事后描述。

|数据集|测试话语|教师分歧|分歧组 ACC 变化|一致组净纠正|分歧组净纠正|教师全错中的学生命中率|
|---|---:|---:|---:|---:|---:|---:|
|IEMOCAP|1623|354|46.14 → 54.80|−18|+92|37/(308×3) = 4.00%|
|MELD|2610|233|36.91 → 38.20|0|+9|12/(772×3) = 0.52%|

MELD 中三教师全错的 772 句有 714 句三者判成同一个错误类别，273 句均预测 Neutral。真实类别属于 Fear、Sadness、Disgust 的 326 句中，209 句教师全错，96 句均预测 Neutral。Neutral 是部分原因。分歧组占比较低且组内增益较小，两项可直接分解 ACC；WF1 使用逐类 F1 与支持度分解。无法单独辨别特征质量、类别不均衡或标签歧义的因果作用。

训练集的 train_teacher_recall 是合并概率取最大类后在训练集的召回，无法作为泛化估计。IEMOCAP 没有 Fear、Disgust，errors.csv 的 fear_sad_disgust 行只含 Sadness。

在 biggpu 原 O2_KDHigh_20261213 下创建 pure 子目录，将其 iemocap、meld 分别链接至上级同名目录，使用 s0 环境在该目录 CPU 运行 pure_diagnosis.py。脚本核对话语标签顺序、学生配置和原始 WF1，不训练模型。
