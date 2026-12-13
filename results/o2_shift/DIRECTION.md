# 历史影响方向

在 c293100 的三个 O2 测试峰值上复用 confidence_replay.py 的 CPU 重放，未训练或调阈值。执行 OPENBLAS_NUM_THREADS=1 python direction.py <历史实验目录>。只需 confidence 和 masked 两个子目录。遵循 confidence_auc.csv 的分歧口径，保留有同说话人前次发言的样本。repeat 还要求完整 O2 重复其自身前次预测。完整模型与仅看当前句的下游模型共享权重。后者存在推理分布偏移。

各路概率取对数并减去各自类别均值，得到中心化 logits。full 为完整模型，self 为屏蔽历史分支，prev 为同说话人上一句的完整预测。a 和 b 分别为 full 和 self 的首选类别。

- confidence 是 self 最大概率减 full 最大概率。
- toward_previous 是 full 减 self 所得向量与 prev 的余弦。
- current_conflict 是 1 减 self 与 prev 的余弦。
- pair_margin 是 self 支持 b 相对 a 的分差，减去 full 支持 a 相对 b 的分差。

[排序结果](direction_summary.csv) 和 [逐种子结果](direction_seeds.csv) 仅用恰好一路正确的分歧，正例为 self 正确。所有分数均按高值指向历史有害计算，未倒转方向。diff 为相对 confidence 的 AUROC 差，low/high 为按对话有放回采样 2000 次的 95% 百分位区间，同一数据集各种子共享抽样索引，再平均各自的配对差。区间仅描述现有测试对话的抽样变化，未覆盖训练与选轮偏差。

[切换](direction_switch.csv) 从 full 出发，分数大于零时改信 self。相反，[类别对](direction_pairs.csv) 和 [事后分组](direction_strata.csv) 从 self 切到 full，rescued 为纠正，harmed 为改错。类别对为三个种子加总的预测次数，未去重。事后分组中的 shift 和 stay 由真实同说话人标签定义，不能用于部署。n 含双方均错。toward_auc 在该组恰好一方正确的句子中计算。

重复历史预测时，MELD 上转折组恢复历史后三次净变化为 −9、−12、−22，延续组为 +39、+34、+47。方向分数在转折组接近随机，直接切换会损害延续组。当前证据不足以支持按历史吸引方向切换。
