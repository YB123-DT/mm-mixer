# 历史预测残差诊断

基于 593b400 的 O2 预测与屏蔽历史预测。在 biggpu 的 /data2/yb/multimodalERC/O2_shift_20261213 下创建 residual 目录，tmux o2res13 执行以下命令。沿用 history_run.py 和冻结代码，数据哈希及环境见同目录 JSON。无 GPU、无 O2 重训。

```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=code OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 /data2/yb/reproduction_envs/s0/bin/python residual_probe.py
```

按模态用训练集非缺失输入拟合 32 维白化 PCA，随机种子 0。岭回归取同一说话人及其他说话人各最近一次有效特征和可用标记预测当前特征。当前及未来句不进入历史输入。MELD 沿用 train+dev。skill 是相对预测训练均值的测试平方误差降幅。拟合未使用情绪标签。

按当前可用模态组合，在训练集拟合 Ledoit-Wolf 残差协方差。joint 用完整协方差算每维马氏距离平方，independent 保留相同对角块并丢弃跨模态块，current 用当前白化特征均方。单模态只评测该模态有效的样本，confidence_v 是视觉子集的匹配基准。

true_shift 是有同说话人前次发言的全体样本，正例为真实情绪改变。分数独立于 O2 种子。disagree 仅纳入有同说话人历史且两路恰有一路正确的句子，正例为仅屏蔽历史版正确。repeat 另要求 O2 重复自己前次预测。三种子置信度差的样本量、正例数与 AUROC 均与 confidence_auc.csv 一致。ap 为平均精确率。高残差作为正方向，未根据测试结果反向或选阈值。

联合残差的转折 AUROC 在 IEMOCAP 和 MELD 为 0.5004 和 0.4950。disagree 的平均 AUROC 为 0.4192 和 0.5168，均低于置信度差。此诊断仅覆盖线性历史预测与残差幅度，无法排除带方向的情绪证据。测试峰值对照仅作探索。
