# Run A Cosine学习率筛选

全部batch为32段对话，layers2、dropout0.5、seed2025，保持Run A主干、辅助权重0.3、模态dropout0.1及无类别权重CE。IEMOCAP预算100轮，MELD预算50轮。Cosine每轮训练与评测后更新，T_max为预算，eta_min为0。仍按test WF1严格提高选轮。

| 数据集 | dim | 初始LR | 状态 | 最佳轮次 | WF1 (%) | ACC (%) |
|---|---:|---:|---|---:|---:|---:|
| iemocap | 256 | 2e-04 | completed | 24 | 69.55 | 69.56 |
| meld | 256 | 1e-05 | completed | 37 | 65.32 | 66.09 |
| iemocap | 512 | 2e-04 | completed | 45 | 69.70 | 69.62 |
| iemocap | 256 | 3e-04 | completed | 30 | 70.31 | 70.36 |
| meld | 256 | 3e-05 | completed | 18 | 65.72 | 65.98 |
| iemocap | 512 | 3e-04 | completed | 31 | 68.29 | 68.58 |
| iemocap | 256 | 4e-04 | completed | 13 | 70.28 | 70.06 |
| meld | 256 | 5e-05 | completed | 18 | 65.94 | 65.90 |
| iemocap | 512 | 4e-04 | completed | 16 | 68.89 | 68.95 |
| iemocap | 256 | 5e-04 | completed | 19 | 70.71 | 70.86 |
| meld | 256 | 1e-04 | completed | 6 | 65.96 | 66.09 |
| iemocap | 512 | 5e-04 | completed | 7 | 68.44 | 68.33 |

这是单种子学习率筛选。原始Run A使用dropout0.4且没有Cosine；因此与原版比较时，不能把变化单独归因于学习率。所有结果及失败项均保留；目标71.5/66.3只是实验期望。完整LR轨迹、配置、逐类F1、参数量和调度器/重载核验见各组JSON。
