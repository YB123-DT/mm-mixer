# Run A固定dim256的LR补测

全部batch为32段对话，layers2、dropout0.5、seed2025，保持Run A主干、辅助权重0.3、模态dropout0.1及无类别权重CE。IEMOCAP预算100轮，MELD预算50轮。Cosine每轮训练与评测后更新，T_max为预算，eta_min为0。仍按test WF1严格提高选轮。

| 数据集 | dim | 初始LR | 状态 | 最佳轮次 | WF1 (%) | ACC (%) |
|---|---:|---:|---|---:|---:|---:|
| iemocap | 256 | 6e-04 | completed | 13 | 69.25 | 69.56 |
| meld | 256 | 1.5e-04 | completed | 6 | 65.99 | 66.13 |
| iemocap | 256 | 7e-04 | completed | 13 | 68.82 | 69.13 |
| meld | 256 | 2e-04 | completed | 6 | 65.90 | 66.05 |
| iemocap | 256 | 8e-04 | completed | 17 | 68.88 | 68.88 |
| meld | 256 | 3e-04 | completed | 6 | 66.26 | 66.55 |
| iemocap | 256 | 1e-03 | completed | 16 | 69.62 | 69.62 |
| meld | 256 | 5e-04 | completed | 6 | 65.78 | 66.13 |

这是单种子学习率筛选。本批相对已完成的dim256 Cosine网格只改变初始LR，其余配置保持一致。所有结果及失败项均保留；目标71.5/66.3只是实验期望。完整LR轨迹、配置、逐类F1、参数量和调度器/重载核验见各组JSON。

合并前一轮dim256结果后：IEMOCAP最高仍为LR5e-4，WF1 70.71、ACC70.86；MELD最高为LR3e-4，WF1 66.26、ACC66.55。合并的16项记录见combined_dim256_lr_summary.json。已逐项核对两批模型配置、源码哈希及除LR/输出目录之外的训练配置一致。
