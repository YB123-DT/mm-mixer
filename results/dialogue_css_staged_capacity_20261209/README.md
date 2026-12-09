# Run A容量与正则分阶段筛选

本轮全部完成：21次新训练、11次复用、无失败。两个数据集各阶段均选回dim256、2层、dropout0.5，辅助权重0.3及模态dropout0.1也分别是各自最高分，因此共同选择没有发生性能折中。最高WF1仍为IEMOCAP70.71、MELD66.26，没有超过此前最佳。

seed2025；batch32段对话；IEMOCAP固定LR5e-4/100轮，MELD固定LR3e-4/50轮；Cosine。依次选择dim、层数、dropout，再选择两个数据集共同的辅助权重和模态dropout。仍按test WF1严格提高选轮。

每个阶段需全部候选核验后才能进入下一阶段；辅助阶段需两数据集都完成dropout阶段。共同参数按相对默认anchor的两个数据集等权平均WF1变化选取，平分按更好的最差变化、默认值、较小数值排序。完整规则与每项变化保存在final_state.json。

| 数据集 | 阶段 | dim | 层数 | dropout | λaux | 模态dropout | 状态 | 最佳轮次 | WF1 | ACC |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| iemocap | dim | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 19 | 70.71 | 70.86 |
| iemocap | dim | 384 | 2 | 0.5 | 0.3 | 0.1 | completed | 18 | 69.65 | 69.69 |
| iemocap | dim | 512 | 2 | 0.5 | 0.3 | 0.1 | reused | 7 | 68.44 | 68.33 |
| meld | dim | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 6 | 66.26 | 66.55 |
| meld | dim | 384 | 2 | 0.5 | 0.3 | 0.1 | completed | 5 | 65.09 | 65.52 |
| meld | dim | 512 | 2 | 0.5 | 0.3 | 0.1 | completed | 4 | 65.16 | 66.36 |
| iemocap | layers | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 19 | 70.71 | 70.86 |
| iemocap | layers | 256 | 3 | 0.5 | 0.3 | 0.1 | completed | 13 | 68.88 | 68.95 |
| iemocap | layers | 256 | 4 | 0.5 | 0.3 | 0.1 | completed | 10 | 68.45 | 68.52 |
| iemocap | dropout | 256 | 2 | 0.3 | 0.3 | 0.1 | completed | 10 | 68.32 | 68.33 |
| iemocap | dropout | 256 | 2 | 0.4 | 0.3 | 0.1 | completed | 11 | 69.09 | 69.07 |
| iemocap | dropout | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 19 | 70.71 | 70.86 |
| meld | layers | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 6 | 66.26 | 66.55 |
| meld | layers | 256 | 3 | 0.5 | 0.3 | 0.1 | completed | 3 | 65.53 | 66.17 |
| meld | layers | 256 | 4 | 0.5 | 0.3 | 0.1 | completed | 8 | 65.85 | 65.86 |
| meld | dropout | 256 | 2 | 0.3 | 0.3 | 0.1 | completed | 6 | 65.42 | 66.02 |
| meld | dropout | 256 | 2 | 0.4 | 0.3 | 0.1 | completed | 6 | 65.94 | 66.36 |
| meld | dropout | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 6 | 66.26 | 66.55 |
| iemocap | auxiliary | 256 | 2 | 0.5 | 0.1 | 0.1 | completed | 19 | 70.54 | 70.61 |
| iemocap | auxiliary | 256 | 2 | 0.5 | 0.2 | 0.1 | completed | 19 | 70.20 | 70.30 |
| iemocap | auxiliary | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 19 | 70.71 | 70.86 |
| iemocap | auxiliary | 256 | 2 | 0.5 | 0.5 | 0.1 | completed | 19 | 70.34 | 70.55 |
| meld | auxiliary | 256 | 2 | 0.5 | 0.1 | 0.1 | completed | 6 | 66.20 | 66.48 |
| meld | auxiliary | 256 | 2 | 0.5 | 0.2 | 0.1 | completed | 6 | 66.12 | 66.40 |
| meld | auxiliary | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 6 | 66.26 | 66.55 |
| meld | auxiliary | 256 | 2 | 0.5 | 0.5 | 0.1 | completed | 6 | 66.09 | 66.40 |
| iemocap | modality | 256 | 2 | 0.5 | 0.3 | 0.0 | completed | 13 | 69.49 | 69.62 |
| iemocap | modality | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 19 | 70.71 | 70.86 |
| iemocap | modality | 256 | 2 | 0.5 | 0.3 | 0.15 | completed | 17 | 69.52 | 69.50 |
| meld | modality | 256 | 2 | 0.5 | 0.3 | 0.0 | completed | 9 | 66.13 | 66.36 |
| meld | modality | 256 | 2 | 0.5 | 0.3 | 0.1 | reused | 6 | 66.26 | 66.55 |
| meld | modality | 256 | 2 | 0.5 | 0.3 | 0.15 | completed | 6 | 65.95 | 66.28 |

共同选择：`{"auxiliary_weight": 0.3, "modality_dropout": 0.1}`。

## auxiliary_weight共同选择明细

| 候选 | IEMOCAP ΔWF1 | MELD ΔWF1 | 平均ΔWF1 |
|---:|---:|---:|---:|
| 0.1 | -0.1752 | -0.0583 | -0.1168 |
| 0.2 | -0.5125 | -0.1407 | -0.3266 |
| 0.3 | +0.0000 | +0.0000 | +0.0000 |
| 0.5 | -0.3771 | -0.1704 | -0.2737 |

## modality_dropout共同选择明细

| 候选 | IEMOCAP ΔWF1 | MELD ΔWF1 | 平均ΔWF1 |
|---:|---:|---:|---:|
| 0.0 | -1.2201 | -0.1273 | -0.6737 |
| 0.1 | +0.0000 | +0.0000 | +0.0000 |
| 0.15 | -1.1950 | -0.3089 | -0.7520 |

单种子、测试峰值选轮的分阶段搜索；共同配方不保证是两个数据集各自独立最优。所有有效结果、复用来源和失败项均保留；该搜索不能证明模型全局最优。逐类F1、实际参数量、完整曲线与重载证明见各物理运行JSON。
