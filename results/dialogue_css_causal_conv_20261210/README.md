# F1-linear：因果深度卷积 k3 对照

6组新训练L1：两个数据集各seeds=[0,1,42]，共450epochs；在L轴Pre-LN增加并行的k3因果深度卷积残差。另列6条固定SHA的原F1_linear历史参考L0，不重训、不替换为F0。

所有新实验保持原始CSS输入、concat768→C、L Upgrade但跨模态共享QKV等时间变换、Static Signed M G1、因果上下文、无Aux/Entropy/类别权重/Z-score。D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、modality dropout0.1、batch32段对话、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP LR5e-4/100轮；MELD LR3e-4/50轮，优化仍合并Train+Dev，不拆分。沿用test WF1严格提高选轮，同分保留首次。

L1比历史L0增加1,536参数；卷积groups=D、无bias、左填充2、权重零初始化。共享FFN、共享QKV、分类头及训练配方不变。启动前须六条旧checkpoint的TAV精确replay完成，并冻结attention gate及summary的SHA；不按局部attention比例或分数正负放行。

## 每个种子

| 数据集 | 设置 | seed | 来源/状态 | 最佳轮 | WF1 (%) | ACC (%) | Macro F1 (%) | 参数量 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| iemocap | F1_linear | 0 | historical reference | 15 | 71.28 | 71.29 | 69.60 | 2,608,258 |
| meld | F1_linear | 0 | historical reference | 10 | 65.77 | 66.28 | 50.40 | 2,278,271 |
| iemocap | F1_linear | 1 | historical reference | 17 | 72.11 | 72.03 | 70.39 | 2,608,258 |
| meld | F1_linear | 1 | historical reference | 6 | 65.89 | 65.94 | 50.11 | 2,278,271 |
| iemocap | F1_linear | 42 | historical reference | 14 | 71.65 | 71.47 | 69.95 | 2,608,258 |
| meld | F1_linear | 42 | historical reference | 2 | 65.65 | 66.55 | 48.65 | 2,278,271 |
| iemocap | L1 | 0 | completed | 15 | 71.39 | 71.41 | 69.73 | 2,609,794 |
| meld | L1 | 0 | completed | 10 | 65.86 | 66.44 | 50.29 | 2,279,807 |
| iemocap | L1 | 1 | completed | 17 | 72.48 | 72.46 | 70.79 | 2,609,794 |
| meld | L1 | 1 | completed | 6 | 65.98 | 66.05 | 50.14 | 2,279,807 |
| iemocap | L1 | 42 | completed | 14 | 71.37 | 71.23 | 69.61 | 2,609,794 |
| meld | L1 | 42 | completed | 7 | 65.65 | 65.86 | 50.80 | 2,279,807 |

## 完整三种子 mean±sample SD

| 数据集 | 设置 | 完成 | WF1 (%) | ACC (%) | Macro F1 (%) |
|---|---|---:|---:|---:|---:|
| iemocap | F1_linear | 3/3 | 71.68±0.42 | 71.60±0.38 | 69.98±0.40 |
| iemocap | L1 | 3/3 | 71.75±0.63 | 71.70±0.66 | 70.04±0.65 |
| meld | F1_linear | 3/3 | 65.77±0.12 | 66.26±0.31 | 49.72±0.94 |
| meld | L1 | 3/3 | 65.83±0.17 | 66.12±0.29 | 50.41±0.35 |

SD使用ddof=1；不足三个已核验种子不计算mean±SD。

## 同种子配对：L1 − 历史 L0 (F1_linear)

| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) | ΔMacro F1 (pp) |
|---|---|---:|---:|---:|---:|
| iemocap | L1-F1_linear | 0 | +0.1110 | +0.1232 | +0.1275 |
| iemocap | L1-F1_linear | 1 | +0.3625 | +0.4313 | +0.3924 |
| iemocap | L1-F1_linear | 42 | -0.2786 | -0.2465 | -0.3337 |
| meld | L1-F1_linear | 0 | +0.0894 | +0.1533 | -0.1099 |
| meld | L1-F1_linear | 1 | +0.0866 | +0.1149 | +0.0322 |
| meld | L1-F1_linear | 42 | +0.0034 | -0.6897 | +2.1529 |

| 数据集 | 比较 | WF1正/平/负 | mean ΔWF1±SD (pp) | 三种子全正 |
|---|---|---|---:|---|
| iemocap | L1-F1_linear | 2/0/1 | +0.0649±0.3230 | False |
| meld | L1-F1_linear | 3/0/0 | +0.0598±0.0489 | True |

## iemocap 每个种子逐类 F1 (%)

| 设置 | seed | happiness | sadness | neutral | anger | excited | frustration |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 52.60 | 80.30 | 74.42 | 68.25 | 71.35 | 70.67 |
| F1_linear | 1 | 50.51 | 79.39 | 74.36 | 70.89 | 77.74 | 69.46 |
| F1_linear | 42 | 52.35 | 79.13 | 73.35 | 67.22 | 79.06 | 68.57 |
| L1 | 0 | 52.94 | 80.30 | 74.55 | 68.25 | 71.72 | 70.59 |
| L1 | 1 | 51.23 | 79.39 | 74.62 | 71.26 | 78.49 | 69.72 |
| L1 | 42 | 51.70 | 78.87 | 73.30 | 66.67 | 79.00 | 68.15 |

## iemocap 逐类 F1 mean±sample SD (%)

| 设置 | happiness | sadness | neutral | anger | excited | frustration |
|---|---:|---:|---:|---:|---:|---:|
| F1_linear | 51.82±1.14 | 79.61±0.62 | 74.04±0.60 | 68.79±1.90 | 76.05±4.12 | 69.57±1.05 |
| L1 | 51.96±0.88 | 79.52±0.73 | 74.16±0.74 | 68.73±2.34 | 76.40±4.06 | 69.49±1.24 |

## meld 每个种子逐类 F1 (%)

| 设置 | seed | neutral | surprise | fear | sadness | joy | disgust | anger |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 79.28 | 57.46 | 25.64 | 42.01 | 62.57 | 31.93 | 53.94 |
| F1_linear | 1 | 78.76 | 59.51 | 22.68 | 43.18 | 64.49 | 29.06 | 53.08 |
| F1_linear | 42 | 79.75 | 59.76 | 28.87 | 37.66 | 63.46 | 17.78 | 53.28 |
| L1 | 0 | 79.48 | 57.35 | 25.86 | 41.67 | 62.65 | 30.77 | 54.28 |
| L1 | 1 | 78.93 | 59.61 | 22.68 | 43.06 | 64.31 | 29.06 | 53.33 |
| L1 | 42 | 78.89 | 57.41 | 28.80 | 39.76 | 63.85 | 33.33 | 53.59 |

## meld 逐类 F1 mean±sample SD (%)

| 设置 | neutral | surprise | fear | sadness | joy | disgust | anger |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 79.26±0.49 | 58.91±1.26 | 25.73±3.09 | 40.95±2.91 | 63.51±0.96 | 26.26±7.48 | 53.43±0.45 |
| L1 | 79.10±0.33 | 58.13±1.29 | 25.78±3.06 | 41.49±1.66 | 63.60±0.86 | 31.05±2.15 | 53.74±0.49 |

PR：已有训练产物若含逐类Precision/Recall则原样保留；只有F1时不反推PR，另行使用纯推理记录，不在本collector中补算。全部失败、缺失、单种子反转均保留；小差值和三次同号不自动代表统计显著。

## 本轮解释

L1两个数据集的平均WF1为71.745322±0.632977和65.831050±0.166220（sampleSD），相对L0平均+0.064945/+0.059811pp。IEMOCAP两seed为正、seed42下降0.278640pp；MELD三seed为正但seed42仅+0.003420pp，不能将三次同号等同显著性证据。MELD ACC均值反而−0.140485pp；Macro提升主要来自seed42，因此不存在全指标普遍提升。

[基线Attention统计](../dialogue_css_attention_distance_20261210/README.md)显示现有head已覆盖近远尺度。IEM全有效query历史最近两句23.79%，long-prefix21.26%；MELD分别48.75%/35.15%。t4+汇总含多个key，其占比大不能直接解释为偏好远距；相对可用key的均匀参考，近邻已得到放大。head0/7历史lag在IEM约15.92/2.83、MELD4.99/2.71。

本次Conv是单一固定方案：共享模态filter、每block一套k3 causal depthwise、原L preLN局部分支、零初始化、同原dropout/residual，current+t−1+t−2，增加1536参数。它提供了小幅结果变化，但不能凭Attention权重或三seed小差值证明Conv冗余/有效机制，也不能证明“最近两轮尚未表达”。Attention质量不含identity residual，key/value也可能已含此前上下文。

所有原定seed与负结果保留，未扩kernel/超参或组合其他模块。实验仅在独立分支和worktree，主分支原模型不修改、不自动合并。

最终独立审计通过：6fresh/450epochs、9模块源码和冻结gate、原数据/Test标签/选轮/Cosine与保存预测指标独立复算一致，4个完整三种子组和配对差值吻合。全部12个Conv权重张量的3个tap均非零，已真实训练；精确tap范数/平方范数比见conv_tap_norms.json，参数大小不等于特征贡献。主worktree HEAD与模型源文件仍为原8c36120。
