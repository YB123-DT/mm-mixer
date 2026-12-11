# F1-linear：输入特征Dropout0.2独立对照

6组新训练：两个数据集各seed0/1/42；另列6条冻结的历史F1-linear参考。仅在原LayerNorm→Linear→GELU→Dropout0.5之前增加逐特征输入Dropout0.2，0新增参数。模态物理可用性在augmentation之前从原始输入计算，缺失/填充仍屏蔽。

保持原CSS、BS32段对话、D256/2层/8头、共享升级L和FFN、Static Signed M、Concat Linear；dropout0.5/attndrop0.1/moddrop0.1、AdamW1e-4、Cosine；IEM lr5e-4/100轮，MELD lr3e-4/50轮。无Aux/Entropy/Z-score/类别权重/R-Drop/门控M/Embedding。MELD仍合并Train+Dev，沿用用户指定strict peak Test WF1选轮。

## 每个种子

| 数据集 | 设置 | seed | 来源/状态 | 最佳轮 | WF1 (%) | ACC (%) | Macro F1 (%) | 参数量 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| iemocap | F1_linear | 0 | historical reference | 15 | 71.28 | 71.29 | 69.60 | 2,608,258 |
| meld | F1_linear | 0 | historical reference | 10 | 65.77 | 66.28 | 50.40 | 2,278,271 |
| iemocap | F1_linear | 1 | historical reference | 17 | 72.11 | 72.03 | 70.39 | 2,608,258 |
| meld | F1_linear | 1 | historical reference | 6 | 65.89 | 65.94 | 50.11 | 2,278,271 |
| iemocap | F1_linear | 42 | historical reference | 14 | 71.65 | 71.47 | 69.95 | 2,608,258 |
| meld | F1_linear | 42 | historical reference | 2 | 65.65 | 66.55 | 48.65 | 2,278,271 |
| iemocap | InputD20 | 0 | completed | 26 | 71.49 | 71.35 | 70.21 | 2,608,258 |
| meld | InputD20 | 0 | completed | 3 | 65.57 | 65.86 | 48.39 | 2,278,271 |
| iemocap | InputD20 | 1 | completed | 20 | 72.02 | 72.21 | 70.47 | 2,608,258 |
| meld | InputD20 | 1 | completed | 9 | 65.90 | 66.36 | 50.23 | 2,278,271 |
| iemocap | InputD20 | 42 | completed | 17 | 71.79 | 71.78 | 70.26 | 2,608,258 |
| meld | InputD20 | 42 | completed | 2 | 65.70 | 66.82 | 48.49 | 2,278,271 |

## 完整三种子 mean±sample SD

| 数据集 | 设置 | 完成 | WF1 (%) | ACC (%) | Macro F1 (%) |
|---|---|---:|---:|---:|---:|
| iemocap | F1_linear | 3/3 | 71.68±0.42 | 71.60±0.38 | 69.98±0.40 |
| iemocap | InputD20 | 3/3 | 71.77±0.26 | 71.78±0.43 | 70.31±0.14 |
| meld | F1_linear | 3/3 | 65.77±0.12 | 66.26±0.31 | 49.72±0.94 |
| meld | InputD20 | 3/3 | 65.72±0.17 | 66.35±0.48 | 49.04±1.03 |

SD使用ddof=1；不足三个已核验种子不计算mean±SD。

## 同种子配对

| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) | ΔMacro F1 (pp) |
|---|---|---:|---:|---:|---:|
| iemocap | InputD20-F1_linear | 0 | +0.2130 | +0.0616 | +0.6081 |
| iemocap | InputD20-F1_linear | 1 | -0.0938 | +0.1848 | +0.0797 |
| iemocap | InputD20-F1_linear | 42 | +0.1393 | +0.3081 | +0.3170 |
| meld | InputD20-F1_linear | 0 | -0.2087 | -0.4215 | -2.0133 |
| meld | InputD20-F1_linear | 1 | +0.0118 | +0.4215 | +0.1201 |
| meld | InputD20-F1_linear | 42 | +0.0507 | +0.2682 | -0.1615 |

| 数据集 | 比较 | WF1正/平/负 | mean ΔWF1±SD (pp) | 三种子全正 |
|---|---|---|---:|---|
| iemocap | InputD20-F1_linear | 2/0/1 | +0.0862±0.1602 | False |
| meld | InputD20-F1_linear | 2/0/1 | -0.0487±0.1399 | False |

## iemocap 每个种子逐类 F1 (%)

| 设置 | seed | happiness | sadness | neutral | anger | excited | frustration |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 52.60 | 80.30 | 74.42 | 68.25 | 71.35 | 70.67 |
| F1_linear | 1 | 50.51 | 79.39 | 74.36 | 70.89 | 77.74 | 69.46 |
| F1_linear | 42 | 52.35 | 79.13 | 73.35 | 67.22 | 79.06 | 68.57 |
| InputD20 | 0 | 56.15 | 79.10 | 74.72 | 68.77 | 74.49 | 68.01 |
| InputD20 | 1 | 52.59 | 81.50 | 75.40 | 68.65 | 78.13 | 66.57 |
| InputD20 | 42 | 54.15 | 80.33 | 74.05 | 67.41 | 77.46 | 68.18 |

## iemocap 逐类 F1 mean±sample SD (%)

| 设置 | happiness | sadness | neutral | anger | excited | frustration |
|---|---:|---:|---:|---:|---:|---:|
| F1_linear | 51.82±1.14 | 79.61±0.62 | 74.04±0.60 | 68.79±1.90 | 76.05±4.12 | 69.57±1.05 |
| InputD20 | 54.30±1.78 | 80.31±1.20 | 74.72±0.68 | 68.28±0.75 | 76.69±1.94 | 67.59±0.88 |

## meld 每个种子逐类 F1 (%)

| 设置 | seed | neutral | surprise | fear | sadness | joy | disgust | anger |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 79.28 | 57.46 | 25.64 | 42.01 | 62.57 | 31.93 | 53.94 |
| F1_linear | 1 | 78.76 | 59.51 | 22.68 | 43.18 | 64.49 | 29.06 | 53.08 |
| F1_linear | 42 | 79.75 | 59.76 | 28.87 | 37.66 | 63.46 | 17.78 | 53.28 |
| InputD20 | 0 | 78.82 | 58.29 | 20.25 | 42.65 | 65.20 | 20.62 | 52.90 |
| InputD20 | 1 | 78.68 | 58.65 | 23.91 | 42.77 | 64.56 | 28.83 | 54.20 |
| InputD20 | 42 | 79.97 | 59.56 | 24.72 | 36.48 | 63.86 | 21.74 | 53.10 |

## meld 逐类 F1 mean±sample SD (%)

| 设置 | neutral | surprise | fear | sadness | joy | disgust | anger |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 79.26±0.49 | 58.91±1.26 | 25.73±3.09 | 40.95±2.91 | 63.51±0.96 | 26.26±7.48 | 53.43±0.45 |
| InputD20 | 79.16±0.71 | 58.83±0.65 | 22.96±2.38 | 40.63±3.60 | 64.54±0.67 | 23.73±4.45 | 53.40±0.70 |

PR：已有训练产物若含逐类Precision/Recall则原样保留；只有F1时不反推PR，另行使用纯推理记录，不在本collector中补算。全部失败、缺失、单种子反转均保留；小差值和三次同号不自动代表统计显著。

## 配对结果

6/6正式运行、450epochs及精确重载核验通过；冻结哈希、选轮、保存预测的全部指标和逐类F1独立复算通过。Input Dropout0.2没有双数据集三seed一致改善，不纳入后续正则/S槽主实验。Embedding仍等待用户选择编码方式。

iemocap ΔWF1(pp): 0:+0.2130, 1:-0.0938, 42:+0.1393; mean +0.0862

meld ΔWF1(pp): 0:-0.2087, 1:+0.0118, 42:+0.0507; mean -0.0487
