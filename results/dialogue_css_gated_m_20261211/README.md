# F1-linear：18参数门控Signed M对照

6组新训练：两个数据集各seed0/1/42；另列6条冻结的历史F1-linear参考。仅在原Static Signed M更新上乘以2sigmoid(W_gate X)，X为原pre-LN并屏蔽缺失模态的表示。每block新增9个零初始化标量，两层共18个；不新增Linear_g，不叠加其他机制。

原CSS、BS32段对话、D256/2层/8头、dropout0.5/attndrop0.1/moddrop0.1、AdamW1e-4、Cosine；IEM lr5e-4/100轮，MELD lr3e-4/50轮。无Aux/Entropy/Z-score/类别权重/R-Drop，L和FFN/Concat Linear保持不变。MELD仍合并Train+Dev，沿用用户指定strict peak Test WF1选轮。

## 每个种子

| 数据集 | 设置 | seed | 来源/状态 | 最佳轮 | WF1 (%) | ACC (%) | Macro F1 (%) | 参数量 |
|---|---|---:|---|---:|---:|---:|---:|---:|
| iemocap | F1_linear | 0 | historical reference | 15 | 71.28 | 71.29 | 69.60 | 2,608,258 |
| meld | F1_linear | 0 | historical reference | 10 | 65.77 | 66.28 | 50.40 | 2,278,271 |
| iemocap | F1_linear | 1 | historical reference | 17 | 72.11 | 72.03 | 70.39 | 2,608,258 |
| meld | F1_linear | 1 | historical reference | 6 | 65.89 | 65.94 | 50.11 | 2,278,271 |
| iemocap | F1_linear | 42 | historical reference | 14 | 71.65 | 71.47 | 69.95 | 2,608,258 |
| meld | F1_linear | 42 | historical reference | 2 | 65.65 | 66.55 | 48.65 | 2,278,271 |
| iemocap | GatedM | 0 | completed | 15 | 71.28 | 71.29 | 69.60 | 2,608,276 |
| meld | GatedM | 0 | completed | 10 | 65.81 | 66.32 | 50.43 | 2,278,289 |
| iemocap | GatedM | 1 | completed | 17 | 72.11 | 72.03 | 70.39 | 2,608,276 |
| meld | GatedM | 1 | completed | 6 | 65.89 | 65.94 | 50.10 | 2,278,289 |
| iemocap | GatedM | 42 | completed | 14 | 71.65 | 71.47 | 69.95 | 2,608,276 |
| meld | GatedM | 42 | completed | 2 | 65.65 | 66.55 | 48.65 | 2,278,289 |

## 完整三种子 mean±sample SD

| 数据集 | 设置 | 完成 | WF1 (%) | ACC (%) | Macro F1 (%) |
|---|---|---:|---:|---:|---:|
| iemocap | F1_linear | 3/3 | 71.68±0.42 | 71.60±0.38 | 69.98±0.40 |
| iemocap | GatedM | 3/3 | 71.68±0.42 | 71.60±0.38 | 69.98±0.40 |
| meld | F1_linear | 3/3 | 65.77±0.12 | 66.26±0.31 | 49.72±0.94 |
| meld | GatedM | 3/3 | 65.78±0.13 | 66.27±0.31 | 49.73±0.95 |

SD使用ddof=1；不足三个已核验种子不计算mean±SD。

## 同种子配对

| 数据集 | 比较 | seed | ΔWF1 (pp) | ΔACC (pp) | ΔMacro F1 (pp) |
|---|---|---:|---:|---:|---:|
| iemocap | GatedM-F1_linear | 0 | +0.0000 | +0.0000 | +0.0000 |
| iemocap | GatedM-F1_linear | 1 | +0.0000 | +0.0000 | +0.0000 |
| iemocap | GatedM-F1_linear | 42 | +0.0000 | +0.0000 | +0.0000 |
| meld | GatedM-F1_linear | 0 | +0.0322 | +0.0383 | +0.0244 |
| meld | GatedM-F1_linear | 1 | +0.0023 | +0.0000 | -0.0075 |
| meld | GatedM-F1_linear | 42 | +0.0000 | +0.0000 | +0.0000 |

| 数据集 | 比较 | WF1正/平/负 | mean ΔWF1±SD (pp) | 三种子全正 |
|---|---|---|---:|---|
| iemocap | GatedM-F1_linear | 0/3/0 | +0.0000±0.0000 | False |
| meld | GatedM-F1_linear | 2/1/0 | +0.0115±0.0180 | False |

## iemocap 每个种子逐类 F1 (%)

| 设置 | seed | happiness | sadness | neutral | anger | excited | frustration |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 52.60 | 80.30 | 74.42 | 68.25 | 71.35 | 70.67 |
| F1_linear | 1 | 50.51 | 79.39 | 74.36 | 70.89 | 77.74 | 69.46 |
| F1_linear | 42 | 52.35 | 79.13 | 73.35 | 67.22 | 79.06 | 68.57 |
| GatedM | 0 | 52.60 | 80.30 | 74.42 | 68.25 | 71.35 | 70.67 |
| GatedM | 1 | 50.51 | 79.39 | 74.36 | 70.89 | 77.74 | 69.46 |
| GatedM | 42 | 52.35 | 79.13 | 73.35 | 67.22 | 79.06 | 68.57 |

## iemocap 逐类 F1 mean±sample SD (%)

| 设置 | happiness | sadness | neutral | anger | excited | frustration |
|---|---:|---:|---:|---:|---:|---:|
| F1_linear | 51.82±1.14 | 79.61±0.62 | 74.04±0.60 | 68.79±1.90 | 76.05±4.12 | 69.57±1.05 |
| GatedM | 51.82±1.14 | 79.61±0.62 | 74.04±0.60 | 68.79±1.90 | 76.05±4.12 | 69.57±1.05 |

## meld 每个种子逐类 F1 (%)

| 设置 | seed | neutral | surprise | fear | sadness | joy | disgust | anger |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 79.28 | 57.46 | 25.64 | 42.01 | 62.57 | 31.93 | 53.94 |
| F1_linear | 1 | 78.76 | 59.51 | 22.68 | 43.18 | 64.49 | 29.06 | 53.08 |
| F1_linear | 42 | 79.75 | 59.76 | 28.87 | 37.66 | 63.46 | 17.78 | 53.28 |
| GatedM | 0 | 79.32 | 57.46 | 25.64 | 42.14 | 62.57 | 31.93 | 53.94 |
| GatedM | 1 | 78.80 | 59.51 | 22.68 | 43.18 | 64.41 | 29.06 | 53.08 |
| GatedM | 42 | 79.75 | 59.76 | 28.87 | 37.66 | 63.46 | 17.78 | 53.28 |

## meld 逐类 F1 mean±sample SD (%)

| 设置 | neutral | surprise | fear | sadness | joy | disgust | anger |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 79.26±0.49 | 58.91±1.26 | 25.73±3.09 | 40.95±2.91 | 63.51±0.96 | 26.26±7.48 | 53.43±0.45 |
| GatedM | 79.29±0.48 | 58.91±1.26 | 25.73±3.09 | 40.99±2.93 | 63.48±0.92 | 26.26±7.48 | 53.43±0.45 |

PR：已有训练产物若含逐类Precision/Recall则原样保留；只有F1时不反推PR，另行使用纯推理记录，不在本collector中补算。全部失败、缺失、单种子反转均保留；小差值和三次同号不自动代表统计显著。

## 结果解释

6/6正式训练完成，共450epochs，全部精确重载核验通过。冻结源文件、6个独立checkpoint哈希、首次最高WF1轮次、保存预测的WF1/ACC/Macro和逐类F1均独立核对通过。旧6条F1-linear参考不重新选取。

IEMOCAP seed0/1/42的WF1分别为71.279807/72.113629/71.647695，逐种子与原F1-linear完全相同。MELD分别65.807080/65.893823/65.647306，配对变化为+0.032219/+0.002272/0.000000pp，平均仅+0.011497pp。

两数据集、三种子、两层共12个gate矩阵均已从零更新，范数约0.00986–0.02056，见final_audit.json；因此不是门控参数未参与训练。仅凭矩阵范数不能推断激活幅度或因果贡献。当前固定配置下这个18参数聚合更新门控没有明显性能收益，不并入主模型；不外推所有门控方案都无效。本轮不自动扩充Linearg、门控温度或组合其他模块。
