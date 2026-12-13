# O2 三种子概率平均

固定使用原始 O2 种子 0、1、42 的测试集 WF1 峰值检查点。逐句先做 softmax，三个概率向量等权平均后取最大类。没有训练或搜索融合权重。复核代码与特征哈希、类别顺序、对话顺序、标签及全部单模型预测。测试集选轮存在偏差，仅作探索。集成需要三份模型前向，不能计作单模型收益。

| 数据集 | 单模型 WF1 均值 | 集成 WF1 | 差值 |
|---|---:|---:|---:|
| IEMOCAP | 71.84 | 72.82 | +0.98 |
| MELD | 66.35 | 66.09 | −0.27 |

差值由未舍入数值计算。见 [逐种子数据](wf1.json) 和 [原始配置](../dialogue_css_block_order_20261211/runs)。

从仓库根目录使用 biggpu 上的原始实验环境复核。

```bash
ssh biggpu 'cd /data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211 && CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python -' < experiments/o2_ensemble.py
```
