# 对话级 MM-Mixer

一套代码支持IEMOCAP和MELD，直接读CSS pickle，不重新提取特征。

| 数据集 | T/A/V维度 | 说话人数 | 类别数 |
|---|---|---:|---:|
| IEMOCAP | 1024 / 1582 / 342 | 2 | 6 |
| MELD | 1024 / 300 / 342 | 9 | 7 |

## 流程

1. `data.py`：整段对话、有效句mask、说话人one-hot；padding标签为−100。
2. `model.py`：各模态LN→Linear→GELU→Dropout，再用原始向量的非零mask置零缺失项。
3. 交替Block：L→M→D、M→L→D。L轴为带正距离衰减的同／跨说话人注意力；M轴按话语生成3×3路由，缺失源列及目标行均为零；D轴为Pre-LN FFN。
4. 辅助头在交互前的投影表示上计算一次logits；归一化熵detach后供所有M轴及最终聚合使用。这样无循环计算，辅助监督仍针对各自模态。
5. 动态加权聚合→单个Linear分类头。`loss.py`统一使用主CE＋λ_aux×逐句可用模态平均CE，缺失项跳过。

默认D=256、2层、8头、FFN=4D、Dropout=0.4、注意力Dropout=0.1、λ_aux=0.3。10%的合格话语随机删除一个可用模态，保留最后一个；评测时关闭。每次残差更新后重施缺失／padding mask。没有跨说话人key时该分支输出为零；全部模态缺失时辅助loss为零，主分类器仍可输出先验。

## 接口

```python
from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss

model = DialogueMMMixer(MixerConfig(dataset="meld", causal=True))
# batch: t/a/v [B,L,d_m], umask [B,L], qmask [B,L,N], labels [B,L]
output = model(batch)
loss = dialogue_loss(output, batch["labels"], auxiliary_weight=0.3)["loss"]
```

## 命令（未启动训练）

只检查数据结构，不训练：

```bash
python -m dialogue_mixer inspect --dataset iemocap --pickle /path/iemocap_multimodal_features.pkl
```

以后启动训练使用下面入口；两个数据集只换`--dataset`及`--pickle`：

```bash
CUDA_VISIBLE_DEVICES=GPU-健康卡UUID python -m dialogue_mixer train \
  --dataset meld --pickle /path/meld_multimodal_features.pkl \
  --device cuda:0 --server biggpu --output /path/new_run --causal --selection test
```

`--layers 3`使用三层，`--ffn-ratio 2`缩小FFN，`--no-causal`开启双向。默认IEMOCAP训练100轮、MELD 50轮，可用`--epochs`覆盖。直接沿用pickle字段10/11的train/test；若需要官方细分，使用`--train-ids`和`--test-ids`传入JSON ID列表，不猜测第13字段是dev。

按要求以**test WF1严格提高**保存`best_test.pt`，相同分数保留首次；输出配置、源码／输入哈希、各轮指标、最佳预测和完成状态。该规则记录为`strict_peak_test_wf1`。新运行要求空输出目录；当前入口不提供自动续训。

## 已做检查

仅做CPU合成数据检查：两数据集形状、缺失与padding、空注意力行、因果性、辅助loss、熵detach、模态dropout、参数梯度及更新、严格test选轮。未启动真实数据训练，未产生新实验分数。

```bash
python -m unittest discover -s tests -p 'test_dialogue_mixer*.py' -v
```
