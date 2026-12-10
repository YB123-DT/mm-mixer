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
4. 辅助头接第1层单模态L轴之后、首次M轴之前；归一化熵detach后供所有M轴及最终聚合使用。辅助头可以使用本模态的对话上下文，无循环计算。
5. `physical_available`给辅助分支，`dropped_available`给主分支。物理存在但被随机drop的模态仍接受辅助监督。两分支共享首层L参数，mask不同时分别计算；评测时复用一次L轴结果。
6. 动态加权聚合→单个Linear分类头。`loss.py`使用主CE＋λ_aux×逐句物理可用模态平均CE，物理缺失项跳过。

默认D=256、2层、8头、FFN=4D、Dropout=0.4、注意力Dropout=0.1、λ_aux=0.3。10%的合格话语随机删除一个可用模态，保留最后一个；评测时关闭。每次残差更新后重施缺失／padding mask。没有跨说话人key时该分支输出为零；全部模态缺失时辅助loss为零，主分类器仍可输出先验。

两个数据集默认开启`--class-weight`，仅用实际训练split计算`w_c=N/(C*n_c)`；主／辅助CE使用同一组权重及目标权重总和归一化，权重和训练类别计数写入配置。`--no-class-weight`可关闭。初版`976ed7e`未启用类别权重，辅助头位置和drop mask也不同，旧结果与当前版本分开记录。

文本仍读取CSS pickle的`o[3]`，与CSS官方dataloader一致；`o[4:7]`不参与平均。CSS官方训练代码在MELD分支未传类别权重，IEMOCAP分支传固定逆频率权重；当前双数据集统一加权是本项目选择。

## 接口

```python
from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss

model = DialogueMMMixer(MixerConfig(dataset="meld", causal=True))
# batch: t/a/v [B,L,d_m], umask [B,L], qmask [B,L,N], labels [B,L]
output = model(batch)
# training_class_weights由训练split标签计算；CLI会自动计算并记录。
loss = dialogue_loss(output, batch["labels"], auxiliary_weight=0.3,
                     class_weights=training_class_weights)["loss"]
```

## 命令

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

`--layers`支持2、3、4层（默认2层），各层继续交替使用L→M→D和M→L→D顺序。`--ffn-ratio 2`缩小FFN，`--no-causal`开启双向。默认IEMOCAP训练100轮、MELD 50轮，可用`--epochs`覆盖。直接沿用pickle字段10/11的train/test；若需要官方细分，使用`--train-ids`和`--test-ids`传入JSON ID列表，不猜测第13字段是dev。

`--lr-scheduler cosine`开启逐epoch的`CosineAnnealingLR`，`T_max`为该次训练总轮数，`eta_min=0`；默认`none`保持原恒定学习率。第1轮使用给定LR，每轮训练及评测结束后推进调度器。曲线记录本轮实际`learning_rate`与下一轮`next_learning_rate`，最佳checkpoint同时保存已推进到该轮结束的optimizer和scheduler状态；当前入口仍不支持自动续训。

控制变量实验用`--no-class-weight`关闭类别权重。`--no-separate-auxiliary-mask --auxiliary-context projection`恢复首版的辅助分支行为；只开启`--separate-auxiliary-mask`为Run A，再改`--auxiliary-context first_l`为Run B。默认保留修改版的physical辅助mask及first-L辅助头；路由一直允许对角线。

Run A的四项独立消融分别使用`--no-temporal-axis`（全部L轴替为无参数mask恒等映射）、`--no-speaker-decoupling`（保留单路对话注意力及单个距离衰减，不使用说话人关系）、`--no-dynamic-modality`（每个block以共享的无bias `Linear(3,3)`替代动态router，保留LN、D维value映射及残差）和`--no-auxiliary-entropy`（删除辅助头、辅助损失及router/最终聚合中的熵输入，保留可用性mask）。静态M轴权重可正可负，不经过softmax，返回的`routes`因此不保证行和为1；缺失模态的行和列仍置零。无辅助闭环时`aux_logits`、`auxiliary_hidden`和两种uncertainty均返回`None`，loss只计算主CE。四个开关默认均开启，既有完整模型行为保持不变。

分模态L轴消融使用`--temporal-modalities av`（L-T）、`tv`（L-A）或`ta`（L-V），默认`tav`。各层仅将指定模态的整个L轴残差更新置零，包括当前句自身的变换；该模态在L轴输出处保留输入及可用性mask，原始特征、M/D轴和辅助监督仍保留。Run A的`projection`辅助头输入不变；`first_l`辅助头则接收相应消融后的L轴输出。三个模态仍共享QKV、距离衰减和门控参数，参数量不变；训练时先计算所有模态的更新及dropout再屏蔽，保持随机数消耗一致。`--no-temporal-axis`仍优先关闭全部L轴。此对照检验各模态L轴更新的贡献，不能单凭结果断言共享时间参数不合适。

按要求以**test WF1严格提高**保存`best_test.pt`，相同分数保留首次；输出配置、源码／输入哈希、各轮指标、最佳预测和完成状态。该规则记录为`strict_peak_test_wf1`。新运行要求空输出目录；当前入口不提供自动续训。

## 已做检查

CPU合成检查覆盖两数据集形状、缺失与padding、空注意力行、因果性、辅助loss、熵detach、模态dropout、参数梯度及更新、严格test选轮。已完成的真实数据训练见`results/dialogue_css_20261209`及各实验目录中的运行记录；具体分数必须对应其冻结代码与配置。

```bash
python -m unittest discover -s tests -p 'test_dialogue_mixer*.py' -v
```
