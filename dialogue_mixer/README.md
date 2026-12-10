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

## 辅助监督与熵的独立对照

`--auxiliary-supervision`／`--no-auxiliary-supervision`独立控制辅助CE，`--router-entropy`和`--fusion-entropy`分别选择`none`、`concat`或`bias`。三个新参数默认均为`None`，逐项沿用旧`--auxiliary-entropy`的含义；不改变历史默认值。新实验显式写全三项，`config.json`及checkpoint中的`effective_auxiliary_policy`记录解析后的监督开关和两处熵策略。辅助头位置继续由`--auxiliary-context projection`固定，physical mask与主干dropout mask保持分开。

| 实验 | 辅助CE参数 | Router熵 | 最终聚合熵 |
|---|---|---|---|
| A0 | `--no-auxiliary-supervision` | `none` | `none` |
| A1 | `--auxiliary-supervision` | `none` | `none` |
| A2 | `--auxiliary-supervision` | `concat` | `none` |
| A3 | `--auxiliary-supervision` | `none` | `concat` |
| A4（Run A） | `--auxiliary-supervision` | `concat` | `concat` |
| A5 | `--auxiliary-supervision` | `bias` | `none` |
| A6 | `--auxiliary-supervision` | `none` | `bias` |

例如A2在显式固定Run A配置后追加：

```bash
--auxiliary-supervision --router-entropy concat --fusion-entropy none
```

`bias`在softmax之前减去非负可学习系数乘以detach后的**源模态**熵；每个Router各一个系数，最终聚合另一个，初始有效系数均为1。此位置不再拼接熵。缺失模态mask和Router对角线保留；A0仅计算主CE，A1保留辅助监督但不将熵输入融合路径。不同输入维度会改变实际参数量，不能视为严格容量匹配。

显式A0保留不参与前向或损失的辅助头参数，使A0/A1具有相同的主干初始化与随机数消耗；这些闲置参数无梯度。参数统计按实际模型报告，不能将其解释为A0仍有辅助监督。

本轮A0–A6遵循用户确认的CSS输入划分方式：原训练字段全部用于训练，MELD保持Train＋Dev合并的1152段对话／11098句，Test为280段／2610句，不拆Dev；IEMOCAP沿用原120段训练和31段测试对话。CSS脚本使用`valid=0.0`及test选轮，本项目继续采用既定的精确test WF1严格提高、并列保留首次规则。两个数据集均显式关闭类别权重，沿用Run A的CE＋辅助CE，不替换为CSS的PGM优化。新队列显式锁定dropout0.5、batch32、projection辅助头、Cosine及其余Run A参数，避免误用CLI历史默认值。

## 独立L轴与M轴升级

三个结构参数默认是`--no-temporal-upgrade --route-groups 1 --modality-embedding none`，继续使用原Run A结构。`config.json`及checkpoint中的`effective_structure_policy`明确记录这三项，不依赖命令默认值判断实验版本。

L轴升级使用`--temporal-upgrade`：每个block的`raw_decay`从两个共享标量扩为`[3,2,heads]`，分别对应模态、intra/inter关系和attention head；通过softplus保持衰减为正。每组head的初始有效衰减按对数尺度从0.005到0.5排列，几何中心为原来的0.05。8头时是**每个block 48个衰减标量**，两层共96个；这不是整个升级的总参数量。原Output分为`output_intra`和`output_inter`，后者从前者克隆初值，两者独立训练；每个block因此另增`D²`参数。QKV、标量gate、causal与说话人mask及无跨说话人历史的回退规则保持原设计。

M轴升级使用`--route-groups 4`：Router保持共享的D维隐藏层，输出从9维扩为36维，每个组产生独立的3×3 source-softmax路由；D=256拆为4个连续64维value子空间，各组路由只混合对应子空间，再拼接回D。G=1的路由形状仍是`[B,L,3,3]`，G=4为`[B,L,4,3,3]`，最外层`routes`还包含block维。

`--modality-embedding router`只建立**一份跨所有block共享**的零初始化`modality_embed[1,1,3,D]`，D=256时为768参数。它仅加入各层Router的归一化输入并重新应用可用性mask，不改变value流和Projection辅助头。`--modality-embedding input`则将同一份embedding加在统一投影后的H0上，进入辅助头及整个主干；两种位置必须分开记录，不能混作同一实验。缺失模态的物理判定仍基于原始特征，embedding不能复活缺失或被drop的模态。

三种子验收先固定`[0,1,42]`，分别运行A4、A0、A1与原静态M；随后L-only只开启`--temporal-upgrade`，M-only只开启4组路由与选定embedding位置，各自对照A4，不直接叠加L和M升级。沿用Run A的Projection辅助头、CSS原train/test集合（MELD Train＋Dev合并）、无类别权重CE及固定训练预算/test选轮方式。实际各种子结果与均值均需报告；参数增多或单种子提高不能替代三种子验收。

## Clean条件下的L/M对照

`--modality-mixing`显式选择`dynamic`、`static`、`none`或`tiny`，默认`None`时继续沿用旧`--dynamic-modality`开关；不会修改历史默认结构。新的`effective_modality_mixing`字段在`config.json`及checkpoint中记录实际选择，原`effective_structure_policy`三项保持原样。

| 编号 | L轴 | M轴 | 上下文 |
|---|---|---|---|
| C0 Clean Base | 原始L | `static`，有符号静态矩阵 | 仅历史 |
| C1 Clean Full | L升级 | `static` | 仅历史 |
| C2 w/o M | L升级 | `none`，跳过中间M更新 | 仅历史 |
| C3 Tiny Dynamic M | L升级 | `tiny`，有符号动态残差 | 仅历史 |
| C4 Bidirectional | L升级 | `static` | 双向 |

五组均显式设置`--no-auxiliary-entropy --no-auxiliary-supervision --router-entropy none --fusion-entropy none`，不建立辅助头、不计算熵，只使用主CE。C2仍保留原最终模态加权聚合和分类器，因此仍进行多模态融合。C4仅将C1的`--causal`改为`--no-causal`；双向与仅历史分开报告。

C3在每个block独立保留原Static M的LayerNorm、静态有符号矩阵、Value Projection、Dropout和残差；只增加`9→32→9`、GELU激活的TinyNet。输入依次为当前M输入表示的三个RMS范数、TA/TV/AV三个余弦相似度、三个主分支可用性标记；RMS和相似度在M轴LayerNorm之前计算。TinyNet不接收Entropy，不使用Softmax，路由为`W_static + 0.1*tanh(TinyNet(p))`，缺失模态的行、列继续置零，正负权重与对角项均保留。

TinyNet末层权重和bias零初始化，每block617个参数，两层独立共1234个。额外初始化通过隔离CPU随机数状态进行，保持C1/C3主干初值及随机数消耗一致；初始化时C3与Static M的前向严格等价。由于末层为零，第一步时前层梯度为零是预期行为；应在末层更新后检查前层获得梯度并更新。它是参数较少、约束明确的候选路由，是否有效由三种子结果判断，不预先称为抗过拟合。

五组均运行seeds`[0,1,42]`，两个数据集共30组。沿用固定Run A训练预算与原CSS字段10/11划分，MELD的Train＋Dev保持合并，继续使用既定test WF1选轮。C1−C0检验Clean条件下L升级，C1−C2检验中间Static M的增量，C3−C1检验Tiny动态残差，C4−C1检验未来上下文增量；原L、D和最终聚合除指定变化外保持一致。

## 最终融合、Signed分组与分模态L

新实验以Clean C1为参照，显式关闭辅助头与Entropy，保持原CSS数据集合与训练预算。`--fusion-mode`选择`weighted_sum`（默认）、`concat`或`weighted_concat`，`--classifier-head`选择`linear`（默认）或`mlp`；`effective_fusion_policy`记录实际组合。

| 设置 | 融合 | 分类头 |
|---|---|---|
| F0 | `weighted_sum`，256维 | `linear`，256→C，原路径 |
| F1 | `concat`，768维 | `mlp`，LayerNorm→768→256→GELU→Dropout(0.5)→C |
| F2 | `weighted_concat`，768维 | 与F1相同MLP |
| F1-linear | `concat`，768维 | `linear`，768→C |

拼接先按主分支可用性屏蔽各模态，再在分类头LayerNorm后重新屏蔽缺失模态对应的D维区块，避免affine bias恢复缺失块。F1/F1-linear不计算无用的聚合权重；F2保留原聚合权重并加权后拼接。F0保留旧分类器结构、参数初始化及计算路径；这些头的容量不同，不能把所有差异单独归因为压缩。

`--static-groups 1|16|256`只用于`static` Signed M；每组控制连续D/G维的Value通道，保留符号、Value Projection、残差与缺失行列mask，不用Softmax。将原3×3矩阵复制到所有组初始化；D=256、两block时，G16和G256分别比G1增加270和4590个路由参数。`effective_static_groups`记录配置，分组权重是否分化须根据实际诊断判断，不能仅凭参数更少宣称不会过拟合。

`--temporal-sharing shared|qkv|gate|output|full`控制L升级后的模态参数共享；默认`shared`不变。后三种分别只分离三模态的QKV、Gate、两路Output，`full`同时分离QKV、Gate、Output与LayerNorm；当前每模态/关系/head的多尺度衰减继续保留。独立层从共享初值复制，先检查初始化一致性后再训练。D轴FFN保持共享，未与L独立化同时更改。`effective_temporal_sharing`记录实际策略。

## 训练侧逐维Z-score

先用明确的训练侧对话拟合并锁定统计JSON，再传入`--normalization-stats /path/statistics.json --normalization-modalities a|v|av|tav`。空字符串默认不做标准化；分别对应Z1仅音频、Z2仅视觉、Z3音频视觉、Z4全部三模态。统计量不在训练入口拟合，也不使用Test；拟合ID可以是实际训练集合的显式子集，避免将官方Dev误用于统计。MELD训练仍使用既定Train＋Dev合并集合，统计范围另在文件中明确记录。

对每种模态仅用原始真实存在的向量统计逐维mean和总体std；原始全零缺失向量不参与。首先从原始特征生成`physical_available`，再对选中模态做`(x-mean)/max(std,epsilon)`，缺失向量重新置零。原始存在但标准化后恰好全零的向量仍保留其存在标记，不通过标准化后的范数重新推断缺失。Projection原有LayerNorm继续保留。

`config.json`及checkpoint的`normalization`记录统计文件路径/SHA256、原特征SHA256、选中模态、拟合对话ID及哈希、有效样本数、epsilon和缺失阈值；不重复存储全部mean/std数组。入口校验统计特征哈希、拟合ID属于实际Train且不含Test、缺失阈值一致；无标准化时该字段为`None`。独立重载评测必须使用同一文件与模态设置，不能用原始Test特征替代标准化后的输入。

## 已做检查

CPU合成检查覆盖两数据集形状、缺失与padding、空注意力行、因果性、辅助loss、熵detach、模态dropout、参数梯度及更新、严格test选轮。已完成的真实数据训练见`results/dialogue_css_20261209`及各实验目录中的运行记录；具体分数必须对应其冻结代码与配置。

```bash
python -m unittest discover -s tests -p 'test_dialogue_mixer*.py' -v
```
