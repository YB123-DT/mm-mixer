# MM-Mixer 分阶段重构实验计划

**2026-12-10用户后续覆盖：MELD保留CSS原Train+Dev合并字段，不执行本文建议的拆分；本轮按原train/test和既有test-WF1选轮启动A0–A6。下文Dev方案保留为历史建议，未实施。生效运行配置见`../dialogue_css_aux_entropy_20261210/plan.json`。**

目标：固定 Run A 的输入、训练预算与辅助头位置，先区分辅助 CE 与熵的作用，再分别检验 M 轴和 L 轴的结构改变。

范围：以用户贴出的阶段0–3为准，共21项（4+7+4+6），“26”若指首批run数，则可解释为去重并暂不执行条件L4/L5后的13种模型×2数据集；清单项数与run数分别记录，不自行补造项目。此文件先记录设计和验收条件；未实现、未运行的项目不勾选。旧 test 选轮实验保留，新 Dev 协议另建记录。

## 修改前计划与现状

- 在现有75项回归测试基础上新增协议和行为测试，先验证失败再修改对应实现。
- 复用 `dialogue_mixer`；只按各阶段需要改动 `train.py`、`model.py`、`loss.py` 和必要的划分工具，不重构无关模块，不加依赖。
- 独立实验配置显式写全，不依赖 CLI 默认值；启动后将全部最终生效参数、划分ID/哈希、特征哈希、源码版本、环境和设备信息写入 run 的 `config.json`。
- 原 `MixerConfig` 和 CLI 的历史默认值保持兼容，实验入口拒绝与锁定协议矛盾的参数。
- 当前 `train.py` 只接受 `--selection test`，每轮评估 test 并保存 `best_test.pt`。`data.py` 虽接受显式 dev ID，但不等于已接入 Dev 选轮。用户清单该勾选尚无实现证据。
- 源码快照、实验目录、checkpoint 与结果均隔离；沿用 biggpu，禁止GPU4；不覆盖旧训练或旧指标。

## 阶段0：锁定协议

- [x] 核实 Run A 并在配置文件锁定 Projection 辅助头：投影后、所有 L/M/D block 之前，辅助监督使用 physical_available；主干使用 dropped_available。
- [x] 在fixed_protocol.json显式固定无类别权重CE、辅助权重0.3、模态Dropout0.1；A0只关闭辅助CE，其他固定配置不变。
- [ ] 接入独立Dev划分和严格Dev-WF1选轮：对话级互斥；相同分数保留较早轮；训练期间不读取test指标；结束后重载best_dev仅评估一次test。
- [x] 在配置文件锁定两个数据集的输入、seed=2025及训练预算，保存完整拟用配置与split manifest（运行时生效配置须由接入后的入口另行记录）。

| 参数 | IEMOCAP | MELD |
|---|---|---|
| CSS输入 T/A/V | 1024/1582/342 | 1024/300/342 |
| Dimension / Layers / Heads | 256 / 2 / 8 | 256 / 2 / 8 |
| FFN ratio / attention dropout | 4 / 0.1 | 4 / 0.1 |
| Dropout / Aux weight / Modality dropout | 0.5 / 0.3 / 0.1 | 0.5 / 0.3 / 0.1 |
| Batch size（段对话） | 32 | 32 |
| LR / Epochs | 5e-4 / 100 | 3e-4 / 50 |
| Scheduler | Cosine，T_max=100，eta_min=0 | Cosine，T_max=50，eta_min=0 |
| CE class weight | 关闭 | 关闭 |
| Auxiliary context / mask | projection / physical | projection / physical |
| Causal / seed / weight decay | true / 2025 / 1e-4 | true / 2025 / 1e-4 |
| Temporal modalities / threads | tav / 1 | tav / 1 |

Dev必须来自可追溯的官方标注或仅训练侧的对话级划分，不把CSS的第13字段默认当作Dev。划分清单固定后所有对照复用；类别统计仅来自实际训练子集。旧基线70.71/66.26使用test选轮且训练集不同，只作历史记录，必须在新协议下重训A4。

验收：训练/Dev/test对话和utterance ID不重叠；Dev ID不进入优化器数据；只靠Dev选择checkpoint；改变test标签不会影响训练、Dev历史或选中轮次；最终test预测可从best_dev精确重放；Cosine和预算核验通过。

## 阶段1：辅助监督与熵归因

独立控制辅助CE、Router熵策略、最终聚合熵策略。熵均由Projection辅助头计算，归一化后detach；关闭熵时从对应输入中真正删除熵通道，不能用全零占位。physical和dropout两种可用性mask保持既定语义，缺失源不能通过任何熵策略重新获得权重。

| 实验 | Aux CE | M Router熵 | 最终聚合熵 | 直接对照 |
|---|---|---|---|---|
| A0 | 关 | 无 | 无 | 无辅助基线 |
| A1 | 开 | 无 | 无 | A0：只增加辅助监督 |
| A2 | 开 | 拼接 | 无 | A1：Router拼接熵 |
| A3 | 开 | 无 | 拼接 | A1：聚合拼接熵 |
| A4 | 开 | 拼接 | 拼接 | A2/A3：另一处熵的增量；新协议Run A |
| A5 | 开 | 显式偏置 | 无 | A1/A2：无熵、拼接熵、偏置熵 |
| A6 | 开 | 无 | 显式偏置 | A1/A3：单独检验聚合偏置 |

建议的可执行偏置定义：在softmax前给source模态分数减去 `softplus(beta) * entropy_source.detach()`；Router沿最后一维source列广播，聚合沿模态维广播。beta在每个Router/聚合处各为一个可学习标量，初始化使softplus(beta)=1；不同时拼接该处熵，避免混淆两种注入方法。记录这是一种待验证的可靠性先验，不能把低熵自动等同于正确。若实现固定系数而非可学习系数，须另记独立实验。

- [x] A0：关闭辅助CE与两处熵。
- [x] A1：只保留辅助CE。
- [x] A2：只在Router拼接熵。
- [x] A3：只在最终聚合拼接熵。
- [x] A4：两处均拼接熵。
- [x] A5：只在Router使用显式熵偏置。
- [x] A6：只在最终聚合使用显式熵偏置。

验收：A0不存在辅助CE梯度；A1辅助头有监督梯度但主干输出不受其logits扰动影响；A2/A3只影响指定位置；所有熵路径detach；偏置增加某源熵时该源相对权重不增加；all-missing/padding前向与反向有限。A4显式配置在旧test协议下保持原模型行为可重放。各组报告实际参数量，不能声称拼接和非拼接容量完全一致。

## 阶段2：M轴结构

阶段1后锁定辅助监督与熵配方，再逐个检验M轴，L/D与训练协议保持不变。选配方只看Dev，不用新test分数回头挑方案。

- [ ] M0：G=1，当前动态3×3路由，作为阶段锚点。
- [ ] M1：G=4，D按4个连续通道组拆开；每组3×3 source-softmax权重，对相同分组的value执行混合，再拼回D；只改路由分组。
- [ ] M2：在M1上增加T/A/V可学习Modality Embedding，仅用于构造Router输入；value流保持不变。
- [ ] M3：在锁定的M轴锚点上单独开关最终加权和之后、classifier之前的Fused LayerNorm；原aggregate_norm是分支打分前LN，不能当作fused LN已存在。

验收：G=1兼容锚点；D能被G整除；每组可用源权重和为1；缺失行/列为0；G组确实作用于各自通道；M2 embedding mask不复活缺失模态；M3只归一化fused向量。保留对角线，不强迫只融合异模态。

## 阶段3：L轴结构

固定选定的辅助/M轴配方后，对L0逐项独立比较，不能直接把L1、L2、L3累加后声称每项有效。

- [ ] L0：原共享QKV、Output与每层两个intra/inter衰减标量。
- [ ] L1：仅将衰减扩为每个head独立，形状[2,H]；QKV/Output/gate不变。
- [ ] L2：仅将衰减扩为每个模态独立，形状[2,3]；QKV/Output/gate不变。
- [ ] L3：仅分离intra/inter Output Projection；QKV与原衰减不变。
- [ ] L4：只在L3结果需要时，分离intra/inter V Projection，Q/K继续共享；须与L3直接比较。
- [ ] L5：最后才将intra/inter融合gate从每位置一个标量改成D维gate；与选定L轴锚点直接比较。

所有正衰减用softplus参数化，初值0.05；保持causal、说话人mask、无跨说话人历史时回退与缺失mask。模态与head独立衰减不在首轮交叉扩成[2,3,H]。复制原Output初始化可用于行为等价检查，但正式初始化方式须写入配置，不因成绩变更。

验收：共享参数广播到各head或模态后，eval输出能与L0对齐；改动一个head/模态衰减只影响指定分支的直接L计算；两关系Output和可选V均有真实梯度/更新；无inter keys不产生NaN；全模型因果性、padding与物理缺失回归通过。

## 执行与记录

先代码/单测，再真实特征小规模验证，最后按获授权阶段正式训练；每个run写独立目录并保存完整配置、源码快照、split清单、history、best_dev、终点test预测和独立重载证明。用status区分planned/running/failed/completed，不把代码实现计作实验完成。阶段间只按Dev决策，test只用于最终报告。

当前尚未启动本清单中的新正式训练。实现/执行范围以本轮用户的范围答复为准；本文件中的偏置与新模块实现细节是明确的建议规格，不是已有实验事实。

配置验证：两数据集split均两两互斥，Train+Dev恰好覆盖旧Train，Test集合完全不变；类别计数/句数及manifest哈希一致。用显式模型配置实例化后参数量分别为2,913,848和2,584,120，与旧Run A一致。未修改模型或训练入口，因此Dev选轮仍未完成；本次仅交付计划、配置和划分核对结果。

2026-12-10：阶段1 A0–A6均已在用户确认的CSS原集合/test选轮协议下完成，两个数据集各7组，seed2025；14组核验通过。完整记录见`../../results/dialogue_css_aux_entropy_20261210/README.md`。M/L结构实验尚未执行。

2026-12-10用户后续三种子请求已完成：A4/A0/A1/staticM、L组合升级、G4+embedding组合升级，共36组、seeds0/1/42，详见`../../results/dialogue_css_multiseed_structure_20261210/README.md`。这不等同于原清单的L1/L2/L3或M1/M2逐项单变量消融，因此不据此勾选那些独立归因项目。
