# Fusion / Signed M / Modality-specific L / Z-score 实验计划

## 修改前边界

以已完成Clean C1为统一基线：L Upgrade、Static Signed M、无辅助头/辅助CE/Entropy、因果上下文、保留最终聚合。先用既有155项测试保护原行为，新增失败测试后实现。模块文件、标准化适配器、CLI、队列、独立验证分别负责，不加依赖、不改论文或其他项目。D轴FFN不在本轮修改。

三个种子固定[0,1,42]。全部原CSS字段10/11划分不变，MELD Train+Dev仍合并训练；IEMOCAP120段/5810句训练、31段/1623句测试，MELD1152段/11098句训练、280段/2610句测试。沿用D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、modality dropout0.1、AdamW weight decay1e-4、无类别权重CE，IEMOCAP lr5e-4/100轮、MELD lr3e-4/50轮，Cosine。沿用精确test-WF1严格提高选轮、同分保留首次。

## 预定矩阵与优先级

同一F0跨方向共用，不复制成不同编号后重复统计。为核验新代码的默认兼容性，F0在三个种子上重新训练并与旧Clean C1核对。每组均2数据集×3种子，14种配置共84组。

| 配置 | 相对F0的唯一改动 |
|---|---|
| F0 | 无，原weighted sum + 256→C |
| F1 | concat + 768→256→C MLP |
| F2 | weighted concat + 768→256→C MLP |
| F1_linear | concat + 768→C linear |
| Z1 | 只对Audio做train-fit Z-score |
| Z2 | 只对Visual做train-fit Z-score |
| Z3 | Audio+Visual Z-score |
| Z4 | Text+Audio+Visual Z-score |
| M16 | Signed Static M每层16组独立矩阵 |
| M256 | Signed Static M每层256组独立矩阵 |
| L_qkv | 只将QKV改为三模态独立 |
| L_gate | 只将intra/inter融合Gate改为三模态独立 |
| L_output | 只将两路关系Output改为三模态独立 |
| L_full | QKV、两路Output、Gate及Norm三模态独立 |

阶段1优先完成F0/F1/F2/F1_linear与Z1–Z4（48组）。核验全部完成后阶段2启动M16/M256（12组），再阶段3启动L四组（24组）。只按完成与核验放行，不按分数正负筛选；失败保留并阻止依赖阶段，避免将失败当作低分丢弃。当前未增加F0-MLP，也不同时改变L与D。

## Test1：融合

F0保留原聚合打分、加权求和与256→C分类器，作为旧行为控制。F1/F1_linear不建立或计算无用的聚合权重；F2继续使用F0打分得到权重，再逐模态乘权重后拼接。所有拼接先按dropped availability置零缺失块。MLP先LayerNorm768，然后再次按mask清零对应256维块，再Linear768→256→GELU→Dropout0.5→Linear256→C。F1_linear仅Linear768→C，不暗加LN或MLP。

记录每组实际参数量。F1/F2与F0头深度及容量不同，不能将全部分数差归为压缩信息丢失；F1_linear是用户指定的简单头对照。是否存在信息干涉仍是待验证结构假设。

## Test2：Signed Static M分组

G1保持原Linear(3,3)路径。G16/G256先按旧顺序初始化一份3×3矩阵，复制到全部组，不消耗额外随机数；随后每组参数独立。Value Projection后按连续通道分组，每组3×3有符号矩阵混合同组的三个模态，保留残差、Dropout、缺失行列mask，不使用Softmax。

两层G16相对G1增加270参数，G256增加4590。G>1额外保存一份9值的非训练initial_mixer_weight缓冲区，计算W_init@V+(W_g−W_init)@V_g，数学上仍为W_g@V_g；初始增量为零，沿用原GEMM后加零，已核验整个模型输出、RNG和公共梯度与G1逐位相同，组参数独立获得梯度。记录每层/每组Frobenius范数、矩阵相似度、相对初始化的更新量，以及完整Test集eval状态下每组输出更新的RMS贡献。只做描述，不预设分组有效或无过拟合风险。

## Test3：分模态L

当前[3,2,8]多尺度衰减和intra/inter独立Output保留。只分QKV、只分Gate、只分两路Output，另比较完整独立版（加入Norm独立）。从共享参数deepcopy三份初始化，不消耗额外主RNG；每份storage独立。参数量运行时重新统计，完整独立L预计IEMOCAP3.954694M，MELD3.624195M；FFN仍共享。

分模态线性调用可能改变浮点GEMM形状，函数等价按紧公差核验并记录差异，不将理论等价虚写为bitwise相同。正式比较保持同一训练预算，逐种子报告。L变体数量的异步可选问题未回复时，按已说明的qkv/gate/output/full四组执行；不执行L+FFN同时独立。

## Test4：Z-score与原始可用性

先在原始CSS特征上算physical_available，再仅对存在向量做每特征维度Z-score；缺失向量重置零。标准化后恰为全零的真实存在向量仍保留原mask。模型优先读取批次显式physical_available，避免重新按标准化值误判。投影中的输入LayerNorm继续保留。

均值与population标准差用float64，从指定训练统计集合计算；缺失向量不参与，std按max(std,1e-6)处理。每数据集一次拟合全部T/A/V并保存JSON数组、计数、fit IDs及其hash、源pickle hash和统计文件SHA256；各Z组复用同一统计文件，只改变选择的模态。Test不参与拟合，训练时不在线重算。

MELD仍合并Train+Dev进行优化。为遵守本次“不使用Dev统计”的要求，统计拟合默认只使用官方Train1038段/9989句（从已核验ID映射取训练ID），官方Dev与Test都不用于mean/std；这仅限制统计范围，不重新拆训练集合。若用户明确选择合并训练统计，则在冻结前改为11098句并如实记录。IEMOCAP统计使用全部原训练侧120段/5810句。

独立重载核验必须按run中保存的统计路径/哈希与选择的模态重建同样的标准化Test特征；不能用原始特征冒充归一化checkpoint重放。

## 运行和验收

biggpu冻结代码/计划/统计与核验脚本，健康GPU UUID排除GPU4，至少8000MiB空闲，最多每卡3本队列/4总进程，低利用率同卡并行，启动错开5秒。完整配置、种子、环境、数据/统计hash、命令、PID、GPU、history、checkpoint保存。先单测与真实特征小规模检查，再启动预定正式矩阵。

每组逐种子报告WF1/ACC、最佳轮、参数量，并在三组齐全时计算mean±样本SD(ddof1)。每个变体与同种子F0配对，保留正、零、负结果。统计诊断不能代替性能证据，也不把分类头容量差、组间相似或特征尺度差自动写成因果结论。
