# Clean C1 的融合、标准化、Signed 分组与 L 参数对照

本批保持 CSS 原字段10/11划分和 test-WF1 选轮。IEMOCAP：Train120段/5810句、Test31段/1623句；MELD：Train+Dev仍合并1152段/11098句、Test280段/2610句。全部关闭辅助头、辅助CE和Entropy，保留原Clean C1升级L和静态有符号M。固定D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、modality dropout0.1、AdamW weight decay1e-4、无类别权重主CE。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine T_max=预算/eta_min0。种子固定[0,1,42]，所有组独立从头训练。

| 阶段 | 设置 | 唯一改动 | 新运行数 |
|---|---|---|---:|
| 0 | F0 | 原加权求和+256→C，新训共同参考 | 6 |
| 0 | F1 | 直接拼接+LN/768→256→C | 6 |
| 0 | F2 | 加权拼接+同一MLP形式 | 6 |
| 0 | F1_linear | 直接拼接+768→C | 6 |
| 0 | Z1/Z2/Z3/Z4 | 分别对A/V/AV/TAV做训练侧Z-score | 24 |
| 1 | M16/M256 | Signed Static M分别16组/逐通道矩阵 | 12 |
| 2 | L_qkv/L_gate/L_output/L_full | 分别独立对应模态时序参数；full额外独立Temporal Norm | 24 |

共84组。阶段0的48组全部完成并核验后放行阶段1，前60组全部完成并核验后放行阶段2。阶段门槛只看运行和核验状态，不看分数是否提高。失败保留并将依赖组标blocked，不自动重试或换seed。L变体由用户当前选择的计划固定；不同时独立D轴FFN。

F0保持原分类头。F1/F2拼接前屏蔽缺失块，768维LayerNorm后再次将缺失256维区块置零，再输入MLP；F1-linear是单层线性头。不同方案头容量与聚合网络参数不同，实际参数量逐组记录；F1或F2提高本身不能证明已发生破坏性信息干涉。F0会与之前三种子Clean C1完整指标核对。

M16/M256不使用Softmax，保留Value Projection、Residual及缺失行列mask，原3×3矩阵复制到各组。两层相对F0分别增加270和4590参数。L模块从共享参数复制初始化；QKV/Gate/Output单项控制与完整独立版分开，不将full结果冒充单项贡献。分组Frobenius范数、组间相似度、初始化更新与输出贡献另由后验诊断记录，分数相近不能代替这些机制检查。

## 固定统计文件

Z-score不在每个run里拟合。先在biggpu的CPU上运行`fit_normalization.py`，仅用显式ID文件中的训练侧话语：IEMOCAP原Train5810句；MELD默认仅官方Train9989句，排除官方Dev/Test。**MELD的优化训练集合仍保持Train+Dev合并11098句**，统计范围与优化范围分别记录。每模态按特征维度计算float64均值与population std(ddof0)，原始物理缺失向量不参与，epsilon=1e-6。原始physical_available先计算后随batch保留；标准化导致真实存在向量变成全零时，也不能误判成缺失。

```bash
python pipeline/fit_normalization.py --plan pipeline/plan.json
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

计划默认读取root下`pipeline/normalization_fit_ids.json`，格式为`{"iemocap": [原始train IDs], "meld": [官方train IDs]}`。父代理负责核实并复制该清单。统计工具校验ID集合SHA、属于原CSS Train、数量、特征SHA和原维度，不读取Dev/Test作为拟合样本；已有统计文件或manifest时拒绝覆盖。输出`normalization/{dataset}.json`与`normalization_manifest.json`，保存mean/std、每模态计数、fit IDs/哈希、源特征哈希和代码哈希。fit IDs哈希使用sorted IDs的紧凑JSON；统计只拟合一次，后续所有种子和Z变体复用。

队列启动前检查manifest、统计文件哈希、fit population与源码版本，并冻结全部`code/dialogue_mixer/*.py`（包含normalization和temporal_specialization）、verifier、计划、队列、拟合工具、统计文件及ID清单。Z组必须通过带`normalization_verified=True`的独立重载核验，不能用原始Test特征去重放标准化模型。

服务器固定biggpu；root及环境见plan.json。GPU4禁止。使用已核对的健康UUID，新增前要求至少8000MiB空闲，每卡最多3个本队列/4个总进程；本队列卡利用率<80%时可合并独立任务，外部任务存在且利用率≥90%时跳过，每5秒最多启动一组，不改batch或预算。输出、日志、命令、环境、PID及设备独立记录；已有state/run/log时拒绝重复提交。

全部终态后在本地收集：

```bash
python experiments/dialogue_css_extended_axes_20261210/collect_results.py
```

报告保留全部84组及失败项，展开每个seed的WF1/ACC、逐类F1、参数量、相对F0同种子差值、正/平/负次数。三组均核验完成才提供mean±sampleSD(ddof1)。同时复制统计JSON原文并重核SHA，保存mean/std与fit IDs证据；核验Z无参数增量、Signed分组和L独立化的预期参数增量。正式训练的完成状态和核验结论见本页末尾与结果报告。

已启动：2026-12-10T06:27:27.240074+00:00，持久tmux `mm_extended_axes_20261210`，冻结模型commit `c6b4b3d9d6e09b065c52e27d00b74544793393de`。208项回归通过；6组两轮真实特征检查全部通过独立重载、配置与Cosine核验，Z组额外验证归一化统计。小规模检查不作正式分数；launch_state.json为启动快照，远程state.json为实时状态。

基线别名：Z0、M0(G=1)和共享L均为F0，不重复增加同一配置。所有新方案各自只相对F0改变指定因素，本批不组合拼接+标准化+分组。IEMOCAP原训练音频每维std约1、mean接近0（详见feature_statistics.json），因此不将其描述为已证实的尺度失衡。MELD统计只用官方Train9989句，实际训练保持合并11098句。

已完成：84/84正式训练、6300epochs、12组完整分组诊断均通过核验，208项代码检查及6组真实特征检查通过。完整逐种子、逐类F1、均值/样本SD、配对差值、统计JSON和group诊断JSON/NPZ见[结果报告](../../results/dialogue_css_extended_axes_20261210/README.md)。IEMOCAP拼接线性头3/3提升但MELD无稳定收益；本批不继续扩大D轴参数。
