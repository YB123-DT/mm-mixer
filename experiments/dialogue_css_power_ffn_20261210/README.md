# F1-linear：音频 Z-score、温和类别权重、独立 FFN

正式新训练30组：每种设置2数据集×seeds `[0,1,42]`。原始输入参考直接引用旧 `results/dialogue_css_extended_axes_20261210/summary.json` 中6组 **F1_linear**，不重新训练，也不混用 F0。引用文件的SHA锁定在plan.json，远程保存相同原文快照，收集时再核对。

| 阶段 | 设置 | 音频Z-score | 类别权重rho | D轴FFN | L轴 | 运行数 |
|---|---|---|---|---|---|---:|
| 0 | ZA | 开 | 无 | shared | shared | 6 |
| 1 | W015 | 开 | 0.15 | shared | shared | 6 |
| 1 | W025 | 开 | 0.25 | shared | shared | 6 |
| 2 | T3a | 关 | 无 | modality | shared | 6 |
| 2 | T3b | 关 | 无 | modality | full | 6 |

ZA的6组全完成核验后放行权重12组；前18组全完成核验后放行FFN12组。阶段门槛只看完成/核验，不看正负分数；失败保留，依赖组标blocked，不自动重试或换seed。

固定旧F1-linear配方：直接concat三模态768→C，L Upgrade、Static Signed M G1、因果上下文，无辅助头/辅助CE/Entropy。D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、modality dropout0.1、AdamW weight decay1e-4。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine eta_min0；精确test WF1严格提高选轮，同分保留首次。CSS字段10/11不变，MELD优化仍保留Train+Dev合并1152段/11098句，Test280段/2610句；IEMOCAP Train120段/5810句、Test31段/1623句。

## 对照关系

- ZA−旧F1_linear：只增加音频Z-score。
- W015/W025−ZA：只增加不同rho的类别权重；不要直接对旧原始输入基线归因。
- T3a−旧F1_linear：原始输入，仅将FFN及其Pre-LN按模态复制独立，L仍共享。
- T3b−T3a：原始输入和独立FFN不变，仅再独立完整L。
- T3b−旧F1_linear仅作为次要联合变化报告，不能称为单独L的贡献。

类别权重仅由实际训练标签计数计算：`count**(-rho)`后除以各类别权重的算术均值，均值为1。采用已有加权CE的每batch目标权重和归一化，即`sum(weight[target]*NLL)/sum(weight[target])`，不是除以B。W组显式`--class-weight --class-weight-power rho`；其它组显式`--no-class-weight`，rho为None。配置记录训练计数、完整向量、ratio，verifier独立核验后必须给出`class_weight_verified=True`。

独立FFN包含对应Pre-LN，两层相对shared增加 **2,104,320** 参数；T3b再增加独立L的 **1,315,844**。预期IEMOCAP参数量：T3a 4,712,578、T3b 6,028,422；MELD：4,382,591、5,698,435。不同参数量和初始化复制证据分别记录，不预设其更好。

## 统计复用与冻结文件

不重新拟合Z-score。父代理把旧锁定文件复制到新root：

- `normalization/{iemocap,meld}.json`：原统计JSON，字节SHA保持不变。
- `normalization/original_manifest.json`：原manifest原文，保留旧拟合source_commit与旧路径。
- `normalization/fit_ids.json`：原拟合ID文件原文。
- `reference/extended_summary.json`：旧summary原文。
- `pipeline/extended_queue_reference.py`：旧extended_axes/run_grid.py原文，SHA见plan。

新的训练源码commit与旧统计拟合源码commit**不要求相同**，两者分开追溯。新队列检查复制文件的SHA、旧fit population、特征SHA，读取新的复制路径，不要求旧snapshot目录永远存在。MELD统计仍仅官方Train9989句，不含官方Dev/Test；优化仍合并11098句，不拆分。原始physical availability与缺失置零语义沿用旧实现。

为减少重复实现，队列只从上述锁定的旧queue副本复用健康GPU与阶段纯函数，新的实验配置、权重/FFN核验与运行状态由新目录独立管理；不修改旧目录或源码。

父代理完成源码验证和真实特征小检查后，持久启动：

```bash
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

biggpu宿主GPU4永久排除。每次启动检查完整健康UUID、至少8000MiB空闲、最多3个本队列/4个总进程；低利用率同卡合并，外部任务≥90%忙卡跳过，每5秒最多启动一组，不改batch/预算。冻结全部运行源码、verifier、计划、队列及其参考副本、统计与ID、历史参考文件。每组独立输出，保存命令、环境、PID、GPU、config、history、checkpoint与核验证据；已有state/run/log时拒绝重复启动。

全部终态后在本地运行：

```bash
python experiments/dialogue_css_power_ffn_20261210/collect_results.py
```

报告保留30组新训与6组历史参考的明确区别，逐seed给WF1、ACC、逐类F1和参数量；完整3seed才计算mean±sampleSD(ddof1)。按五个主要对照给正/平/负、配对Δ；另给T3b总变化。输出训练counts/weights/ratio，并重点列MELD neutral、fear、disgust、sadness与ACC的每seed和均值SD。统计文件复制原文与SHA归档；不预设温和权重或独立FFN一定提高少数类/泛化。

当前为可执行计划，不表示正式训练已完成。具体启动和完成记录由父代理补充。


已启动：2026-12-10T08:13:40.028444+00:00，biggpu持久tmux `mm_power_ffn_20261210`，controller PID `382487`，冻结source `ed4ccf7eed7bd518123c767904628ce452b6c854`。233项回归与6组真实特征两轮检查全部通过，且独立启动审计通过；探针分数不作正式结果。launch_state.json为启动快照，当前状态以远端state.json及独立核验产物为准。

已完成：30/30组正式训练、2250epochs及对应重载核验。完整逐seed/逐类分数、mean±sampleSD、配对差值和权重向量见[结果报告](../../results/dialogue_css_power_ffn_20261210/README.md)。本批没有“原始输入F1-linear+幂次权重”运行；类别权重的单项作用仅相对ZA归因。
