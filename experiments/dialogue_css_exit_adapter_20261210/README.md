# F1-linear 出口 FFN / rank32 Adapter 对照

正式 12 次新训练：两个设置 × IEMOCAP/MELD × seeds `[0,1,42]`。不增加 rank16、类别权重或 Z-score。

| 设置 | 相对历史 F1_linear 的唯一结构改动 | 新增参数 | IEMOCAP 总参数 | MELD 总参数 |
|---|---|---:|---:|---:|
| S1 | 仅出口 Block 使用分模态 FFN 和对应 Pre-LN | 1,052,160 | 3,660,418 | 3,330,431 |
| S2 | rank32 分模态 Adapter | 98,304 | 2,706,562 | 2,376,575 |

比较分别为 S1−F1_linear、S2−F1_linear。历史参考仅取 `results/dialogue_css_extended_axes_20261210/summary.json` 中已完成的六个 F1_linear，SHA256 固定为 `0227985deffd2151a962684f4c3b5f6b9b54656d4acb25f9dd2a5b5c28e70d08`，不换成 F0，不当成本批新训。

固定原始 CSS 输入、concat768→C 线性分类、L Upgrade 和共享时间变换、Static Signed M G1、因果上下文；无辅助监督、熵、类别权重、标准化。D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、modality dropout0.1、batch32段对话、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP LR5e-4/100轮；MELD LR3e-4/50轮。按既定 test WF1 严格提高选轮，同分保留首次。IEMOCAP 使用原120/31训练/测试对话；MELD优化训练合并Train+Dev（1152段11098句），测试280段2610句，不拆分。

两组均为 stage0，独立并行；分数为负不阻止其他计划任务。GPU4永久排除，健康 GPU 索引与 UUID 双重核对。复用已锁定旧队列 helper，单卡优先合并运行，每卡至少8GB空闲、最多3个本队列/4个总进程；已有本队列任务 GPU 算力负载低于80%才继续合并，外部占用达到90%跳过，启动间隔5秒。每次调度复查资源，不修改 batch 或协议来挤并发。

父代理准备远程 root `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_ExitAdapter_20261210`：冻结 `code/dialogue_mixer/*.py`、verifier、plan、队列脚本、pinned `pipeline/extended_queue_reference.py`、`reference/extended_summary.json` 与源码版本。helper SHA256 为 `6034eaef33f9c059bed4fae904a105b0a38b369e541013818fa8c6749a779bbd`。没有 normalization 文件依赖。队列拒绝覆盖旧state/run/log；每个run独立输出，失败完整记录，完成需完整预算、fresh prediction replay、Cosine和无权重CE证明通过。

```bash
python pipeline/run_grid.py --plan pipeline/plan.json
python experiments/dialogue_css_exit_adapter_20261210/collect_results.py
```

上面是准备后由父代理执行的入口，本文件创建不启动训练。Collector保存12条新run及6条历史参考、全部种子WF1/ACC/Macro F1/逐类F1/参数、配对差值与正平负数，以及完整三种子的mean±sample SD（ddof=1）。不完整三种子不生成均值SD；历史产物SHA和实际参数增量逐项核对。训练结果若含逐类PR就保留；只有F1则不反推PR，独立 `input_diagnostics.py` 的纯推理记录另存。结果出现反转仍原样报告，不预先声称共享基底或抗过拟合。

已启动：2026-12-10T08:58:15.645891+00:00，biggpu持久tmux `mm_exit_adapter_20261210`，controller PID `435668`，source `63b43e52ebd97b9c84ca9c4ad3656846b49c6572`。255项回归、4组两轮真实特征检查和独立启动审计通过；前置24组纯推理及6TAV精确重放已完成。探针不计入正式分数。launch_state.json为启动快照，实时状态以远端state.json为准。

已完成12/12正式训练、900epochs及对应重载核验。完整逐seed/逐类F1、WF1/ACC/MacroF1、参数与配对差值见[正式结果](../../results/dialogue_css_exit_adapter_20261210/README.md)；固定旧checkpoint的24组纯推理结果见[输入删除诊断](../../results/dialogue_css_exit_adapter_inputs_20261210/README.md)。
