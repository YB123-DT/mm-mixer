# 早期分模态 FFN：六次新训练与 2×2 放置矩阵

本批仅新训练 `E / ffn_sharing=early`：IEMOCAP、MELD 各 seeds `[0,1,42]`，共六次、450 epochs。E仅第一个Block使用模态独立FFN及对应Pre-LN，不扩展权重、Z-score、Adapter或其他容量搜索。

| 组别 | 早期 FFN | 出口 FFN | 来源 | IEMOCAP 参数 | MELD 参数 |
|---|---|---|---|---:|---:|
| F1_linear | 共享 | 共享 | extended_axes，历史6条 | 2,608,258 | 2,278,271 |
| E | 私有 | 共享 | 本批新训6条 | 3,660,418 | 3,330,431 |
| S1 | 共享 | 私有 | exit_adapter，历史6条 | 3,660,418 | 3,330,431 |
| T3a | 私有 | 私有 | power_ffn，历史6条 | 4,712,578 | 4,382,591 |

E/S1比F1_linear均增加1,052,160参数，T3a增加2,104,320参数，均包含独立Pre-LN。对照为 E−F1_linear、E−S1（同容量位置比较）、T3a−E、T3a−S1，另列双差 `T3a−E−S1+F1_linear`。双差描述本组实验中的组合效应，不宣称因果机制。

三个原summary分别按SHA256锁定，仅读其指定variant的六条完成记录，不重训、不换baseline：

| 文件 | 指定组 | SHA256 |
|---|---|---|
| `results/dialogue_css_extended_axes_20261210/summary.json` | F1_linear | `0227985deffd2151a962684f4c3b5f6b9b54656d4acb25f9dd2a5b5c28e70d08` |
| `results/dialogue_css_power_ffn_20261210/summary.json` | T3a | `70c5ef71955ce94d988f4f2b9e8a685f7d42fa45dd3d0f8e69ac3565e43ef602` |
| `results/dialogue_css_exit_adapter_20261210/summary.json` | S1 | `eb38693a44462f94285a8b97c42bed775da7faf22404171b7ae35f378830229e` |

固定原始 CSS 输入、concat768→C 线性分类、L Upgrade但仍共享时间变换、Static Signed M G1、因果上下文。无辅助监督、熵、类别权重或标准化；D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、modality dropout0.1、batch32段对话、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP LR5e-4/100轮，原120段5810句训练、31段1623句测试；MELD LR3e-4/50轮，Train+Dev仍合并为1152段11098句训练，280段2610句测试，不拆。沿用既定test WF1严格提高选轮，同分保留首次。

父代理准备biggpu快照根 `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_EarlyCalibration_20261210`，源码位于`code`。三份summary原样复制到 `reference/{extended_axes,power_ffn,exit_adapter}_summary.json`。冻结源码全部模块、verifier、plan、queue、helper和三份summary及源码版本；本队列没有stats文件依赖。复用旧helper时复制到`pipeline/extended_queue_reference.py`，SHA256必须为 `6034eaef33f9c059bed4fae904a105b0a38b369e541013818fa8c6749a779bbd`。

六个任务均stage0，可独立并行，不按分数正负放行。GPU4永久禁止；卡号及UUID双重核对。每卡至少8GB空闲，最多三个本队列/四个总进程，本队列已有任务且利用率低于80%才合并，外部占用达到90%跳过，启动间隔5秒，每次启动前重查资源。固定batch与配方不为并发修改。队列拒绝覆盖旧state、run、log；每个任务隔离输出，完整预算、fresh replay、Cosine与无权重CE证明核验后才计完成。

```bash
python pipeline/run_grid.py --plan pipeline/plan.json
python experiments/dialogue_css_early_calibration_20261210/collect_results.py
```

上述入口由父代理在准备完快照后运行；创建此目录本身不启动训练。Collector保存六条新训练和18条历史参考、逐seed WF1/ACC/Macro/所有类别F1/参数、四种配对及2×2双差，完整三种子计算mean±sample SD（ddof=1）；不足三次不捏造均值SD。保留所有失败、缺失和负结果。PR若训练产物已有则保留，否则由同目录独立纯推理诊断另存，不从F1反推。历史批次、容量与对照局限在报告中明确标注。

Early-only正式队列已启动：2026-12-10T09:32:31.972239+00:00，biggpu tmux `mm_early_calibration_20261210`，PID `498201`，source `5ae71291d92aa67a80c3a08c71f8b7bbbe008631`。268项核心检查和2组真实特征两轮检查通过；新缓存/偏置/干预代码集成后全树288项回归通过。launch_state.json是启动快照，实时状态以远端state.json为准。

类别偏置拟合数据来源尚待用户选择。当前只运行fit=none的margin AP/AUROC与固定delta曲线，不按测试最优点选择偏置，不将已合并训练的MELD Dev当独立校准集。

已完成Early-only六组正式训练、450epochs及对应重载。类别×模态84条件与偏置固定曲线/排序诊断也已完成；真实bias拟合仍待用户选择数据来源。整合[三项研究结论](../../results/dialogue_css_early_calibration_20261210/RESEARCH_SUMMARY.md)，单项完整数据分别在各结果目录。最终全树289项回归通过。
