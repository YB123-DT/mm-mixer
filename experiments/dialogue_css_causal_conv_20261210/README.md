# F1-linear：k3 因果深度卷积对照

本轮在独立 worktree `mm-mixer-conv-k3` 开发，原主分支 `8c36120` 保持不变。只训练 L1 六次：IEMOCAP/MELD各seeds `[0,1,42]`，共450 epochs。不重训六条旧F1_linear（下称L0）。

| 设置 | temporal_conv | 新增参数 | IEMOCAP 总参数 | MELD 总参数 |
|---|---|---:|---:|---:|
| L0（旧 F1_linear） | false | 0 | 2,608,258 | 2,278,271 |
| L1（本批新训） | true | 1,536 | 2,609,794 | 2,279,807 |

L1只在每个Block的L轴Pre-LN增加并行的局部卷积残差：固定kernel=3，groups=D，bias=False，左填充2，卷积零初始化。共享FFN、共享QKV的upgraded L、Static Signed M G1、concat768→C线性分类头不变。不额外搜索kernel或容量。

L0仅读 `results/dialogue_css_extended_axes_20261210/summary.json` 的六条F1_linear完成记录，SHA256锁定 `0227985deffd2151a962684f4c3b5f6b9b54656d4acb25f9dd2a5b5c28e70d08`；不换成F0，不计入本批新训练。比较仅L1−L0；保留每个种子的提升、持平和下降。

统一原始CSS特征、无Z-score、无类别权重、无辅助监督或熵、因果上下文；D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、modality dropout0.1、batch32段对话、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP LR5e-4/100轮，120段5810句训练、31段1623句测试；MELD LR3e-4/50轮，Train+Dev仍合并1152段11098句训练、测试280段2610句，不拆。沿用既定test WF1严格提高选轮，同分保留首次。

正式训练前父代理完成六个L0 checkpoint的attention诊断与TAV精确replay，然后生成 `diagnostics/attention_prerequisite.json` 并把其SHA写入plan。未锁SHA时队列拒绝启动。门槛结构为：

```json
{
  "state": "verified",
  "checkpoint_count": 6,
  "exact_tav_replays": 6,
  "model": "F1_linear",
  "source_commit": "<40 hex>",
  "seeds": [0, 1, 42],
  "records": [
    {"dataset": "iemocap", "seed": 0, "checkpoint_sha256": "<64 hex>", "tav_replay_exact": true}
  ],
  "summary_path": "<root>/diagnostics/attention_distance_summary.json",
  "summary_sha256": "<64 hex>"
}
```

records实际须六条且覆盖两个数据集×三个种子。队列检查gate自身SHA、summary实际SHA及全部replay证明，把gate和summary都冻入文件哈希。只以完成和精确replay放行，不按局部attention比例、分数或预期增益筛选。

远程快照根为biggpu的 `/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_CausalConv_20261210`，代码在`code`。父代理冻结 `code/dialogue_mixer/*.py`（必须包含新增`causal_conv.py`）、verifier、plan、queue、版本记录、gate/summary及原summary副本 `reference/extended_summary.json`。无需stats文件。复用的 `pipeline/extended_queue_reference.py` SHA须为 `6034eaef33f9c059bed4fae904a105b0a38b369e541013818fa8c6749a779bbd`。

六组均stage0可独立并行，不按结果正负放行。永久禁GPU4，卡号/UUID双重核对。每卡至少8GB空闲、至多三个本队列/四个总进程，已有本队列任务且利用率低于80%才合并，外部占用达到90%跳过，启动间隔5秒，逐次复查资源，不改batch或配方来挤并发。队列拒绝覆盖已有state/run/log；每组独立输出，完整预算、fresh prediction replay、Cosine、无权重CE及精确参数量都通过才计完成。

```bash
python pipeline/run_grid.py --plan pipeline/plan.json
python experiments/dialogue_css_causal_conv_20261210/collect_results.py
```

入口由父代理在诊断、快照与probe验收后执行，本目录创建不启动训练。Collector保存L0六条历史与L1六条新结果，逐seed WF1/ACC/Macro F1/全类F1/参数、配对差值和正平负数、完整三种子的mean±sample SD（ddof=1）。不足三次不生成均值SD；失败、缺失和负结果完整保留。PR已有则保留，不从F1反推。Attention局部比例及性能结果均属实测证据，不预设局部卷积必然改善表现。

正式6组已启动：2026-12-10T11:35:46.512127+00:00，biggpu tmux `mm_causal_conv_20261210`，controller PID `718396`，frozen source `4fa7607858c9fc267891df2f9e57e6d11ae298b5`。312项回归、2组真实特征两轮probe、4项CUDA零初始化输出/RNG检查及独立启动审计通过。6条基线attention精确重放已先完成，gate/summary SHA均锁定；不按mass选实验。launch_state.json是启动快照。

已完成：6/6正式Conv训练、450epochs及全部重载，完整单seed/逐类/参数/配对见[训练结果](../../results/dialogue_css_causal_conv_20261210/README.md)，[基线Attention统计](../../results/dialogue_css_attention_distance_20261210/README.md)。此实验仅在独立分支，不自动进入main。

正式结果和独立终验已完成。IEMOCAP/MELD平均WF1差值仅+0.064945/+0.059811pp，均保持所有预定种子，没有扩kernel或调参。Conv确实学习非零历史tap；小差值与Attention分配均不足以证明严格冗余或预测机制。本分支不自动合并main。
