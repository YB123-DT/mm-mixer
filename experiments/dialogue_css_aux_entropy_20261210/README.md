# Run A 辅助监督与熵归因

遵循用户最新要求：保留CSS原字段10/11划分，**MELD的Train+Dev不拆开**（1152段/11098句；Test280段/2610句）。IEMOCAP原Train120段/5810句、Test31段/1623句。沿用严格test WF1峰值选轮，同分保留较早轮。这里采用CSS式数据集合与test选轮方向，保留Run A无类别权重CE，未改成CSS的PGM/KL损失；CSS IEMOCAP原本有类别权重，其两位小数WF1/ACC并列规则也不同。

| 设置 | Aux CE | Router熵 | 最终聚合熵 |
|---|---|---|---|
| A0 | 关 | none | none |
| A1 | 开 | none | none |
| A2 | 开 | concat | none |
| A3 | 开 | none | concat |
| A4 | 开 | concat | concat |
| A5 | 开 | bias | none |
| A6 | 开 | none | bias |

14组均独立从头训练（包括A4），seed=2025。D256、2层、8头、FFN ratio4、dropout0.5、attention dropout0.1、batch32段对话、辅助系数0.3、模态dropout0.1、weight decay1e-4、projection辅助头和physical辅助mask。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine T_max=预算、eta_min=0。原L/M/D结构、共享QKV/衰减及全部模态保持不变。

A0保留不执行的辅助头使A0/A1的主干初始化一致；总参数量包含这部分无梯度参数。concat与none/bias的输入宽度不同，实际参数量逐组记录，不能宣称全部容量匹配。熵detach；显式偏置在softmax之前减source模态熵，系数softplus(beta)初始有效值1，每个block的Router和最终聚合各自一份。A5/A6没有在同一处同时拼接熵，不混入prior adjustment。

服务器biggpu；root见plan.json。GPU4禁止。冻结代码、计划、队列和核验器SHA256，source_commit.txt记录版本；拒绝已有state/run/log，状态原子写入，不自动重试。使用健康GPU UUID，每次新增前检查至少8000MiB空闲、最多3个本队列/4个总进程；有外部任务且利用率≥90%时跳过。本队列已占卡且利用率<80%时优先在该卡增加独立任务，达到80%则用其他健康低负载卡或排队；每5秒至多启动一组，不改变batch/预算。

父代理验证代码及真实特征小规模运行后，以持久tmux启动：

```bash
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

训练跑满预算并通过独立重载预测、Cosine轨迹、显式配置、特征哈希及原始划分ID哈希核验后才计completed。`state.json`保存PID、GPU UUID、命令、环境和所有终态；每组独立日志/产物。收集器在14组全部终态后运行，保留失败组；相对本批A4计算WF1/ACC差值，并单列新A4与历史Run A的一致性核对，归档逐类分数及完整history。

```bash
python experiments/dialogue_css_aux_entropy_20261210/collect_results.py
```

当前文件描述可执行计划，不表示任何正式训练已经完成。该批为单种子诊断；旧Dev拆分manifest不用于本批。

已启动：2026-12-10 UTC，持久tmux `mm_aux_entropy_20261210`，冻结代码`1ca107e4f849f3b72608297cbc8ff640407744e4`。101项回归通过；IEMOCAP A0/A5与MELD A6各两轮真实特征检查通过配置、独立重载预测和Cosine核验。小规模检查不作正式成绩；launch_state.json仅启动快照，远程state.json为实时状态。

已完成：14/14组跑满预算且通过独立重载、Cosine、特征/划分与配置核验；两数据集新A4与历史Run A的最佳轮次、WF1、ACC、Macro F1和逐类F1完全一致。完整分数与历史见[结果报告](../../results/dialogue_css_aux_entropy_20261210/README.md)。本批两个数据集均为A4最高，尚不能从单种子推断稳定优势。
