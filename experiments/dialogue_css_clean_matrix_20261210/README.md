# Clean C0–C4三种子矩阵

保留CSS原字段10/11划分；MELD的Train+Dev继续合并（1152段/11098句），Test280段/2610句。IEMOCAP保持120段/5810句训练、31段/1623句测试。seeds固定[0,1,42]，五组各两个数据集，共30组独立新训练，不使用旧带Aux结果充当Clean对照。

| 组 | L轴 | 中间M轴 | Aux/Entropy | 上下文 |
|---|---|---|---|---|
| C0 Clean Base | 原始 | Static Signed | 全关 | 因果 |
| C1 Clean Full | 升级 | Static Signed | 全关 | 因果 |
| C2 w/o M | 升级 | 无参数masked identity | 全关 | 因果 |
| C3 Tiny Dynamic | 升级 | Signed TinyNet Residual | 全关 | 因果 |
| C4 Bidirectional | 升级 | Static Signed | 全关 | 非因果/可用未来 |

C2只移除中间M轴残差更新，最终模态加权聚合和单分类头仍保留。Clean配置令legacy auxiliary_entropy=False、auxiliary_supervision=False、router/fusion entropy=none，辅助头实际不存在，不保留旧A0的休眠头。

其余参数显式固定：D256、2层、8头、FFN ratio4、dropout0.5、attention dropout0.1、batch32段对话、modality dropout0.1、无类别权重CE、AdamW weight decay1e-4。auxiliary coefficient仍记录0.3但对应loss为零。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine T_max=预算、eta_min=0；选轮沿用精确test WF1严格提高、并列保留首次。C4仅改变causal=False，其结果单列为未来上下文对照，不能当作同协议因果基线。

C3每层独立TinyNet 9→32→9/GELU，617参数/层，共1234额外参数。描述符依次为当前M轴LayerNorm前T/A/V的RMS、TA/TV/AV余弦和三模态可用性。最后一层零初始化，W=StaticW+0.1*tanh(TinyNet(p))，无Softmax、无Entropy，保留正负系数和缺失源/目标mask，沿用原Value与残差。初始化与Static严格等价，包括主干参数、输出与随机数消耗；末层零初始化使第一步TinyNet前层梯度为零属预期，后续更新需验证。不预称其抗过拟合。

四个同种子对照：C1−C0检验Clean条件下L升级；C1−C2检验中间静态M；C3−C1检验Tiny残差；C4−C1检验未来上下文。报告所有种子WF1/ACC、最佳轮、参数和逐类F1；完整三种子才计算mean±样本SD(ddof=1)，配对正/平/负均保留，失败不冒充完成，不按有利seed筛选。

服务器biggpu，root见plan.json。GPU4禁用，按健康UUID绑定；每次启动复查至少8000MiB空闲、最多3个本队列/4个总计算进程。已有本队列进程且GPU利用率低于80%时优先同卡并行，有外部任务且利用率≥90%时跳过。每5秒最多启动一组，不改batch/预算。代码、计划、队列与核验器冻结SHA256；独立目录、日志、PID、环境及GPU都写入state.json。拒绝已有state/run/log，不自动重试。

父代理完成代码与真实特征小规模核验后启动持久队列：

```bash
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

只有跑满预算、独立重载预测、Cosine、显式配置及数据/原划分哈希均核验通过后才记completed。全部进入终态后执行：

```bash
python experiments/dialogue_css_clean_matrix_20261210/collect_results.py
```

Collector保留失败项，归档config/history/metrics/verification，并核对每个成功C3比同种子C1恰多1234参数。当前说明为执行协议，不宣称正式实验已完成。

已启动：2026-12-10T04:34:23.983877+00:00，持久tmux `mm_clean_matrix_20261210`，冻结代码commit `fcf1192845067f13a533354103dbcbe793a9b250`。155项回归通过；两数据集C2/C3各两轮真实特征检查通过配置、独立重载预测和Cosine核验。小规模检查不作正式分数；launch_state.json仅启动快照，远程state.json为实时状态。

已完成：30/30正式训练均跑满预算并通过核验，Tiny C3相对C1各模型均增加1234参数，6个选中C3 checkpoint的两个Tiny末层均有实际更新。完整逐种子分数、逐类F1、mean±sampleSD与四组配对见[结果报告](../../results/dialogue_css_clean_matrix_20261210/README.md)。
