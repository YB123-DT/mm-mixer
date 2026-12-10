# 三种子基线与L/M独立升级

36组全新独立训练，seeds固定为`[0,1,42]`，不复用先前seed2025。先完成并核验24组基线，再启动12组升级；不要求基线消融成绩全正才允许升级。基线失败会阻止升级并保存原因，不自动重试。

| 阶段 | 模型 | 每个数据集运行数 | 修改 |
|---|---|---:|---|
| baseline | A4 | 3 | 原Run A：辅助CE、Router和最终聚合拼接熵 |
| baseline | A0 | 3 | 关闭辅助CE与全部熵，保留休眠辅助头以匹配A1主路初始化 |
| baseline | A1 | 3 | 仅辅助CE，无熵输入 |
| baseline | static_m | 3 | 其余A4不变，动态M换为现有signed Linear(3,3)，不做softmax |
| upgrade | L_upgrade | 3 | 仅升级L轴衰减及两关系Output |
| upgrade | M_upgrade | 3 | 仅升级G=4路由及全局共享modality embedding |

两个数据集均沿用原CSS字段10/11。**MELD Train+Dev保持合并**：1152段/11098句训练、280段/2610句测试；IEMOCAP120段/5810句训练、31段/1623句测试。不使用此前提出的Dev manifest。保持严格test WF1提高选轮、同分保留首轮。损失仍为Run A无类别权重CE＋辅助CE，并非CSS完整PGM/KL损失。

固定D256、2层、8头、FFN ratio4、dropout0.5、attention dropout0.1、batch32段对话、auxiliary weight0.3、modality dropout0.1、projection辅助头、physical辅助mask、causal、AdamW weight decay1e-4。IEMOCAP LR5e-4/100轮，MELD LR3e-4/50轮，Cosine `T_max=epochs, eta_min=0`；每轮结束后推进调度器。除指定变体外不改变其他结构。

L升级每个block的`raw_decay`从2个标量变为`[3,2,8]`，正衰减经softplus；8头有效初值在0.005到0.5之间logspace，三个模态及两种关系最初采用相同尺度谱、独立学习。Output分成intra/inter，inter克隆intra初始化但参数独立。48个衰减是**每层**，两层共96个；拆分Output还会增加每层D²个权重，不能把整个L升级说成只增加48个参数。QKV、scalar gate、LN、mask和因果约束保持原设计。

M升级使用共享Router隐藏层D、输出36个score，形成4组3×3 source-softmax路由；每组仅混合对应连续64个value通道，再合并。全模型只新增一份零初始化`modality_embed[1,1,3,256]`（768参数），跨block共享，当前计划仅加到Router输入，value和辅助头保持不变。保留missing mask及路由对角线。L/M升级分别与同seed的A4比较，不叠加成联合模型。

服务器biggpu，root在plan.json。禁止GPU4；采用完整健康GPU UUID。源码、计划、队列和核验器冻结SHA256；每run记录命令、配置、环境、源commit、特征与划分hash、PID及物理GPU。每次启动前至少8000MiB空闲，每卡最多3个本队列进程/4个总计算进程，外部任务且利用率≥90%时跳过，本队列占卡且利用率<80%时优先合并任务；每5秒至多启动一组。不改变batch/精度来塞入任务。

```bash
python -u pipeline/run_grid.py --plan pipeline/plan.json
```

跑满预算、独立重载预测完全一致、Cosine轨迹及生效模型/训练/结构政策/原划分hash核验通过后才记completed。测试包括stage barrier、错误种子/配置拒绝、合并MELD保持、健康卡调度、负差值保留及不完整三种子不生成SD。启动由父代理完成，此文件本身不表示已经启动或完成。

```bash
python experiments/dialogue_css_multiseed_structure_20261210/collect_results.py
```

收集全部36项含失败/blocked项，逐种子WF1/ACC/逐类F1、总参数量和完整历史；三组齐全后才计算mean±**样本SD（ddof=1）**。配对差值为A4−A0/A1/static_m以及L_upgrade/M_upgrade−A4，逐seed报告正/平/负；“两数据集3-seed消融全正”要求18个预定WF1差值全部>0，不能靠均值掩盖单seed反转，也不等同于统计显著性。

解释边界：本批M_upgrade同时改变G=4与modality embedding，结果不能单独归因于embedding。Router输入固定模态位置上的常量embedding可由已有仿射层的availability输入权重吸收，因此更准确地视作可学习重参数化，不将768参数宣称为额外的模态辨别信息来源。

已启动：2026-12-10T03:45:53.440335+00:00，持久tmux `mm_multiseed_structure_20261210`，冻结模型commit `fdb273f0bbea6f3417dd17af19bd9024e5c76cf0`。129项回归通过；两数据集L/M各两轮真实特征检查均通过独立重载预测、完整配置和Cosine核验。小规模检查不作正式分数；launch_state.json为启动快照，远程state.json为实时状态。

已完成：36/36正式运行均跑满预算并通过核验；24基线→12升级的实际启动顺序已验证。基线18个WF1配对8正10负，未达到全正；L仅IEMOCAP三种子全正，M两数据集均有反转。完整分数、mean±sampleSD、配对差值与逐类F1见[结果报告](../../results/dialogue_css_multiseed_structure_20261210/README.md)。
