# F1-linear 独立机制实验

服务器 biggpu；代码位于独立 worktree `/data2/yb/paper/mm-mixer-mechanisms`，不改主模型。

| 变体 | 单独变化 | 新增参数（两 Block） |
|---|---|---:|
| N1 | 同说话人、同模态可用严格历史均值；pre-LN当前表示减均值，通过零初始化的每模态标量加入L更新 | 6 |
| N2 | 发射logits上的同说话人上次belief与上一有效异说话人belief递推，两矩阵零初始化；只用预测，不用真实历史标签 | IEM72 / MELD98 |
| N3 | classifier A/V列的总AdamW decay=0.1，其余保持1e-4 | 0 |
| N4 | 两次独立网络dropout前向的平均CE + 0.3对称KL；两次共享输入模态删除掩码 | 0 |
| N5-B | 三个模态Query读取可用模态拼接投影后的共享Joint K/V | 394752 |
| N5-C | 联合Query读取Joint K/V，Inter context广播给三个模态；每head取三个正Inter衰减均值 | 394752 |

所有变体都从F1-linear单独出发，不叠加Conv、Z-score、类别权重、Aux或Entropy。N3不叠加rho权重，N4不同时扫alpha，避免多变量。

## N5 的解释边界

按用户公式，N5-B/C两个关系都使用严格j<i；原始基线Intra包含当前句。因此相对原F1-linear的差异包含严格历史mask与Joint Inter两项变化，不能直接声称只验证了跨模态刺激。B与C还涉及Inter衰减共享方式。原本的Static Signed M、FFN和Concat Linear不动。
Joint projection输入为可用性屏蔽后的L层pre-LN表示，附加三个可用性标量；无bias。全部源模态缺失则Joint=0；query缺失不更新，跨dialogue与未来信息均屏蔽。参数初始化保留原主干的随机数序列，但N5起步不等价原基线。
Attention的历史权重占比不包含identity residual，也不能证明低通盲区或对照的预期收益。参数更少不等于运行必然更快。

## 协议与记录

每变体两数据集各seed0/1/42，36组新训练共2700epochs。固定D256/2层/8head/dropout0.5/attndrop0.1/moddrop0.1/BS32段对话，共享L/QKV与FFN、Static Signed M、Concat Linear。IEM lr5e-4/100epoch，MELD lr3e-4/50epoch；Cosine/AdamW1e-4，原CSS特征，无类别权重。MELD继续合并Train+Dev，按用户持续指定的strict peak Test WF1选轮，保留首次并列。不将这些Test筛选结果称为独立泛化验证。
N2为数值稳定去除消息的类别无关常数，概率/CE与原公式相同；零转移时前向严格等价baseline。N3以AdamW step前的精确修正实现切片衰减，不将非叶子切片交给optimizer，也不把L2惩罚混同AdamW。

运行前执行mask/因果/梯度/零初始化测试和12个实际特征两轮probe；probe不作为正式分数。队列冻结代码、配置、参考结果与probe SHA；坏卡GPU4禁止，健康卡允许多个实验并行。每个run独立输出目录，所有三种子、失败与反向结果统一收集。进程存在不视为完成，正式结果必须重载精确核验。

入口：`run_grid.py --plan plan.json`；完成后 `collect_results.py` 收集远端全部产物至results目录。原始数据、权重和中间预测文件不入Git。

## 当前状态

实现与309项回归检查通过；12个真实特征两轮probe均重载精确核验通过；N1/N2两数据集train/eval共8项CUDA零初始化输出及RNG逐位一致。正式36组队列已在biggpu的tmux `mm_mechanisms_20261210` 启动，源代码冻结在935cc6d，PID与可见GPU见launch_state.json。启动记录保留为历史快照。现已36/36完成，共2700epochs；完整分数及独立复算记录见 ../../results/dialogue_css_mechanisms_20261210/README.md。probe分数不进入正式表格。

用户2026-12-10要求节省token：后续默认主agent独立完成，确有必要时最多1个子agent。本轮4个已停3个，剩下1个完成退出；没有子agent继续监控。
