# O2 结构消融

[逐种子及样本标准差](summary.csv) · [重载、数据及模型哈希](records.json) · [脚本](../../experiments/o2_component/)

对照为 [O2 baseline](../o2_axes/scores.csv)。复用 biggpu 的 MM_Mixer_DialogueCSS_BlockOrder_20261211 冻结代码与六套配置。两层 MLD，硬标签 CE，不蒸馏。每项同时改变两个块。保留未使用参数及初始化顺序，不能从总参数数目推断活动参数量。IEMOCAP 训练前四场、测试第五场，MELD 合并 Train 和 Dev。复用历史测试峰值记录方式，仅作探索性对照，未搜索新超参。种子 0、1、42，分别训练 100、50 轮。

- no_m 跳过整个 M 残差更新，保留最终拼接。
- pooled 所有有效历史并入同一分支，使用自身分支的衰减和输出，门控回退至单路。该对照度量整个分路设计。
- no_decay 取消全部距离惩罚，保留因果掩码。
- fixed_gate 两路等权，单路可用时权重为 1。

服务器 biggpu，目录 /data2/yb/multimodalERC/O2_Component_20261216。启动 bash start.sh，tmux o2component。初次设备 6 在 CUDA 初始化时不可用，14 次启动失败，均未创建训练目录。暂停原调度，保留在跑任务，使用 o2retry 运行 retry.py 仅补缺项，原调度在子任务结束后终止。成功运行仅用 GPU 2、5，发布版 launch.py 已排除设备 6。环境、源代码、任务 PID 和日志保存在服务器 environment.txt、code、manifest、queue.log 和 retry.log。运行入口复用 o2_axes/run.py。检查每次最佳权重重载后与保存预测完全一致。服务器执行 python3 collect.py，复制 records.json 到本目录，在仓库执行 python3 experiments/o2_component/summarize.py。
