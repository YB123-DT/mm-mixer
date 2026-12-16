# O2 结构消融

[逐种子及样本标准差](summary.csv) · [重载、数据及模型哈希](records.json) · [脚本](../../experiments/o2_component/)

对照为 [O2 baseline](../o2_axes/scores.csv)。复用 biggpu 的 MM_Mixer_DialogueCSS_BlockOrder_20261211 冻结代码与六套配置。两层 MLD，硬标签 CE，不蒸馏。每项同时改变两个块。保留未使用参数及初始化顺序，不能从总参数数目推断活动参数量。IEMOCAP 训练前四场、测试第五场，MELD 合并 Train 和 Dev。复用历史测试峰值记录方式，仅作探索性对照，未搜索新超参。种子 0、1、42，分别训练 100、50 轮。

- no_m 跳过整个 M 残差更新，保留最终拼接。
- pooled 所有有效历史并入同一分支，使用自身分支的衰减和输出，门控回退至单路。该对照度量整个分路设计。
- no_decay 取消全部距离惩罚，保留因果掩码。
- fixed_gate 两路等权，单路可用时权重为 1。

服务器 biggpu，目录 /data2/yb/multimodalERC/O2_Component_20261216。启动 bash start.sh，tmux o2component。初次设备 6 在 CUDA 初始化时不可用，14 次启动失败，均未创建训练目录。暂停原调度，保留在跑任务，使用 o2retry 运行 retry.py 仅补缺项，原调度在子任务结束后终止。成功运行仅用 GPU 2、5，发布版 launch.py 已排除设备 6。环境、源代码、任务 PID 和日志保存在服务器 environment.txt、code、manifest、queue.log 和 retry.log。运行入口复用 o2_axes/run.py。检查每次最佳权重重载后与保存预测完全一致。服务器执行 python3 collect.py，复制 records.json 到本目录，在仓库执行 python3 experiments/o2_component/summarize.py。

## 两个新增对照

[新增 12 次检查点核验](ld_records.json)。同一服务器的 O2_ComponentLD_20261216，tmux o2ld，GPU 2、5。将 experiments/o2_component 的 Python 文件和 start.sh 放入新目录，复制 ld.json 为 plan.json 后运行 bash start.sh，结束后运行 python3 collect.py。收集的 records.json 保存为 ld_records.json。运行 summarize.py 可重建汇总。原四组使用 v042 的脚本。

- no_l 同时绕过两层下游时间注意力，保留预提取输入和 M、D 两轴。
- no_d 同时绕过两层通道 FFN，保留输入投影、M、L 两轴及分类头。

v043 表 4 只报告 M、L、D、固定门控及蒸馏。前四项与完整硬标签骨干比较。蒸馏使用 [K1 与 K0](../o2_candidate/peaks.csv) 比较完整骨干，未训练去掉各轴的蒸馏学生。
