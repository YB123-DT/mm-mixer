# W2 / W3 状态更新替换实验

沿用 [W1 训练和数据协议](README.md) 与 [说话人递推函数](speaker_state.py)。O2 仍为冻结的对话级 M→L→D 双层对照。实验在单独的 [axis.py](axis.py) 内替换两层 L，原仓库默认入口不变。

- W2 沿用同一说话人的因果多头注意力，包括自注意力、原 QKV、按模态及头的距离衰减和输出投影。移除跨说话人注意力及原两条注意力间的门控，残差更新为同人注意力输出加状态投影。
- W3 只保留状态投影，移除所有 L 轴注意力。两个版本都保留各层 M、D、LayerNorm、残差、掩码、拼接和原线性分类头。W2/W3 各层状态参数按相同种子初始化，训练中 dropout 调用次数不同。
- 每层将 M 输出经归一化及掩码后拼接至 768 维，投影到独立的 64 维状态。两个同人轮次间的他人观测取均值，推动说话人状态演化。当前句只在先验形成后进入观测更新。每层将更新状态线性映射回 3×256，缺失槽位重新置零。首次发言初始化记忆，当前次不写入状态增量，也不读取其他人之前的发言。这一限制会影响首次发言的上下文覆盖。
- 仅末层先验使用权重 0.1 的预测 CE。主任务采用无权重 CE。与 W1 不同，状态更新写入主干两层，取消了零初始化的末端修正。相对 O2 同时有结构和监督差异，不单独归因。
- 同权重推理干预 no_events 关闭整段对话两层的事件更新，保留同人递推。no_state 关闭两层状态写入，W2 仍有同人注意力，W3 只剩 M 和 D。这两项衡量已训练模型的依赖程度，不能替代分别重训。
- forecast.csv 中 prior 为末层当前观测更新之前的预测，prior_no_events 关闭两层事件，repeat 沿用此前本说话人的主模型预测。has 为所有有同说话人历史的样本，between 额外要求存在中间发言。

## 复现

在 biggpu 的 /data2/yb/multimodalERC/O2_state_axes_20261213 使用 W1 相同的原始 code 快照、source_commit.txt、base 软链接和空 logs、runs 目录。复制本目录 axis.py、axis_run.py、speaker_state.py、axis_launch.sh。确认原始 O2 文件、特征和配置哈希不变。每次正式运行用新的隔离目录。

```bash
for ds in iemocap meld; do
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=code /data2/yb/reproduction_envs/s0/bin/python axis_run.py check "$ds" W2 0
done
tmux new-session -d -s o2axes13 "bash axis_launch.sh >controller.log 2>&1"
```

check 一次覆盖两个变体。验证真实批次的缺失视觉和 padding、有限梯度、状态转移参数更新，改变当前及未来观测不影响当前先验或过去输出。屏蔽事件后改变其他人的特征不会改变被测句的结果。2、3 卡按宿主机 UUID 隔离，启动前核对健康状态与资源。每个种子依次运行 W2、CPU 重载、W3、CPU 重载。核验运行退出、日志、全部轮数、首次峰值、训练配置及逐样本预测。使用仓库内 python experiments/o2_state/axis_report.py <结果目录> 重建汇总，输入包括 manifest.txt、jobs.txt、controller.log、logs/check_* 和 runs 下的 JSON。只发布汇总，不发布敏感数据或权重。

本次 GPU 3 在完成 W2 后可用显存不足。只终止了正在等待资源的三个任务，已完成的九次训练均保留。三个尚未启动的 MELD W3 作业复核进程与已存在产物后，由 finish_meld.sh 在同一服务器 GPU 1、tmux 会话 o2axes13m 上运行，未变更代码、数据或训练参数。

额外用 python experiments/o2_state/paired.py <结果目录> 按完整对话配对重采样 2000 次。每次各方法及种子复用相同对话权重，逐种子重算 WF1 与分组 ACC 再取平均差。百分位区间仅刻画固定检查点下的测试对话抽样差异，未涵盖选轮和重新训练不确定性。

## 两条 L 轴路径的依赖

在原服务器创建 paired_replay，复制 axis_replay.py，使用同一 CPU 环境分别执行 python axis_replay.py iemocap 和 python axis_replay.py meld。tmux o2pair13 仅重放已保存的 12 个峰值模型。同步 paired_replay 后执行 python experiments/o2_state/axis_pairs.py <结果目录>。

- W2_no_intra 在两层都禁用同人注意力，保留状态写入。W2_no_state 做相反干预。移除分支改变了推理分布，不能视为重训或独立贡献的精确分解。
- mixture 对两个独立模型的输出概率取等权平均。这与 L 轴内部的分支融合不同。
- oracle_shift 用真实转折分组选择 W3，其余选择 W2。oracle_correct 在 W3 正确时选它，其余选 W2。两项均使用真实标签，禁止作为可部署性能。后一项最大化逐句正确数，不保证 WF1 最优。
- flips 以 W2 为参照，报告切换到各方法后的纠正、破坏、净变化和分歧句数。首次发言单独统计。
