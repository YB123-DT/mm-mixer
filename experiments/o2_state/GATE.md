# W4 逐话语、逐模态的 L 轴门控

[W2/W3 协议](AXES.md) · [模型](axis.py) · [结果](../../results/o2_gate/README.md)

W4 保留 W2 的同说话人注意力 A 和状态写入 S。每层用一个在三个模态间共享的线性层对该槽的归一化输入 x、A 与 S 的拼接打分。每个话语、每个模态输出一个标量 g，全部通道共用。

```
g = sigmoid(Linear([x,A,S]))
H' = mask * (H + Dropout(2*(1-g)*A + 2*g*S))
```

两层各增加 769 个参数，线性层权重和偏置全部初始化为零。首次发言没有自己的历史，g 强制为 0.5 且 S 为零。两个分支的实际贡献还取决于各自的向量大小和方向。g 是分配系数，无法直接解释为概率或分支贡献率。训练和监督均沿用 W2。动态门控是相对 W2 唯一的模型改动。

## 运行和核验

在 biggpu 上的 /data2/yb/multimodalERC/O2_state_gate_20261213，复制原 BlockOrder 的 code、source_commit.txt 并按 W2 流程设置 base 软链接和空 runs、logs 目录。复制 axis.py、axis_run.py、speaker_state.py、gate_launch.sh、gate_replay.py、gate_check.sh。宿主机 GPU 2、3 通过 UUID 分配，先检查健康和余量。不要覆盖已存在的实验目录。

```bash
for ds in iemocap meld; do
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=code /data2/yb/reproduction_envs/s0/bin/python axis_run.py check "$ds" W4 0
done
tmux new-session -d -s o2gate13 "bash gate_launch.sh >controller.log 2>&1"
tmux new-session -d -s o2gateverify13 "bash gate_check.sh >check.log 2>&1"
```

真实批次核验 W2 与 W4 初始 logits 完全相同、两层门控权重可更新、padding、缺失模态、未来扰动及屏蔽事件。核对原始代码和 pickle 哈希、训练参数、轮数、首个峰值、重载后预测和独立脚本重放。使用 python experiments/o2_state/gate_report.py <W4 结果目录> <W2/W3 结果目录> 生成汇总，W4 需同步 manifest.txt、controller.log、check.log、jobs.txt、logs/check_*、logs/gate_* 和 runs 下 JSON，W2 需原始运行记录。

## 推理干预

- equal 固定所有 g 为 0.5，恢复相同权重下的直接相加。
- fixed 在训练集以 eval 模式运行动态模型，只统计有历史且模态可用的位置，分层、分模态求平均 g；推理时两层同时改为对应常数。
- no_events 关闭事件转移，仍让门控适应新输入。no_state 去掉整个状态写入，按原尺度保留同人注意力。
- W2、O2 是从头训练的对照。其余均为同一个 W4 检查点的推理干预，不等同于移除分支后重训。
- state_share.csv 的 shift 和 stay 来自事后按同一说话人前一次真实标签分组的平均 g，不参与门控决策。W4_minus_mode 区间采用固定检查点下的配对对话重采样 2000 次，同一抽样覆盖全部种子。所有模型按测试集峰值探索，未做独立验证集选轮。
