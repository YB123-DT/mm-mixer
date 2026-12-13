# O2 说话人状态更新实验

这是一步状态预测与观测修正的试验。保留完整 O2，用一个 64 维分支给分类分数加残差。未加入动作、规划或未来多步生成。

当前观测 x 取第一层 M 之后、第一层 L 之前的三模态向量，经过拼接、线性投影、LayerNorm 和 tanh。设同一说话人上次发言位置为 p，事件 e 是 (p,t) 内各句观测的均值。无间隔发言时先验保持上一状态。其他情况下，更新为

```text
r = sigmoid(Wr e)
prior = (1-r) * state[p] + r * tanh(Wv e)
g = sigmoid(Wg [x,e] + b)
state[t] = (1-g) * prior + g * x
logits = O2_logits + Wc state[t]
```

乘法按通道进行。Wc 初始化为零。首次发言的状态为 x，主分类器保持 O2 输出。每个说话人独立递推，通过仿射变换组合并行求值。先验只读取说话人标记和之前的观测。既有 O2 下游因果约束保持不变，未验证上游预提取过程。

训练损失为主分类 CE 加 0.1 倍先验情绪 CE，后者只覆盖非首次发言。无真实历史标签输入。其他参数沿用各自 O2，包括 MELD 合并 train 和 dev。原测试峰值仅作探索比较，不是独立验证集选轮。no_events 和 no_correction 都是同权重推理干预，分别只关闭状态分支的事件转移和最终残差。前者不关闭 O2 主干的对话注意力。repeat 直接使用本次完整模型在说话人上一次发言时的预测。

## 复现记录

biggpu 上的 /data2/yb/multimodalERC/O2_state_20261213 使用原始 BlockOrder 冻结版本 d4c2d7314da329a0ea53e988c7dada116fca7195 的 dialogue_mixer，逐文件校验原训练配置中的哈希。新建隔离目录，包含 code/dialogue_mixer、source_commit.txt、空 runs 和 logs。base 指向同级 MM_Mixer_DialogueCSS_BlockOrder_20261211/runs。复制本目录 run.py、speaker_state.py、verify.py 和两个 shell 文件。在两套数据各执行一次检查。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code /data2/yb/reproduction_envs/s0/bin/python run.py check iemocap 0
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code /data2/yb/reproduction_envs/s0/bin/python run.py check meld 0
```

检查原始等价性、递推、缺脸、padding、两次反向更新和当前及未来输入扰动。核对健康 GPU UUID 与显存后执行 tmux 会话 o2state13 的 bash launch.sh，再启动 o2verify13 的 bash verify.sh 等待训练完成并执行 CPU 重载。训练脚本使用宿主机 2、3 卡，按 UUID 隔离。核对 controller.log 和 check.log 后，从仓库运行 python experiments/o2_state/report.py <同步的实验目录>。需要 jobs.txt、manifest.txt、logs/verify_*、runs 下的 JSON。每次重新训练使用新目录。权重与逐句预测保存在服务器。
