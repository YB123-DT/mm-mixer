# O2 同说话人历史对照

沿用 O2 的冻结 CSS 向量、下游因果设置、训练划分及种子 0、1、42。MELD 合并 train 和 dev。历史峰值是测试集 WF1 首次最大值，结果仅用于探索。当前句指当前预提取向量，无法据此排除上游编码器已读入历史。

| 数据集 | 轮次 | 对话 batch | LR | Dropout | 模态 Dropout |
|---|---:|---:|---:|---:|---:|
| IEMOCAP | 100 | 32 | 0.0005 | 0.5 | 0.1 |
| MELD | 50 | 32 | 0.0000625 | 0.4 | 0 |

- O2 使用两层 M→L→D、拼接线性分类、普通 CE、cosine。
- self_only 加载同一 O2 峰值权重，两个 L 层都按长度为 1 的序列重新计算并替换输出。保留当前句自注意力和掩码，跨说话人分支无有效键。正常前向先核对整套测试预测，再用逐句独立前向验证干预。该干预改变了推理分布。
- no_L 从头训练两层 M→D，使用原生 MaskedTemporalIdentity，关闭 temporal_axis、temporal_upgrade、speaker_decoupling。每个种子独立选轮。去除 L 同时改变参数量与随机初始化序列。

[完整结果](history.csv) 中 rescued 和 harmed 均从所在行切换到完整 O2 的角度统计，依次为错转对和对转错的句数。除以对应组样本数即 PFR、NFR。old_rescued 和 old_harmed 限于转折样本，且错误一侧预测为前次情绪。HER 还包含两侧都错但错误类别改变的样本。首次发言只计入全量指标。

## 复核路径

biggpu 的 /data2/yb/multimodalERC/O2_shift_20261213 使用 tmux 会话 o2history13，运行 bash history_launch.sh。base 软链到同级 MM_Mixer_DialogueCSS_BlockOrder_20261211/runs，code 和 source_commit.txt 复制自该目录的上级，按各原始配置中的 SHA256 核验实际 Python 源文件及 pickle。新建 runs、logs、masked 三个空目录，每次另用新目录。执行前须核实宿主机 2、3 卡资源与 UUID。本次命令、时间、环境和核验结果见 history_audit.json。权重与预测留在原服务器。使用 python history_score.py <实验目录> 从 runs 和 masked 重算，读取当前仓库的原始 O2 预测和说话人记录。

## 结果解读

|数据集|模式|WF1|转折 ACC|延续 ACC|HER|
|---|---|---:|---:|---:|---:|
|IEMOCAP|O2|71.84|55.61|78.02|33.66|
|IEMOCAP|self_only|58.47|52.60|60.73|23.74|
|IEMOCAP|no_L|63.85|56.42|66.49|24.31|
|MELD|O2|66.35|60.62|73.25|15.52|
|MELD|self_only|65.34|61.05|68.80|13.26|
|MELD|no_L|65.60|61.02|70.46|14.49|

相对 no_L，O2 在两套数据全部种子上提高了延续准确率，也提高了误沿用率。转折准确率差距较小，IEMOCAP 的 seed 0 方向与另两次相反。IEMOCAP 内 self_only 的 HER 和转折准确率同时降低，单看 HER 可能把错误类型替换误判为纠错。比较时应同时看转折与延续准确率及逐句翻转。

## 推理时识别历史干扰

在 biggpu 原目录用 CPU 重放六份固定 O2 权重，核对完整与仅看当前句两种预测，未训练。仅在同对话、同说话人有前次发言且两路意见不同的句子上考虑切换。repeat 要求完整 O2 预测与它自身前次预测相同，confidence 要求仅当前句的最大 softmax 概率更大，both 同时要求两者。所有判断使用原 O2 历史预测，不递归改写。真标签仅用于评分。

[翻转结果](confidence.csv) 的 fixed 和 broken 表示从完整 O2 切换后纠正与破坏的句数。两条件同时满足时，三种子均净损失。[条件 AUROC](confidence_auc.csv) 仅在恰有一方正确时以两路置信度差预测仅当前句一方正确，平局计 0.5，不包含双方都错。两路未经单独校准，屏蔽历史有分布偏移。诊断无法排除其他阈值或特征有效。

在原实验目录新建 confidence，复制 confidence_replay.py 后用 CUDA_VISIBLE_DEVICES="" PYTHONPATH=code /data2/yb/reproduction_envs/s0/bin/python confidence_replay.py 分别传入 iemocap 和 meld。同步 confidence 到本地实验目录后执行 python confidence_score.py <实验目录>。标准输出按 confidence_auc.csv 的列顺序给出逐种子数据，confidence.csv 自动生成。
