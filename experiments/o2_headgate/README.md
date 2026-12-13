# 短程注意力头历史项的因果调制

[冻结干预](../../results/o2_heads/README.md) · [重训结果](../../results/o2_headgate/README.md)

O2 两层均只调整 H7–8，在原注意力 dropout 后从短程头输出中扣除当前句的 Value 项得到历史部分。将这部分乘以 g 后加回原输出，即历史倍率 1+g。当前句直接项保持原值，同人和异人轨道共享倍率。首句没有历史，干预不改变其输出。

- static 每层 g=0.5 tanh(b)，总计增加 2 个参数。
- dynamic 每层 g=0.5 tanh(b + w·(xᵢ ⊙ xᵢ₋₁)/√256)，总计增加 514 个参数。x 为当前层 L 轴归一化并掩码后的模态槽，上一轮同槽缺失时退回偏置。权重跨模态共享。初始化均为零，训练使用原 CE，真实标签变化仅用于事后分析。

四折、种子 0/1/42。沿用 O2 固定第 20 轮为主，验证峰值及前后窗口作补充，相同输入、划分和训练预算。groups.csv 记录相邻两轮该槽都有效时的倍率，AUC 用高倍率预测标签延续，按层、槽、种子、折独立计算。amplitude.csv 仅在冻结动态模型后，将 g 乘以指定因子再限幅至 ±0.5，正负相反用于判断方向。它不能替代重训。

biggpu 路径 /data2/yb/multimodalERC/MM_Mixer_O2HeadGate_20261213，父提交 dba807a，环境 /data2/yb/reproduction_envs/s0/bin/python，宿主机 GPU 0–3 逐个 UUID 核验，PID 3839731，日志 logs/。复制本目录脚本及 plan.json、../o2_general/setup_cv.py、../o2_axes/prepare.py、../o2_wide/stage.py 至同级新目录，保留 prepare.base 原始快照。执行 python setup_gate.py 和 CUDA_VISIBLE_DEVICES="" python check.py，之后 nohup python -u launch.py >jobs.txt 2>&1 </dev/null &。结束后在核验过的宿主机 GPU 2 上运行 python analyze.py 和 python amplitude.py，保留检查点与逐条预测在服务器。同步轻量记录，在仓库根运行 python experiments/o2_headgate/report.py。
