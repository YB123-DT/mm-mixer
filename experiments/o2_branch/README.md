# O2 的均值与差异传播

在第 1、2 层 M 轴分别取有效模态 Value 的均值 μ 和偏差 d_j = u_j − μ。自身项保持 w_ii u_i。目标 i 收到的跨模态更新为

    Σ_{j≠i,有效} [ w_ij μ + q_ij f(d_j) ]

缺失目标保持零。均值包括有效目标自身，因此均值支路也含自身信息。同一个目标接收的均值消息相同，三模态齐全时只有该行的非对角系数之和有效。不能把 μ 直接解释为共同情绪证据，或把 d 当作干扰。

每层 q 的六个非对角元素从原矩阵复制，无额外随机初始化。训练入口在冻结的 O2 代码副本上打补丁。原返回值 route 只表示 w，做解释需要同时读取 detail。

|模式|差异变换 f|梯度|
|---|---|---|
|linear|恒等|原 CE|
|shrink|逐通道软阈值，阈值为当句有效 u 的 RMS × 0.25|原 CE|
|project|同 shrink|两支各自投影|

所有模态都有效、掩码固定时，linear 可合并为一个静态线性映射。它用于控制优化参数化。linear 的初始输出等价 O2，另两组等价原 Graph。check.py 覆盖所有八种有效组合、对角项保护、反向和优化器更新。

## 梯度

复用 [M 轴训练审计](../o2_mgrad/README.md) 的文本遮挡分组和投影公式。对每层的 w 非对角六维和 q 六维各自求纠正组与改错组梯度。在 project 中仅冲突时对称投影后恢复该六维向量的总梯度范数，不动对角项，之后仍执行全局梯度裁剪及 AdamW。其余两组只记录候选投影。没有对 Value 本身做投影。

diagnostics.jsonl 每批前四列含义同原审计，随后依次为第一层均值、第一层差异、第二层均值、第二层差异各八列。gradients.csv 按批次等权，冲突指两组梯度余弦小于零，adverse 指与至少一组余弦小于 −0.0001。candidate 是投影候选，adam 是实际下降步。零向量余弦计零。

probe.py 在 eval 模式以训练集求全量分组梯度。O2 和 Graph 的 w 与 q 临时解绑定但同值，先核对测试预测完全一致。另将新模型的 q 替换为 w 的非对角元素，在其他权重不动的条件下重算测试预测，tied_delta 为替换后减替换前的 WF1。该操作不能代替从头训练。

## 复现位置

biggpu 上 /data2/yb/multimodalERC/MM_Mixer_O2Branch_20261212，环境 /data2/yb/reproduction_envs/s0/bin/python。使用原 O2 和 Graph 存档，父提交 575e39f。新空目录复制本目录的 py 和 plan.json、../o2_mgrad/{stage,surgery}.py、../o2_axes/{prepare,run}.py 及 ../o2_residual_graph/launch_ier.py。检查 manifest.txt 对应的训练脚本摘要。

运行 python setup_branch.py 和 CUDA_VISIBLE_DEVICES="" python check.py。核实设备后运行 nohup python -u launch_ier.py >jobs.txt 2>&1 </dev/null & 。启动器仅使用宿主机 2、3，按 UUID 和余量检查。日志在 logs，PID 见 launch.pid、jobs.txt。

创建 probe 子目录，在核实可用的设备 2 上运行 CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 python probe.py。可先检查历史基线，全部训练完成后补跑缺项。将 probe、runs 中的汇总文件和诊断同步到 results/o2_branch，仓库根目录运行 python experiments/o2_branch/report.py。
