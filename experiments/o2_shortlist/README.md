# M 轴候选复查和第一层低秩对照

复用父提交 fd944b7 的 O2 实验快照。关联运行目录均在 biggpu 的 /data2/yb/multimodalERC，Python 环境为 /data2/yb/reproduction_envs/s0/bin/python。probe.py joint 和 probe.py kron 在 MM_Mixer_O2Shortlist_20261212 运行，PID 1939363 和 1939362，使用健康卡 2，读取 MM_Mixer_O2Axes_20261212 与 MM_Mixer_O2Operators_20261212。探针先校验 pickle 和检查点摘要、重放峰值预测，再逐项恢复参数，不连续叠加干预。joint 的 off 仅把新增的按头模态矩阵恢复为单位阵，原 M 与时间注意力都保留。Kron 的 off 将额外低秩项的输出矩阵置零。delta 为干预后减干预前，单位为 WF1 百分点。vs_o2_flips 始终比较未干预的模型和 O2。

K1 是第一层 Kron，第二层仍为 O2。第一层更新为 W V(x) + A U D(x)。A 只含六条非对角有向边，D 和 U 是无偏置的 256→8→256 投影。U 零初始化，A 及主路径遵循两层 Kron 的第一层初始化。两层仍使用原始缺失掩码。新增 4102 个参数，无额外损失。

在独立目录 MM_Mixer_O2Shortlist_20261212_K1 中使用 setup_k1.py、plan.json、../o2_operators/{stage,check}.py、../o2_axes/{prepare,run}.py 和 ../o2_residual_graph/launch_ier.py。运行 python setup_k1.py 与 CUDA_VISIBLE_DEVICES="" python check_k1.py。核验设备后运行 nohup python -u launch_ier.py >jobs.txt 2>&1 </dev/null & 。启动器只允许宿主机 2 和 3 的指定 UUID。日志位于 logs，PID 见 launch.pid、jobs.txt。训练完成后在同目录使用本目录 probe.py 作为 probe_k1.py，绑定健康设备后运行 python probe_k1.py k1 >k1.csv。三份探针 CSV 与 K1 轻量结果放入 results/o2_shortlist，在仓库根目录执行 python experiments/o2_shortlist/report.py。
