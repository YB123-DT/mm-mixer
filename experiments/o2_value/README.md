# M 轴独立 Value 投影

只改 IEMOCAP 两层 O2 的 M 轴。原 Graph 作为 G0。相同掩码下，令 x 为 LayerNorm 后的输入，u = V₀(x)，v = V₁(x)。横线表示当前句可用槽位的均值。对有效目标 i 计算

    更新_i = w_ii u_i + Σ_{j≠i,有效} [ w_ij mean(u) + q_ij shrink(v_j − mean(v)) ]

shrink 的软阈值为 0.25 倍有效 v 的 RMS。差异投影无偏置，因此先投影再中心化等价于先中心化再投影。自身项与均值共享 V₀。均值包含目标本身。其他残差、dropout、分类器和训练损失不变。

|方案|V₁|q|来源|
|---|---|---|---|
|G0 graph|共享 V₀|共享 w|o2_residual_graph|
|shrink|共享 V₀|独立|o2_branch|
|G1|独立|共享 w|本次训练|
|G2|独立|独立|本次训练|

每层 V₁ 从 V₀ 复制，独立 q 从 w 的六个非对角元素复制。无新增随机初始化。检查全部八种掩码、初始 Graph 等价性、缺失槽置零、梯度与独立更新。返回的 route 仅表示 w，G2 另读 detail。

## 诊断定义

复用 [训练梯度审计](../o2_mgrad/README.md) 的同模型遮挡分组。R 表示遮掉全段音视频时判错、原输入判对，H 表示相反。训练时两次前向共用随机状态。无梯度投影干预。每批诊断前四个计数之后依次是第一层 V₀、第一层 V₁、第二层 V₀、第二层 V₁ 的八个审计字段。候选投影字段仅为记录。gradients.csv 中 conflict 是两组余弦小于零的批次百分比，adam_adverse 是实际下降步与任一组余弦低于 −0.0001 的批次百分比。

probe.py 关闭 dropout，用训练集全部有效话语按组累加梯度。G0 仅在诊断时临时复制 V₁ 以便分别求导，先核对测试集预测。scores.csv 中 main、diff 是同投影的 R 与 H 余弦。between 是同组的两个投影梯度余弦，在 G0 衡量共享参数上两分支是否冲突，分开训练后仅作方向比较。数值 1 和 2 为层号。gap 为两投影的差范数除以 V₀ 范数。

测试集冻结干预仅将 V₁ 权重换成 V₀，不改路由。tied_delta 为重绑后减原始 WF1，rescued 为独立投影正确而重绑错误的数量，harmed 相反。对照用历史 Test 峰值，结论为探索性。未在 MELD 运行。

## 复现

biggpu 目录 /data2/yb/multimodalERC/MM_Mixer_O2BranchValue_20261212，环境 /data2/yb/reproduction_envs/s0/bin/python。父提交 13b8ec8。新目录复制本目录脚本和 plan.json，以及 ../o2_axes/{prepare,run}.py、../o2_mgrad/{stage,surgery}.py、../o2_residual_graph/launch_ier.py。依赖 prepare.base 和同级的 MM_Mixer_O2ResidualGraph_20261212 原始快照。训练文件摘要见 manifest.txt。

运行 python setup_value.py 和 CUDA_VISIBLE_DEVICES="" python check.py。核对可用设备后运行 nohup python -u launch_ier.py >jobs.txt 2>&1 </dev/null & 。启动器按宿主机 2、3 的 UUID 及余量限制设备。日志在 logs，PID 见 launch.pid、jobs.txt。训练结束后创建 probe 目录，在已核实的 GPU 2 上运行 CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 python probe.py。同步轻量结果到 results/o2_value，再从仓库根目录运行 python experiments/o2_value/report.py。
