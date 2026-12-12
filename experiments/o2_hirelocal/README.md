# IEMOCAP 层次重排和局部历史门控

保留两层 MLD，模型从每层的已掩码 Value 向量得到四个 64 维视角。以下是面向对话的简化改写，未复现视觉骨干。

- hire 借鉴 [Hire-MLP](https://arxiv.org/abs/2108.13341) 的局部与跨组重排。模态内部做四视角 GELU 残差混合，再按模态索引分别循环平移视角，第一层正移、第二层反移。在平移后的各视角分别做三模态混合并恢复顺序。原有有符号 M 也读取内部混合的输出。新增矩阵每层 16 + 36 个参数。
- localglobal 借鉴 [MAXIM](https://openaccess.thecvf.com/content/CVPR2022/papers/Tu_MAXIM_Multi-Axis_MLP_for_Image_Processing_CVPR_2022_paper.pdf) 的局部全局交互及交叉门控。L 是当前句的 M 更新，G 是各模态有效严格历史的均值经独立 3×3 混合的结果。使用 L + L⊙tanh(A G) + G⊙tanh(B L)，A、B 在四个视角间作用。每层新增 41 参数。缺失历史计为零。两组新增更新初始均为零。
- probe 的 all 关闭两层新增计算，layer1、layer2 分别只关一层，inner、outer 或 history_gate、local_gate 关闭对应项。delta 为同一检查点关闭后减开启前的 WF1。仅探测已训练模型的依赖。

## 复现

biggpu 目录 /data2/yb/multimodalERC/MM_Mixer_O2HireLocal_20261212，父提交 a3260d5，环境 /data2/yb/reproduction_envs/s0/bin/python。复制本目录脚本、plan.json、../o2_axes/{prepare,run}.py、../o2_residual_graph/launch_ier.py 到新空目录。依次执行 python stage.py 和 CUDA_VISIBLE_DEVICES="" python check.py。核实设备后运行 nohup python -u launch_ier.py >jobs.txt 2>&1 </dev/null & 。仅使用核验过的宿主 2 和 3。启动 PID 2078958，日志见 logs。

第一版独立探针少了加载权重语句，被预测一致性断言拦截，未使用该次结果。仓库 probe.py 对应服务器 probe_fixed.py。训练后运行 CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 python probe.py >probe.csv，重放核验后同步轻量记录到 results/o2_hirelocal，仓库根目录运行 python experiments/o2_hirelocal/report.py。
