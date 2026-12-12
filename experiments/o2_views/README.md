# 四视角实验复现

biggpu 目录 /data2/yb/multimodalERC/MM_Mixer_O2Views_20261212，环境 /data2/yb/reproduction_envs/s0/bin/python，父提交 f3b7e20。复用原始 O2 CSS 配方和快照。复制本目录脚本及 plan.json、../o2_axes/{prepare,run}.py、../o2_residual_graph/launch_ier.py 到独立目录。运行 python stage.py 与 CUDA_VISIBLE_DEVICES="" python check.py。初始完整输出、八种掩码、参数更新和因果性检查通过。返回路由为 12×12，下游读取路由时注意维度变化。

核对设备后运行 nohup python -u launch_ier.py >jobs.txt 2>&1 </dev/null & 。启动器绑定健康卡 2、3 UUID。PID 2048993，日志目录 logs。训练后在核验过的 GPU 2 上运行 CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 python probe.py >probe.csv。同步轻量结果至 results/o2_views 后在仓库根运行 python experiments/o2_views/report.py。

probe.csv 的 delta 为冻结干预后减原模型 WF1。tie 是四个视角的同视角权重取平均，off 仅关闭所有跨视角边，within_off 和 between_off 分别只关闭同模态或跨模态的跨视角边。所有条件都保留同视角路由。
