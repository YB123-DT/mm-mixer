# 第五折 100 轮重跑

[结果](../../results/o2_csskd_ses05/README.md) · [CSS 软蒸馏实现与来源](../o2_csskd/README.md)

原 O2 源码和训练脚本取自 biggpu 的 MM_Mixer_DialogueCSS_BlockOrder_20261211，校验 SHA256 后只给四个 CSS 方案添加训练分支。原 O2 的损失路径不变。五种设置均从头训练，保留原输入、因果 M→L→D 两层、100 轮余弦、学习率 5e−4、batch 32 段和种子 0、1、42。仅 Ses01–04 训练、Ses05 评估。原始配置 train_ids 和 test_ids 为 null，表示使用 pickle 默认列表。重跑显式传入原配置记录的实际顺序，逐条核对。此前固定轮复核使用同一余弦时间表但到第 20 轮停止。本次保存每轮结果，复核第 20 轮及历史口径下首次达到最高测试 WF1 的轮次，峰值仅用于历史探索性比较。

biggpu 路径 /data2/yb/multimodalERC/MM_Mixer_O2CSSKD_Ses05_20261213，父提交 8b217e9。首次启动在检查空的默认 ID 参数时全部退出，未进入训练，日志在 preflight/。修正后进程 3871532，宿主机 GPU 0–3 逐次核验 UUID，日志在 logs/。将本目录脚本和 plan.json、../o2_csskd/distill.py、../o2_axes/prepare.py 复制到同级新目录，依赖原 O2 快照及同级 MM_Mixer_O2CSSKD_20261213 的 distill.py。

用 /data2/yb/reproduction_envs/s0/bin/python 依次执行 python setup.py、CUDA_VISIBLE_DEVICES="" python check.py、nohup python -u launch.py >jobs.txt 2>&1 </dev/null &。仅同步轻量结果后在仓库根运行 python experiments/o2_csskd_ses05/report.py。配置中 distillation 记录各变体生效的训练目标，原通用损失的 class_weight 仅用于 baseline。
