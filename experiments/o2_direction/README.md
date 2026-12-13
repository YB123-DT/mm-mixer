# O2 的时间方向对照

[验证结果](../../results/o2_direction/README.md)

复用 o2_general 的因果 baseline。bi 移除因果掩码，在每个说话人关系内统一归一化。split 保持同一套 QKV、距离衰减和关系输出投影，分别对 j≤i、j>i 做掩码 softmax。每层为当前槽归一化后的 256 维向量增加一个 256→2 的线性层，两个 sigmoid 输出分别控制同人和异人关系的历史侧权重，跨头共享。参数零初始化，双侧都有键时初始各占一半，单侧为空时另一侧独占，两侧都空时消息为零。加权后使用原注意力 dropout、原说话人门控和残差。两个 Block 合计增加 1,028 个参数。对照检验分侧归一化和门控的组合效果。

前四场轮流验证。保留原种子 0、1、42，100 轮，32 段对话，学习率 5e−4，余弦调度，CE。以第 20 轮 WF1 为主，另看验证峰值、15–25 轮、末十轮。三组均有验证峰值逐句预测。旧因果基线缺少固定轮逐句预测，因此固定轮的分组只比较两个双向模型。shift 和 same 按相邻保留话语的真实标签是否变化定义，排除首句，可能跨说话人。

## 运行

biggpu，/data2/yb/multimodalERC/MM_Mixer_O2Direction_20261213，环境 /data2/yb/reproduction_envs/s0/bin/python，父提交 74daff7，宿主机 GPU 0–3 按 UUID 校验，调度进程 3823133，日志 logs/。复制本目录脚本、plan.json、../o2_general/setup_cv.py、../o2_wide/stage.py、../o2_axes/prepare.py 到同级新目录。依赖 prepare.base 原始快照及相邻的 MM_Mixer_O2General_20261212 预测文件。执行

```bash
python setup_direction.py
CUDA_VISIBLE_DEVICES="" python check.py
nohup python -u launch.py >jobs.txt 2>&1 </dev/null &
```

完成后用 CUDA_VISIBLE_DEVICES="" python groups.py 汇总预测，保留权重及逐句输出在服务器。同步轻量记录，在仓库根运行 python experiments/o2_direction/report.py 核验并汇总。

## 固定轮复核

两种双向版本相对因果基线的固定轮、峰值均值均提高且固定轮赢三折，故在同一目录执行 python confirm.py 后进入 confirm/，用 nohup python -u launch.py >jobs.txt 2>&1 </dev/null & 启动，进程 3828922。120 段重训，沿用 100 轮余弦调度，在第 20 轮停止。前 19 轮仅创建评估迭代器以保持随机流，不读取评估批次。复核原始 config 顶层 selection 继承旧模板 strict_peak_dev_wf1，实际执行以 training.selection=fixed20、confirm.py 和 history 为准，只有第 20 轮计算指标，再重载检查。同一时期的因果基线直接读取原记录第 20 轮。Ses05 过去多次查看，不能视为全新独立测试。
