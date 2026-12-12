# 第二层跨模态消息的因果差分

[结果](../../results/o2_diff/README.md) · [冻结干预](../../results/o2_speakerprobe/README.md)

保持 O2 的两层 M→L→D、分类头和训练配置不变。对第二层 M 的来源槽 n，先计算 u = Value(LN(h))，再从当前 u 减去本段对话该槽全部有效历史的均值，允许梯度流经均值。历史严格早于当前轮，过滤填充、缺失及训练时随机丢弃的模态。若当前说话人此前没有该槽有效记录，沿用原消息。历史均值包括双方说话人。自环、残差和第一层不变。audio 仅处理 A→T、A→V，all_edges 处理六条非对角边。这里 A 指经过第一层融合后的音频槽。

基线复用 results/o2_general 中的 baseline。每折同时核对模型配置、训练参数、输入 SHA256、训练与验证 ID。Ses01–04 轮流验证，种子 0、1、42。固定第 20 轮为主，补充验证峰值、15–25 轮均值和末十轮均值。沿用原筛选规则，固定轮和峰值均值都提高且固定轮至少赢三折才进入下一阶段。每个验证峰值严格重载，并关闭差分复测，verify.json 的 probe.all 表示关闭全部差分。

## 复现

biggpu 工作目录 /data2/yb/multimodalERC/MM_Mixer_O2Diff_20261212，环境 /data2/yb/reproduction_envs/s0/bin/python，父提交 64629f8。宿主机 GPU 0–3 按 UUID 复核，调度进程 3773040，日志 logs/。将本目录的启动脚本、测试和 plan.json 以及 ../o2_general/setup_cv.py、../o2_wide/stage.py、../o2_axes/prepare.py 复制到新目录，保留 prepare.base 指向的原 O2 代码和数据。依次执行

```bash
python setup_diff.py
CUDA_VISIBLE_DEVICES="" python check.py
nohup python -u launch.py >jobs.txt 2>&1 </dev/null &
```

同步轻量记录至 results/o2_diff 后从仓库根运行 python experiments/o2_diff/report.py。原始代码快照、数据、预测与权重留在服务器。
