# O2 蒸馏监督拆分

[均值](summary.csv) · [逐种子与峰值轮次](scores.csv) · [逐类](classes.csv) · [运行记录](audit.json) · [代码](../../experiments/o2_seedkd/parts.py)

两个数据集各三个种子 0、1、42。复用 K0–K2，新增 30 次训练、2250 轮，均通过原生 O2 独立重载、逐句预测和 WF1 复算。三种子按各自测试峰值汇总，± 为样本标准差。教师和学生的测试选轮有偏，结果仅供探索。

|模式|IEMOCAP WF1|MELD WF1|
|---|---:|---:|
|K0 普通 CE|71.84 ± 0.19|66.35 ± 0.10|
|K1 同种子单教师|72.36 ± 0.46|66.47 ± 0.30|
|K2 三教师等权|72.73 ± 0.71|66.40 ± 0.28|
|K3 标签平滑 0.1|71.27 ± 0.67|66.33 ± 0.11|
|K4 真实类别概率加权|72.63 ± 0.67|66.42 ± 0.22|
|K5 仅保留正确教师|71.76 ± 0.51|66.36 ± 0.13|
|K6T 仅目标类项|72.58 ± 0.37|66.36 ± 0.18|
|K6N 仅非目标类项|71.71 ± 0.32|66.43 ± 0.07|

IEMOCAP 的 K6T 三种子均超过 K0，且其中两个超过 K2。K2 相对 K6T 的均值优势主要来自 seed 42。MELD 的 K6N 相对 K0 三次均有小幅提升。没有一个新方案同时超过两个数据集各自已有最佳均值。

## 监督定义

K3 的损失取 0.9 CE + 0.1 KL(均匀分布 || 学生)，梯度等价于 PyTorch label smoothing 0.1。其他蒸馏方案使用 0.7 CE + 0.3 蒸馏项，温度 1。K4 的权重正比于各教师的真类概率。K5 对判对教师等权平均，全部判错时用独热目标，IEMOCAP 133/5810、MELD 2277/11098 个训练样本回退。

记 q 为三教师平均概率，p 为学生概率，y 为真类。两项在真实批次上已验证损失和梯度可还原完整 KL。

- K6T 保留 KL((q_y,1−q_y) || (p_y,1−p_y))。
- K6N 保留 (1−q_y) KL(q_{非 y}/(1−q_y) || p_{非 y}/(1−p_y))。

两项均保留原始权重，未匹配梯度大小。K6N 会在教师高度确信真类时自然减弱。K3 仅验证一个平滑系数。全程保留相同模型、训练划分、优化配置和推理开销。

## 复现

biggpu 的 /data2/yb/multimodalERC/O2_KDParts_20261213。使用空目录，source 软链接到同级 O2_SingleKD_20261213，base 链接到 source/base，复制 source/code、source/source_commit.txt 和本仓库 experiments/o2_seedkd 下的 kd.py、parts.py、parts_launch.sh、parts_report.py。检查宿主机 0–3 卡余量和 UUID 后执行。原始预测和权重留在服务器。

```bash
mkdir logs
for m in K3 K4 K5 K6T K6N; do
  mkdir -p "$m/runs"
  (cd "$m" && ln -s ../{base,code,source_commit.txt} .)
done
py=/data2/yb/reproduction_envs/s0/bin/python
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 PYTHONPATH=code "$py" parts.py prepare >prepare.log 2>&1
tmux new-session -d -s kdparts13 'bash parts_launch.sh >controller.log 2>&1'
# controller.log 输出 complete 后执行
OPENBLAS_NUM_THREADS=1 "$py" parts_report.py
```
