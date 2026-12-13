# 三个 O2 教师蒸馏到单个 O2

冻结原始 O2 的种子 0、1、42 检查点，仅在原训练集按对话缓存三个教师在 eval 模式的等权平均概率。所有学生使用同一份缓存，温度 1。每个有效话语损失为 0.7 CE + 0.3 KL(教师均值 || 学生)。学生从头训练，仍有原始训练扰动。评估时仅加载单个学生，无辅助分类头。教师看过这些训练样本，软标签属于训练集内预测。教师和学生均按原记录的测试 WF1 峰值选轮，结果仅供探索。

使用 biggpu 原目录 /data2/yb/multimodalERC/O2_SeedKD_20261213。创建新目录，复制同级 MM_Mixer_DialogueCSS_BlockOrder_20261211 下的 code、source_commit.txt，将其 runs 软链接为 base。复制本目录的 kd.py、launch.sh 并新建空 logs 和 runs。先核实宿主机 GPU 2、3 的 UUID 和资源余量。

```bash
set -e
for ds in iemocap meld; do
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python kd.py cache "$ds" 0
done
tmux new-session -d -s seedkd13 'bash launch.sh >controller.log 2>&1'
```

cache 同时检查训练数据隔离、教师概率、损失梯度、padding 及评测时关闭软标签。launch 在各次训练完成后用原生 O2 严格加载并核对全部预测。在本地运行 python experiments/o2_seedkd/report.py <运行记录目录>，需同步 jobs.txt、manifest.txt、controller.log、两份数据集缓存摘要 JSON、logs/check_* 和 runs 下的配置、逐轮记录及峰值指标。

[逐种子结果](../../results/o2_seedkd/scores.csv)

## 单教师对照

[结果](../../results/o2_singlekd/README.md)。对每个学生仅使用与其种子相同的原始 O2 教师。其余超参数、训练集及评测方式相同。教师已冻结，学生按相同种子从头初始化。三教师包含该同种子教师。本设计只检验加入另外两位教师的边际效果，不区分教师数量与教师身份。

在 biggpu 使用独立目录 /data2/yb/multimodalERC/O2_SingleKD_20261213，复制 kd.py、single.sh、single_report.py。将前述三教师运行目录链接为 multi，复制其中 code 和 source_commit.txt，链接原 O2 的 runs 为 base。确认宿主机 GPU 2、3 资源后启动。

```bash
for s in s0 s1 s42; do
  mkdir -p "$s"/{logs,runs}
  (cd "$s" && ln -s ../{base,code,source_commit.txt,kd.py} .)
done
tmux new-session -d -s singlekd13 'bash single.sh >controller.log 2>&1'
# 等待 controller.log 写入 complete 后执行
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python single_report.py
```

每个种子独立生成训练缓存。原三教师运行的 kd.py 见提交 170cb22，本版默认 cache 路径保留三个教师。报告按对话顺序和标签对齐后统计预测翻转。所有样本明细和模型权重仅保留在实验机。
