# IEMOCAP 的跨代软标签

[结果](../../results/o2_kd_temperature/README.md) · [基线](GENERATIONS.md)

复用 T3 的 D0（原始三个 G0 教师训练 G1 学生）、D1（三个 G1 教师训练 G2 学生）。每个新学生按种子 0、1、42 从头训练，保持 O2、100 轮和原始超参数。固定 0.7 CE + 0.3 KL。只调整教师软标签，学生温度为 1，不乘温度平方。推理均为单学生。全部沿用测试峰值选轮，结果仅供探索。

D2、D3、D4 分别对三个 G1 教师的训练概率做 softmax(log(p)/T)，然后等权平均。D2 用 1.5，D3 用 2，D4 在 [1,10] 内二分，使合并概率在 5810 个训练样本上的平均熵等于 D0。熵使用自然对数。仅匹配一个全局平均值，未逐样本匹配。D5 用原温度下 D0、D1 软标签等权平均，等价于六个教师各占六分之一。各模式用相同数据顺序，核对训练标签、两代原始缓存、权重摘要和平均概率。

在 biggpu 的 /data2/yb/multimodalERC/O2_KDTemp_20261213 执行。复跑时在同一父目录的空目录中放入 kd.py、temperature.py、temperature.sh、temperature_report.py。启动前核实宿主机 0–3 的 GPU UUID、余量和运行任务。每个实验只向进程暴露一张卡。

```bash
ln -s ../O2_IterKD_20261213 prior
ln -s prior/source/base base
cp -r prior/code prior/source_commit.txt .
mkdir logs
tmux new-session -d -s kdtemp13 'bash temperature.sh >controller.log 2>&1'
# controller.log 末行显示 complete 后执行
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python temperature_report.py
```
