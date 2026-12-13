# IEMOCAP 第一代 O2 蒸馏网格

[结果](../../results/o2_kd_grid/README.md) · [目标生成](grid.py) · [调度](grid_launch.py) · [核验](grid_report.py)

三位冻结教师为原始 O2 种子 0、1、42。仅用训练集的 5810 句生成目标。复核三个独立概率缓存、原始三教师平均概率和训练标签顺序。对每位教师取 softmax(log(p)/T) 后等权平均，T=1 时直接复用原始平均概率。仅调整教师端，学生端温度为 1，损失为 (1−λ)CE + λ KL(q || p_student)，无额外温度平方倍数。T 为 0.5、0.75、1、1.5、2，λ 为 0.1、0.3、0.5、0.7。列名 alpha 表示 λ。

每组在学生种子 0、1、42 下从头训练。T=1、λ=0.3 复用原三次训练并重新独立加载。其余 57 次均使用相同 O2、输入向量、因果掩码、学习率 5e-4、32 段对话一批、100 轮余弦调度、Dropout 0.5、模态 Dropout 0.1。推理仅运行一个学生。教师和学生均保留旧的测试集峰值选轮，重复使用测试集会导致乐观偏差。末十轮平均值作为训练后期表现的补充，同样来自测试集。

## 运行

biggpu 的 /data2/yb/multimodalERC/O2_KDGrid_20261213。将 kd.py、grid.py、grid_launch.py、grid_report.py 复制到同一父目录下的空目录。先检查 GPU UUID、空闲显存与已有任务。进程仅可见分配的单个设备，按 0、1、2、3 号物理卡的空闲显存发起训练。源码快照、软标签缓存和预测保留在实验机。

```bash
ln -s ../O2_SingleKD_20261213 source
ln -s source/base base
ln -s source/multi original
ln -s ../O2_IterKD_20261213/diversity/train_T3.pt .
cp -r source/code source/source_commit.txt .
mkdir logs
tmux new-session -d -s kdgrid13 'CUDA_VISIBLE_DEVICES= PYTHONPATH=code OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python grid_launch.py >controller.log 2>&1'
# controller.log 末行 complete 后执行
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python grid_report.py
```
