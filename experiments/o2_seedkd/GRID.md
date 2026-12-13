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

## 扩展网格与顺序执行

在 biggpu 的 /data2/yb/multimodalERC/O2_KDHigh_20261213 使用 grid_sequence.sh。GRID_EXTEND=1 增加 λ=0.8、0.9、1.0。IEMOCAP 的 20 组已有记录从 previous 读取，复核 60 个配置、预测、分数和重载日志，新增 45 次。核对完成后再启动 MELD，复用 T=1、λ=0.3 的三次基线并重载，新增 102 次。MELD 合并 train/dev，11098 条训练话语，50 轮，32 段对话一批，学习率 6.25e-5，Cosine，Dropout 0.4，模态 Dropout 0。每个数据集单独拟合教师，同一数据集只用原始三个 O2 教师。λ=1 时真实标签的训练损失系数为零，监督仍来自使用标签训练的教师。选轮和评测仍使用真实标签。

在原父目录中的新空目录中放入 grid_sequence.sh、kd.py、grid.py、grid_launch.py、grid_report.py。先核实 0–3 号宿主机卡的 UUID 和资源。原始 O2_KDGrid_20261213 已完成且不可覆盖。按下列方式设置独立输出目录。

```bash
for ds in iemocap meld; do
  mkdir -p "$ds/logs"
  cp kd.py grid.py grid_launch.py grid_report.py "$ds/"
  (
    cd "$ds"
    ln -s ../../O2_SingleKD_20261213 source
    ln -s source/base base
    ln -s source/multi original
    cp -r source/code source/source_commit.txt .
  )
done
ln -s ../../O2_KDGrid_20261213 iemocap/previous
ln -s previous/train_T3.pt iemocap/train_T3.pt
ln -s source/evidence/meld_train.pt meld/train_T3.pt
tmux new-session -d -s kdhigh13 'bash grid_sequence.sh >sequence.log 2>&1'
```

完成时 sequence.log 应包含两个数据集的 verified，完整结果在各自的 report 目录。检查点和话语预测仅保存在服务器。
