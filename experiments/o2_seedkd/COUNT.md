# MELD 教师数量对照

仅改变教师集合。保留 O2 的原 CSS 特征、合并 train/dev、50 轮、32 段对话一批、学习率 6.25e-5、Cosine、Dropout 0.4、模态 Dropout 0、无类别权重。训练时教师只为训练集生成平均概率，学生用 0.7 CE 加 0.3 KL，温度 1。每组学生种子 0、1、42 独立从头训练，推理只跑单个学生。教师和学生全部使用历史测试峰值协议，结果仅作探索。

教师池的原种子 0、1、42 之外，固定增加 43、44，不按分数筛选。二教师遍历原三位教师的三个配对。四教师对原三位分别加 43 或 44。五教师全部使用。一教师为同种子匹配，仅作参考。三教师复用原结果，并从独立缓存逐句复核平均概率。数量比较同时受教师身份影响，尤其四、五教师组。按数量先对同一学生种子的各组等权平均，再对三个学生种子求均值和样本标准差。

## 复算

在 biggpu 的 /data2/yb/multimodalERC/O2_KDCount_20261213 完成。复制本目录 kd.py 和 count_*.py、count_*.sh 至同一父目录下的新空目录，先核实 0–3 卡 UUID 和可用显存。原始数据和权重只保留在服务器。

```bash
ln -s ../O2_SingleKD_20261213 source
cp -r source/code source/source_commit.txt .
mkdir base logs
ln -s ../../O2_SeedKD_20261213/base/meld_O2_seed{0,1,42} base/
ln -s ../O2_SingleKD_20261213/s{0,1,42} .
tmux new-session -d -s kdcount13 'bash count_teacher.sh >teacher.log 2>&1'
tmux new-session -d -s kdcountstudents13 'bash count_launch.sh >students.log 2>&1'
# students.log 最后一行显示 complete 后执行
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python count_report.py
```

## IEMOCAP 主分析

biggpu 的 /data2/yb/multimodalERC/O2_KDCountI_20261213。按相同教师与学生组合复核。学习率 5e-4，Dropout 0.5，模态 Dropout 0.1，100 轮。旧 43、44 号 O2 存档代码哈希与当前记录不同，两位教师以现有 O2 代码和同一协议重训。使用独立空目录运行 bash count_iemocap.sh 生成脚本副本，然后在 iemocap_scripts 下执行上面的运行步骤。base 链接使用 iemocap_O2_seed 前缀，tmux 会话名使用 kdcounti13、kdcountistudents13。测试峰值不作为独立泛化估计。
