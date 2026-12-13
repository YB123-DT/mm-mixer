# IEMOCAP 二次蒸馏

[分组与评分](../../results/o2_generations/README.md) · [第一代](../../results/o2_kd_count/iemocap/scores.csv)

G0 为原始 O2。G1 是已保存的一代学生。冻结 G1 后，在 eval 模式对训练集生成新的软标签，不混入 G0 的预测。G2 按相同学生种子从头初始化，使用 0.7 CE 加 0.3 KL，温度 1，100 轮。所有阶段沿用同一测试集峰值选轮，教师选择也间接利用测试集，因而结果仅供探索。每份学生独立推理。

同种子单教师按 0、1、42 各自传递。双教师固定三种组合 P01 (0,1)、P02 (0,42)、P12 (1,42)。例如 P12 的 G2 教师是 P12 第一代中学生种子 1 和 42 的模型，G2 学生依然都跑 0、1、42。T3 使用三个 T3 第一代学生。各阶段的教师数量和身份规则相同。汇总双教师时，先按学生种子对三种配对取均值。两个阶段都报告最后十轮 WF1 平均值作为补充。

在 biggpu 的 /data2/yb/multimodalERC/O2_IterKD_20261213 运行。初次单教师种子 1 和 42 缺少种子 0 的路径，缓存准备退出。初次并行多教师任务随之中断，均未进入报告。修复缓存的种子读取和队列退出处理后，单教师种子 1 和 42 从头运行于 retry，四组多教师全部从头运行于 multi_retry。保留成功完成的 S0。首次单教师使用上版 kd.py，种子 0 与修复后的选择相同。各组的任务、原始代码摘要和来源见 audit.json。

## 从独立空目录复跑

复制 kd.py、generations.py、generations.sh、generation_report.py。以下命令使用与原实验相同的父目录，启动前核对 GPU 资源与 UUID。训练缓存、预测和模型均留在服务器。

```bash
ln -s ../O2_SingleKD_20261213 source
ln -s ../O2_KDCountI_20261213 pairs
cp -r source/code source/source_commit.txt .
mkdir logs
tmux new-session -d -s o2iterkd13 'bash generations.sh >controller.log 2>&1'
# controller.log 显示 complete 后执行
CUDA_VISIBLE_DEVICES="" PYTHONPATH=code OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python generation_report.py
```
