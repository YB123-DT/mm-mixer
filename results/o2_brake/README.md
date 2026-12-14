# O2 无教师单阶段对照

[结果总表](summary.csv) · [训练](../../experiments/o2_brake/run.py) · [评测](../../experiments/o2_brake/eval.py)

固定原 O2 两层 M→L→D、标准 CE、三个种子 0/1/42。IEMOCAP Session 1–4 训练，5 测试，100 轮，学习率 5e-4，原模态失活 0.1。MELD 合并 train/dev 和 M3ED 原始 train 均训练 50 轮，学习率 6.25e-5，原模态失活为零。M3ED f1 与 f4 是同一批话语的两套音频输入。统一 AdamW、32 段对话、余弦衰减、梯度裁剪 1、权重衰减 1e-4。未用教师、KL 或测试集反馈。下游只访问当前及历史话语。结果来自反复探索过的测试集。

- B0 复用 o2_kd_axes 中的原始 CE 训练轨迹，用存档 SHA256、训练配置、训练和测试的三种输入分数与槽位 margin 复核。名称中的 KD 指此前用途。
- B1 在原模态失活之前，对仍有其他输入的话语额外以 0.1 概率屏蔽音频。单独的随机数流不改变其他 dropout 的随机数序列。
- B2/B3 对音频/文本槽位的正向判别贡献施加单边惩罚。对完整分类器的最强非目标类 j，槽位 m 的贡献为 (W[y,m]−W[j,m])·h[m]。在非零槽位上平均 0.01 × max(贡献−2,0)²。分类器偏置不计。B4 对三个槽位使用同一公式，在全部可用话语槽位上取平均。阈值和权重均为预设试验值，实际惩罚大小随激活分布而异。三组不改变推理结构。
- 训练进度 20% 和末轮均报告，不按测试峰值挑选。WF1 为百分点，sd 为样本标准差，delta 相对同轮 B0，wins 是三个配对中提高次数。a 是整段对话只保留音频时的 WF1，audio_gap 是 train_a 减 test_a。drop_a 是完整输入减删音频 WF1。删除输入可能造成分布偏移，且经 M 轴后的槽位已混合其他模态，不能据此认定说话人记忆或因果归因。

## 三种子平均测试 WF1

每格依次列出训练进度 20% 和 100% 的结果。B1 使用固定概率，未实施在线自适应控制。

| 输入 | B0 原始 | B1 音频失活 | B2 音频约束 | B3 文本约束 | B4 全槽约束 |
|---|---:|---:|---:|---:|---:|
| [iemocap](iemocap.csv) | 70.18 / 68.64 | 71.20 / 68.79 | 70.30 / 68.49 | 70.54 / 69.00 | 70.51 / 68.70 |
| [meld](meld.csv) | 65.93 / 65.07 | 65.80 / 65.12 | 65.93 / 65.07 | 65.84 / 65.20 | 65.85 / 65.10 |
| [f1](f1.csv) | 53.89 / 52.91 | 53.94 / 52.83 | 53.87 / 52.96 | 53.88 / 53.00 | 53.88 / 53.00 |
| [f4](f4.csv) | 49.98 / 50.08 | 50.70 / 50.46 | 50.17 / 50.12 | 49.87 / 49.94 | 49.90 / 49.91 |

IEMOCAP 末轮 B2 把音频槽位训练 margin 从 8.23 降到 2.89，WF1 下降 0.16 个百分点。B3 的音频 margin 反而升至 9.11，WF1 上升 0.35 个百分点。降低音频槽位贡献不足以解释泛化改善。

M3ED f4 上 B1 两个时间点均在三个种子上提高 WF1，但末轮仅音频输入下训练与测试的差距从 49.64 扩至 50.19 个百分点。仅能确认模型在删音频时更稳健。

## 复现

biggpu O2_Brake_20261214，基础提交 a179d0e，沿用同级 O2_KDMean_20261214 的 base 与 code 链接。B0 依赖 O2_KDStage_20261214、O2_KDStageCross_20261214 与 O2_KDAsync_20261214。s0 环境，PYTHONPATH 指向存档 code，训练 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 为 1。复制 experiments 下的 o2_brake、o2_seedkd、o2_architecture、o2_m3ed 到实验目录。

    CUDA_VISIBLE_DEVICES='' python -m experiments.o2_brake.run check
    python experiments/o2_brake/launch.py
    bash experiments/o2_brake/watch.sh
    python experiments/o2_brake/report.py

训练队列 o2brake 用宿主卡 0、1、2、3 的 UUID，按显存和负载补位。逐任务 PID 与设备见 queue.log，日志、配置和检查点留在服务器。IEMOCAP 用 CPU 复核。旧版跨数据集配置缺少 optimizer 字段，核对存档源码确认 AdamW 后，重新在 GPU 2 上评测 f4 和 MELD，在 GPU 3 上评测 f1。汇总脚本在四个数据集的 CSV 所在目录运行。
