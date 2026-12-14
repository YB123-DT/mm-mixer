# P5 训练期教师可见的未来话语

[三种子汇总](summary.csv) · [各自的峰值轮次、WF1、ACC](peaks.csv) · [逐种子配对统计](paired.csv) · [实现](../../experiments/o2_p5/run.py)

## 设计

- 复用窗口 0 的原始 O2 和纯蒸馏学生。其余窗口分别训练三位 O2 教师，用同一窗口下三位教师在训练集的平均概率，蒸馏三个重新初始化的 O2 学生。T=1，λ=1，学生只优化前向 KL。种子均为 0、1、42。教师分数是三位教师各自峰值的均值，不是集成推理。
- 第一层始终只看历史与当前，第二层教师时间注意力允许 j≤i+1、j≤i+2，或同一对话所有有效位置。仅开放最后一层，防止两层叠加扩大窗口。all 与两层全双向的设置有区别。教师配置中的 causal 是存档骨干的默认值，须结合 training.last_layer_lookahead 和 run.py 的 open_window 重载。原生 O2 可直接重载学生。
- 学生下游训练和推理的两层时间注意力均只看当前和历史。训练期教师软标签可依赖未来话语，不能作为训练全程无未来信息的结果。沿用冻结 CSS 输入，未审计上游提取所见的时间范围。
- IEMOCAP Session 1–4 训练、5 测试，100 轮，学习率 5e-4。MELD 合并 train 和 dev 训练，50 轮，学习率 6.25e-5。AdamW、余弦调度、每批 32 段对话。教师和学生均独立取测试 WF1 峰值，属于探索性结果，存在测试选轮和多次比较偏差。sd 为样本标准差。delta_vs_causal_kd 和 wins 以同种子窗口 0 学生为参照。
- paired.csv 按同种子、同话语比较。all 为三次测试累计，all_causal_teachers_wrong 为三位窗口 0 教师共同判错的话语，每句计三次。teacher_wrong_to_right 和 teacher_right_to_wrong 比较同种子的教师变化。student_fixed 和 student_broken 相对窗口 0 学生计数，各分组重叠。学生接受三位教师平均监督，这些事后分组不能单独证明纠正由某一位教师传递。正确次数变化不能直接当作 WF1 变化。

## 复现

biggpu 上 O2_P5_20261214，基础提交 40205e9。运行目录包含 experiments/o2_p5 下三个脚本及 experiments/o2_seedkd/kd.py。每个数据集窗口目录如 iemocap_1、meld_all 各建 teachers、runs，base、code、source_commit.txt 链接到同级 O2_KDHigh_20261213 下对应数据集目录的同名项目。s0 环境，限制 OMP、MKL、OpenBLAS 线程为 1。在各窗口目录下令 PYTHONPATH 指向 code，CPU 执行 python ../run.py iemocap 1 check 0 等六项测试。检查实际输入梯度的最远依赖、参数梯度和更新。通过后在运行根目录 touch meld_checked，执行 python queue_runs.py，随后 python report.py。tmux 会话 p5o2，宿主卡 0–3 按 UUID 限制，队列 PID 和设备见 queue.log。运行日志、缓存与权重保留在服务器。

## 学生测试峰值 WF1

| 教师窗口 | IEMOCAP | MELD |
|---|---:|---:|
| 当前和历史 | 73.35 ± 0.05 | 66.66 ± 0.11 |
| 多看 1 句 | 73.10 ± 0.42 | 66.51 ± 0.06 |
| 多看 2 句 | 73.41 ± 0.32 | 66.53 ± 0.13 |
| 全部后续 | 73.55 ± 0.15 | 66.56 ± 0.09 |

全部后续组相对于因果蒸馏在 IEMOCAP 三次均提升，在 MELD 三次均下降。[共同错误明细](rescues.csv) 中 hard 为三位因果教师都判错的独立话语数，teacher_any 与 teacher_majority 分别统计同组新教师至少一位和至少两位判对的话语数。hits_on_rescued 为在至少一位新教师判对的子集上三名学生累计正确次数，elsewhere 为 hard 中剩余话语。新教师在 IEMOCAP 纠正 57/308 句、在 MELD 纠正 25/772 句（至少一人判对）。该分组按测试表现事后形成。
