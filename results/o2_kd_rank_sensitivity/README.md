# O2 排序与模态敏感性校准

[逐种子结果及配对差值](scores.md) · [目标生成](../../experiments/o2_seedkd/rank_sensitivity.py)

R3 相对 R1 仅在 M3ED f4 三个种子都提高，均值 +1.44。IEMOCAP、MELD、M3ED f1 分别为 −0.33、−0.10、−0.39。R1 相对 R0 在 IEMOCAP 和 f4 提高，在 MELD 和 f1 下降。只凭这套实验不能把双机制描述为通用收益。差值先按未舍入结果计算。

三教师和学生均使用种子 0、1、42。固定最终轮次，IEMOCAP 为 100，MELD、M3ED 为 50。每组学生使用同一个教师集成。MELD 沿用合并训练与开发集，IEMOCAP 训练 Session 1–4，测试 Session 5。M3ED f1 和 f4 使用相同话语，音频分别为 OpenSMILE 和 wav2vec。评分以学生最终测试 WF1 为主，未用本轮测试选轮。历史上已多次查看这些测试集，结果仅作探索。

## 训练目标

p 为完整输入时三教师在温度 1 的 softmax 概率均值。训练标签 y 的概率按下表替换，剩余质量按原非目标类别概率比例分配。学生用完整输入和原训练配置，纯 KL，不加 CE。校准只在生成训练目标时执行。

- R0 使用 p_y。
- R1 使用 a = 1 − 0.5(1 − r)^4。r 为同一真实类别内按 p_y 从低到高的秩百分位，使用区间中点和双精度对数错误概率避免饱和。与前次 FinalRank 相同。
- R2 使用 p_y − 0.5s。s 为依次在整段对话置零文本、音频、视觉时，p_y 降幅的正部之和除以 3。保留固定分母，干预包括历史话语。该定义区别于早期只删除音频的 MassTV。
- R3 使用 a − 0.5s。两种基准使用相同的绝对扣减。未保证校准后真实类仍为最大概率类。审计文件中的 accuracy 指软目标首选与训练标签一致率。

R3 与 R1 的同种子差值回答这版敏感性校准是否带来增量。R2 与 R0 比较单独收益。s 同时改变了平均平滑强度，因而不能分离样本分配和整体置信度的影响。删模态响应不能直接解释为噪声或可靠性。参考中间教师时请区分教师阶段，参见 ../o2_kd_stages 和 ../o2_kd_cross_stage。

## 复现与核验

biggpu 的 O2_RankSensitivity_20261214，基础提交 2017b12，s0 环境。沿用 O2_KDMean_20261214 的 code、base 链接，复制本分支 experiments 下的 o2_seedkd、o2_architecture、o2_m3ed（含 features.json）。依赖同级 O2_KDStage_20261214、O2_KDStageCross_20261214 和 O2_KDFinalRank_20261214。设置 PYTHONPATH 为当前实验目录下 code，OMP、MKL、OPENBLAS 线程数为 1。

1. REPLAY=rank_sensitivity bash experiments/o2_seedkd/axis_time.sh 生成目标。准备时漏复制 M3ED 特征清单，补齐后独立重跑 f1、f4。四套配置均核验完整教师概率和训练标签。IEMOCAP R1 逐元素复核既有目标。
2. python experiments/o2_seedkd/rs_run.py 从空输出启动 33 次新训练，复用 12 个 R0 及 3 个 IEMOCAP R1。首批 IEMOCAP R3 seed 42 因并发显存不足退出，归档失败输出后提高显存门槛从头重跑。服务器保留首批和重排队列日志 train.log、queue.log 及每任务配置、退出码、哈希和模型。队列按 GPU UUID 限制可见卡，不用宿主 4 号卡。
3. bash experiments/o2_seedkd/rs_eval.sh 在 CPU 严格重载所有末轮模型，核对训练配置、软标签哈希、R0 原始分数。
