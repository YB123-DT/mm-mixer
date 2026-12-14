# O2 教师和学生的模态响应对照

[逐种子统计](student.csv) · [响应误差对照](paired.csv) · [回放代码](../../experiments/o2_seedkd/student_replay.py) · [分析代码](../../experiments/o2_seedkd/student_audit.py)

固定学生末轮，在既有测试集上比较 CE 与 KD，均按种子 0、1、42 配对。pct 是教师训练进度，IEMOCAP 共 100 轮，其他共 50 轮。M3ED f1 和 f4 使用同一批话语。20% 来自先前探索，保留五个阶段。无新训练。

令模型响应为完整概率向量减去整段对话删除一种输入后得到的概率向量。response_error 为师生响应差的 L1 范数的一半，先逐句算再平均。true_response_corr 是真实类别响应的 Pearson 相关。full 参照为三个教师的平均概率。CE 是这些教师各自的末轮版本，100% 时直接参与参照，因而额外报告 exclude_seed，去掉同种子教师后计算两教师参照，仅改变评估。paired.csv 中正值表示 KD 误差更小。先平均三个种子的配对差，再按对话重抽 2000 次得到 95% 区间，未校正多重比较，也不反映教师重新训练的不确定性。

same 表示完整输入首选类别与参照相同。close 另要求总变差距离不超过 0.05。common 为同种子 CE 和 KD 同时满足 close。对应 disagree 是删模态后与教师类别不同的条数。both 为完整输入双方都正确。common_error_sum 是共同子集误差总和。

|20% 教师|共同子集删模态分歧率 CE → KD|教师正确时少错的条数|教师错误时少纠正的条数|固定末轮 WF1 CE → KD|
|---|---:|---:|---:|---:|
|IEMOCAP|9.24% → 6.62%|67.7|15.7|68.64 → 71.93|
|MELD|8.25% → 3.88%|64.0|36.7|65.07 → 65.98|
|M3ED f1|13.77% → 7.69%|160.3|122.0|52.91 → 53.59|
|M3ED f4|7.53% → 4.84%|60.7|48.3|50.08 → 50.25|

首列分歧率为 full 参照下跨种子和模态汇总 common_disagree / common。后两列条数分别为 CE 减 KD 的 wrong_on_correct 和 correct_on_wrong，基于全部完整输入，每种子取平均，不累加重复模态行。相减得到正确条数变化，不能据此分解 WF1。

rescue 为教师完整判对、删除该模态后判错。学生完整判对且删除后判错记 retained，删除后仍对记 still_correct，完整输入已错记 missed。deleted_right_full_wrong 是 missed 中删除后转对的子集。各模态可能重叠。整段删模态可能引入分布偏移，响应一致不等于内部证据相同。

在 biggpu 的 O2_KDStudent_20261214 使用 s0 环境。从相邻 O2_KDMean_20261214 链接 base 和 code，复制 experiments，加入本次两个脚本。运行 REPLAY=student_replay bash experiments/o2_seedkd/axis_time.sh（tmux kdstudent，宿主卡 0、1、3，按 UUID 限制），再在 CPU 运行 python experiments/o2_seedkd/student_audit.py。依赖前次教师缓存和 O2_KDTransfer_20261214 的哈希及分数。逐句预测保留在服务器。
