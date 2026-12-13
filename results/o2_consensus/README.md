# IEMOCAP 一致错例与原始标注

[汇总](audit.csv) · [同一批验证检查点](../o2_similarity/README.md) · [另一次 M4 双向对照](../dialogue_css_f1_bidirectional_20261211/ANALYSIS.md)

前四场轮流留出，5,810 句。每句使用所属折 8 配置 × 3 种子的验证峰值。731 句全部判成同一错类，另外 199 句全错但错类不同。按原始 utterance ID 对齐 120 个 EmoEvaluation 文件。5,758 条原类别与 CSS 一致，另 52 条原始类别 xxx 在 CSS 中为 Happiness，其中 12 条属于一致错例。保留 CSS 原口径，不推断重标原因。

731 条中，487 条至少一位分类标注员选过预测类（允许多选），在同折同真类的一致错例中随机重排预测类，期望 298.38 条。剔除 xxx 后为 476/719。71 条所有标注员均只选真类。分歧不能直接解释为标签错误。367 条的真类在全部 24 个模型均排第二。701 条平均最大预测概率至少 0.75，选样条件使这一数字不能直接解释为整体校准误差。相邻保留话语标签变化时 418/2572 一致错，延续时 298/3118，首句 15/120。可能跨说话人，统计未调整类别难度。

同折训练集上用 CSS 字段 3、7、8 分别按行 L2 归一化，固定 RidgeClassifier(alpha=1)，训练 T、A、V、TAV 四个逐句线性探针。拼接探针在 731 条上判对 104 条，在全体上正确 3633/5810。条件选样偏向与主模型不同的决策，不能按该子集给模态排名。四个探针任一正确共 398 条，包含偶然命中。验证集参与峰值选轮，未验上游逐折隔离。

audit.csv 各行按组汇总，子组可重叠。unanimous 表示全员含真类，exclusive 表示全员仅真类，endorsed 表示有人选过众数预测，major2/all2 表示超过一半/全部模型将真类列入前二，high 为平均信心至少 0.75，ok 为探针命中数，top2/conf 为平均前二命中率和信心。类别对、shift、fold 等子组均限定在 hard。

复现使用 biggpu 的 /data2/yb/multimodalERC/MM_Mixer_O2Consensus_20261213，父提交 6a61440，s0 环境 sklearn 1.3.2，CPU 进程 3796735，日志 log。运行 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 python probe.py，依赖同级 O2Similarity 缓存。将 private.csv 私下同步至本地，从仓库根运行 python experiments/o2_consensus/report.py private.csv ../IEMOCAP_extract/IEMOCAP_full_release。Git 仅存脚本与汇总。
