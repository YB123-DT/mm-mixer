# MM-Mixer · ACL 方法稿 v119

[完整 PDF](Main.pdf) · [正文及编译入口](Main.tex) · [附录](Appendix.tex) · [作者模型图](MM-Mixer_KD.pdf) · [版本](VERSIONS.md) · [操作日志](TEX_CHANGELOG.md)

结论在第 9 页，含文献和附录共 16 页。采用 ACL review 模式。使用含 lineno、microtype、inconsolata 和 upquote 的 TeX Live，在本目录运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/v119 Main.tex`。原 AAAI 稿的审稿任务和附件见 [v022](archive/v022/README.md)。

## 核对入口

- 表 4 [跨模型对照](../experiments/o2_cross_pair/results.csv)及附录 H [权重复核](../experiments/o2_cross_pair/weight_audit.csv)。

- [下游 O2 架构](../experiments/o2_architecture/model.py) · [教师缓存与训练](../experiments/o2_seedkd/kd.py)。模型图采用作者提供的 MM-Mixer_KD.pdf，图中音频为 IEMOCAP 示例。
- 表 6 见[推理效率](../results/o2_efficiency/summary.csv)和[测量协议](../experiments/o2_efficiency/README.md)。
- 表 5 和附录表 11 见[学生与硬标签逐种子消融](../results/o2_component_kd/scores.csv)。表 7 见 [逐种子](../results/o2_candidate/peaks.csv)、[对话重抽样](../results/o2_candidate/paired.csv)和 [骨干消融](../results/o2_component/summary.csv)。
- 表 3 见 [M3ED 验证选轮](../results/o2_m3ed/README.md) 及 [基线适配](../experiments/o2_m3ed/README.md)。
- 附录表 12 与图 3 见[历史干预](../experiments/o2_context_rival/factorial/README.md)和[跨对话替换](../experiments/o2_context_rival/cross/README.md)。图 1(a) 选自 Ses05M_script03_1_M007，(b) 选自 Ses05F_impro04_F039 和 Ses05M_impro07_F017。[图源](turns.svg)。[图 1、3 脚本](../experiments/o2_context_rival/figures47.py)需要本地逐句预测。原始多人标注仅用于分析。
- 表 8 见 [一致性](../results/o2_e/agreement.csv)，表 9 见 [匹配打乱](../results/o2_e/matched.md)，表 10 见 [条件平均](../results/o2_e/conditional.csv) 和 [损失权重](../results/o2_e/strength.csv)。[附录图源](../experiments/o2_candidate/analysis_figures.py)。
IEMOCAP 和 MELD 按 CSS 的测试集 WF1 选轮。CSS、SDT 在 biggpu 各有十次历史记录，逐类 F1、ACC 和 WF1 的平均值与旧稿各列误差小于 0.012 点的三次组合各只有一组。按此恢复旧稿样本，未重新训练。SDT 只确认运行编号。使用未舍入混淆矩阵和样本标准差，旧稿使用总体标准差。CDCP 英文两库已补齐 [0、1、42 三个种子](../results/o2_candidate/cdcp_triples.json)。[旧稿七个基线](../results/o2_candidate/restored_rows.json)按运行记录恢复。MMGCN 按最低损失对应的分类报告统一各列，MM-DFN 同样对齐逐类与总体指标。历史方法的输入与选择规则有差异。

M3ED 固定 f4，按验证 WF1 选轮。见[图模型](../results/o2_m3ed/graphs/README.md)、[对话基线](../experiments/o2_m3ed/extra.md)、[完整对话适配](../experiments/o2_m3ed/reference.md)和[Fear 复核](../results/o2_m3ed/fear_f4.json)。MAGTKD 只迁移融合阶段，ConFilMER 另从台词字符计算熵。

英语两库与 CSS 做双侧 Welch 检验。M3ED 按种子配对，学生比 ConFilMER 高 0.47 点，双侧配对 p 为 0.1489。MAGTKD 缺少第一阶段蒸馏，融合网络适配结果 53.58 ± 0.85 保留在[实验记录](../results/o2_m3ed/reference.json)，不计入 M3ED 主表。仅限历史时学生比 Ada2I 高 0.51 点，配对 p 约 0.4135。种子相同不能保证有效配对，历史三次的选择依据未完全确认，各检验均未校正多重比较，仅供探索。
附录 E 逐一介绍十个对比模型。M3ED 训练配置见附录 F Implementation Details 和[运行记录](../experiments/o2_m3ed/README.md)。
第 8 页新增[跨对话历史对照](../experiments/o2_context_rival/cross/README.md)与[逐话语等幅干预](../experiments/o2_context_rival/matched/README.md)。

配对检验见 [rival pairing](../experiments/o2_rival_pairing/README.md)，教师数量对照见 [pure KL](../experiments/o2_count_pure/README.md)。

- Figure 4 [图源](history_effect.py) 读取[配对实验记录](../experiments/o2_rival_pairing/transfer.txt)中阈值 0.05 的行。运行 python history_effect.py 生成 PDF、SVG 和 PNG。
