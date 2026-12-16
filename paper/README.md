# MM-Mixer · ACL 方法稿 v040

[完整 PDF](Main.pdf) · [单一 TeX 入口](Main.tex) · [作者模型图](MM-Mixer.pdf) · [版本](VERSIONS.md) · [操作日志](TEX_CHANGELOG.md)

正文至第 8 页，含文献和附录共 11 页。采用 ACL review 模式。使用含 lineno 的 TeX Live，在本目录运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/v040 Main.tex`。原 AAAI 稿的审稿任务和附件见 [v022](archive/v022/README.md)。

## 核对入口

- [下游 O2 架构](../experiments/o2_architecture/model.py) · [教师缓存与训练](../experiments/o2_seedkd/kd.py)。图取自作者 12 月 14 日提供的 PDF 第 4 页，图中音频为 IEMOCAP 示例。
- 表 1–3 学生来自[六教师记录](../results/o2_lomo_six/records.json)，MELD-B 和 M3ED④。图 2(c) 仅示 TAV 子组。
- 表 4 为[轴顺序](../results/dialogue_css_block_order_20261211/)，表 6 为[蒸馏消融](../results/o2_lomo_six/)，[六个 TAV 对照](../results/o2_view_transfer/f4_view_seeds.csv)使用 val 行。[八组新增对照](../results/o2_table5/)已补齐。
- 表 7 见[三 TAV 候选实验](../results/o2_candidate/summary.csv)。表 8 见[四教师](../results/o2_lomo_four/)、[十二教师](../results/o2_lomo_students/)。
- 表 9 见 [英语数据](../results/o2_kd_consensus/summary.csv) 与 [M3ED 和 IEMOCAP](../results/o2_e/agreement.csv)。表 10 见 [类内打乱](../results/o2_e/shuffle.md) 和 [匹配打乱](../results/o2_e/matched.md)。表 11 见 [条件平均](../results/o2_e/conditional.csv) 和 [非目标损失权重](../results/o2_e/strength.csv)。
- IEMOCAP 与 MELD 的测试选峰对齐 CSS 训练脚本。M3ED 的验证选轮列和测试峰值列不能混用。研究中观察的是教师对类别的选择，未观测到人的第二情绪标签。

[图稿生成代码](../experiments/o2_candidate/analysis_figures.py) 在 paper 目录复建图 3、4。[图 1 脚本](../experiments/o2_candidate/turns.py) 使用 TeX Gyre Termes X 生成构造示例。图 4 读取 IEMOCAP 分类别一致率，图 3 用 K4 和 K5 的同种子峰值做差。图 2 沿用作者模型图。

[论文主线与证据核查](REVISION_PLAN.md)

[表 1–3 外部基线及旧三教师统计](../results/o2_candidate/main_tables.json) · [脚本](../experiments/o2_candidate/paper_tables.py) · [历史混淆矩阵](../results/o2_candidate/legacy_matrices.json)

IEMOCAP 和 MELD 按 CSS 的测试集 WF1 选轮。CSS、SDT 在 biggpu 各有十次历史记录，逐类 F1、ACC 和 WF1 的平均值与旧稿各列误差小于 0.012 点的三次组合各只有一组。按此恢复旧稿样本，未重新训练。SDT 只确认运行编号。使用未舍入混淆矩阵和样本标准差，旧稿使用总体标准差。CDCP 英文两库已补齐 [0、1、42 三个种子](../results/o2_candidate/cdcp_triples.json)。[旧稿七个基线](../results/o2_candidate/restored_rows.json)按运行记录恢复。MMGCN 按最低损失对应的分类报告统一各列，MM-DFN 同样对齐逐类与总体指标。历史方法的输入与选择规则有差异。

M3ED 固定 f4，按验证 WF1 选轮。见[图模型](../results/o2_m3ed/graphs/README.md)、[对话基线](../experiments/o2_m3ed/extra.md)、[完整对话适配](../experiments/o2_m3ed/reference.md)和[Fear 复核](../results/o2_m3ed/fear_f4.json)。MAGTKD 只迁移融合阶段，ConFilMER 另从台词字符计算熵。

英语两库与 CSS 做双侧 Welch 检验，p 为 0.0014 和 0.0196。M3ED 按种子与 ConFilMER 双侧配对，p 为 0.0006。种子相同不能保证有效配对，各检验均未校正多重比较，仅供探索。

正文消融表 5 历史对照来自 [M0–M4](../results/dialogue_css_m_axis_controls_20261211/summary.json)、[M5](../results/dialogue_css_m_axis_softmax_20261211/summary.json)、[C0/C1](../results/dialogue_css_clean_matrix_20261210/summary.json) 和 [Run A](../results/dialogue_css_ablation_20261209/summary.json)。三组各自比较。最终 O2 的距离衰减和门控仍缺独立重训对照。
