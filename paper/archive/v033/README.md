# MM-Mixer · ACL 方法稿 v033

[完整 PDF](Main.pdf) · [单一 TeX 入口](Main.tex) · [作者模型图](MM-Mixer.pdf) · [版本](VERSIONS.md) · [操作日志](TEX_CHANGELOG.md)

正文 9 页，局限、伦理与文献另 1 页。采用 ACL review 模式。使用含 lineno 的 TeX Live，在本目录运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/v033 Main.tex`。原 AAAI 稿的审稿任务和附件见 [v022](archive/v022/README.md)。

## 核对入口

- [下游 O2 架构](../experiments/o2_architecture/model.py) · [教师缓存与训练](../experiments/o2_seedkd/kd.py)。图取自作者 12 月 14 日提供的 PDF 第 4 页，图中音频为 IEMOCAP 示例。
- 表 4 和表 7 见 [逐种子](../results/o2_candidate/peaks.csv)、[对话重抽样](../results/o2_candidate/paired.csv)、[混合损失](../results/o2_seedkd/README.md) 和 [集成回放](../results/o2_peak_gain/replay.txt)。
- 表 3 见 [M3ED 验证选轮](../results/o2_m3ed/README.md) 及 [基线适配](../experiments/o2_m3ed/README.md)。表 5 见 [顺序消融](../results/dialogue_css_block_order_20261211/README.md)。
- 表 6 见 [英语数据](../results/o2_kd_consensus/summary.csv) 与 [M3ED 和 IEMOCAP](../results/o2_e/agreement.csv)。表 8 见 [类内打乱](../results/o2_e/shuffle.md) 和 [匹配打乱](../results/o2_e/matched.md)。表 9 见 [条件平均](../results/o2_e/conditional.csv) 和 [非目标损失权重](../results/o2_e/strength.csv)。
- IEMOCAP 与 MELD 的测试选峰对齐 CSS 训练脚本。M3ED 的验证选轮列和测试峰值列不能混用。研究中观察的是教师对类别的选择，未观测到人的第二情绪标签。

[图稿生成代码](../experiments/o2_candidate/analysis_figures.py) 在 paper 目录复建图 3、4。[图 1 脚本](../experiments/o2_candidate/turns.py) 使用 TeX Gyre Termes X 生成构造示例。图 3 读取 IEMOCAP 分类别一致率，图 4 用 K4 和 K5 的同种子峰值做差。图 2 沿用作者模型图。

[论文主线与证据核查](REVISION_PLAN.md)

[表 1–3 分次统计](../results/o2_candidate/main_tables.json) · [脚本](../experiments/o2_candidate/paper_tables.py) · [历史混淆矩阵](../results/o2_candidate/legacy_matrices.json)

IEMOCAP 和 MELD 按 CSS 的测试集 WF1 选轮。CSS、SDT 在 biggpu 各有十次历史记录，逐类 F1、ACC 和 WF1 的平均值与旧稿各列误差小于 0.012 点的三次组合各只有一组。按此恢复旧稿样本，未重新训练。SDT 只确认运行编号。使用未舍入混淆矩阵和样本标准差，旧稿使用总体标准差。CDCP 的英文结果沿用[单次记录](../results/o2_shift/cdcp.csv)。

历史选择规则未确认，双侧 Welch 检验仅供探索。MELD 检验对象 CSS 在有三次记录的外部方法中最高，不能解释成超过 CDCP 的显著性。M3ED 按验证集选轮，wav2vec 配置按 0、1、42 与 CSS 配对。三项 p 均未做多重校正。
