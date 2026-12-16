# MM-Mixer · ACL 方法稿 v032

[完整 PDF](Main.pdf) · [单一 TeX 入口](Main.tex) · [作者模型图](MM-Mixer.pdf) · [版本](VERSIONS.md) · [操作日志](TEX_CHANGELOG.md)

正文 9 页，局限、伦理与文献另 1 页。采用 ACL review 模式。使用含 lineno 的 TeX Live，在本目录运行 `latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/v032 Main.tex`。原 AAAI 稿的审稿任务和附件见 [v022](archive/v022/README.md)。

## 核对入口

- [下游 O2 架构](../experiments/o2_architecture/model.py) · [教师缓存与训练](../experiments/o2_seedkd/kd.py)。图取自作者 12 月 14 日提供的 PDF 第 4 页，图中音频为 IEMOCAP 示例。
- 表 4 和表 7 见 [逐种子](../results/o2_candidate/peaks.csv)、[对话重抽样](../results/o2_candidate/paired.csv)、[混合损失](../results/o2_seedkd/README.md) 和 [集成回放](../results/o2_peak_gain/replay.txt)。
- 表 3 见 [M3ED 验证选轮](../results/o2_m3ed/README.md) 及 [基线适配](../experiments/o2_m3ed/README.md)。表 5 见 [顺序消融](../results/dialogue_css_block_order_20261211/README.md)。
- 表 6 见 [英语数据](../results/o2_kd_consensus/summary.csv) 与 [M3ED 和 IEMOCAP](../results/o2_e/agreement.csv)。表 8 见 [类内打乱](../results/o2_e/shuffle.md) 和 [匹配打乱](../results/o2_e/matched.md)。表 9 见 [条件平均](../results/o2_e/conditional.csv) 和 [非目标损失权重](../results/o2_e/strength.csv)。
- IEMOCAP 与 MELD 的测试选峰对齐 CSS 训练脚本。M3ED 的验证选轮列和测试峰值列不能混用。研究中观察的是教师对类别的选择，未观测到人的第二情绪标签。

[图稿生成代码](../experiments/o2_candidate/analysis_figures.py) 在 paper 目录复建图 3、4。[图 1 脚本](../experiments/o2_candidate/turns.py) 使用 TeX Gyre Termes X 生成构造示例。图 3 读取 IEMOCAP 分类别一致率，图 4 用 K4 和 K5 的同种子峰值做差。图 2 沿用作者模型图。

[论文主线与证据核查](REVISION_PLAN.md)

表 1、2 外部单次复现来自 [CSS 与 SDT](../results/o2_shift/css_sdt.csv) 和 [CDCP](../results/o2_shift/cdcp.csv) 的 causal_peak 行。特征和标签核验见[说明](../results/o2_shift/README.md)。实验预算与随机种子有差异。

[表 1–3 逐次统计](../results/o2_candidate/main_tables.json) · [计算脚本](../experiments/o2_candidate/paper_tables.py)。IEMOCAP、MELD 依照 CSS 实现按测试集 WF1 选轮，结果限于该协议，外部单次记录不做种子配对。M3ED 按验证集选轮，使用 wav2vec 配置，按 0、1、42 配对，对最高外部 WF1 的 CSS 作双侧配对 t 检验，p = 0.135605。表格按显示精度并列，差值与检验用未舍入数据。
