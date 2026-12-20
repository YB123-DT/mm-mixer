# TeX 操作日志

本文件追加记录 TeX 修改与归档操作；`Main.tex` 是主稿。`paper/` 顶层仅保留当前版本，旧版按 `archive/vNNN/` 保存，每个完成版本验证后提交并推送到 GitHub。

## 2026-09-30 · v003：保存已完成的图稿预览版本

1. `MM-mixer-with-figures.tex` 从已有 `MM-mixer-revised.tex` 派生。在 Introduction 第一段后加入场景说明、场景图及 `fig:motivation_scenes`；在 Axis-wise Multimodal Mixer 第一段后加入结构说明、示意图及 `fig:amm_projection_axes`。
2. 该派生版本保留原有摘要、实验数字与其余正文，使用原稿已有的 `meld` 引用键；完整 PDF 经编译为 9 页，场景图与 AMM 图位于第 2、5 页。
3. 按用户最新目录要求，将两个 `includegraphics` 路径改为 `paper/` 根目录中的 PDF 文件名；图的内容与这一版的宽幅布局保持一致。重新编译验证路径与交叉引用。
4. `MM-mixer-revised.tex` 是接管前已存在的稿件，本次登记并上传，不将其既有正文修改归为本轮新增修改。
5. 用户提供的 `Main.tex` 当前与原始 `MM-mixer.tex` 字节一致；`Supplement.tex` 当前仍是独立文档。这两个输入先保存到版本历史，下一版在 Main 中整合。

这一版的场景图为宽幅三列，保留作历史版本；用户要求的单栏版将在 v004 中加入 Main。

## 2026-09-30 · v004：Main 主稿、单栏场景与补充材料

1. `Main.tex`：以用户提供的原稿为底稿，在 Introduction 第一段后加入一段 MELD 场景说明和 `fig:motivation_scenes`。使用普通 `figure` 与 `width=\columnwidth`，引用根目录 `01_same_words_scenes_single_column.pdf`。三组样例改为上下排列，原生尺寸为 84 × 72 mm；标题直接写明当前台词为 “Hey!”。
2. `Main.tex`：在 Axis-wise Multimodal Mixer 第一段后加入投影视角说明和 `fig:amm_projection_axes`，引用根目录 `02_amm_projection_axes.pdf`。说明学习投影不代表观察到的时间帧或预先指定的语义角色。
3. `Main.tex`：在原有唯一的 `\bibliography{aaai2027}` 前加入 `\FloatBarrier`、`\appendix`、Supplementary Material 标题和 `\input{Supplement}`。补充材料共用 Main 的前导、编号和参考文献。
4. `Supplement.tex`：移除独立文档的 documentclass、包导入、标题/作者、maketitle、begin/end document 和单独 bibliography，保留 A1、A2、B1 的正文与三张 t-SNE 图。原始独立文件保存在 `paper-v003`。
5. `Supplement.tex`：将跨模型图注的 “the same class-stratified test samples” 改为 “class-stratified test samples with the same per-class cap”。依据既有 `model-comparison-tsne-diagnostics.json`，不同仓库的测试顺序有差异，不能声称不同模型逐样本一致。
6. `Supplement.tex`：在组件消融图注说明面板中的 “Sequence Mixing” 指学习投影轴上的混合，并核对引号闭合；将 `Figure~~\ref` 中重复的不可断空格修正为一个。
7. `Supplement.tex`：三张双栏图的放置参数从 `[t]` 改为 `[tp]`，允许独立图页。仅允许页顶时，浮动屏障之后的参考文献第一栏出现异常拉伸；独立临时编译验证 `[tp]` 后间距正常，全文从 13 页变为 12 页。移除重复屏障的对照未解决问题，未采用；AAAI 模板未修改。
8. 保留 `Main.tex` 的原有摘要、正文、公式、实验表和数值；此次修改是图的接入与补充材料整合。原始 `MM-mixer.tex` 不变，TeX 保持 CRLF 换行。

编译和验证结果：`latexmk` 成功生成 12 页完整稿，逐页视觉核查通过。场景图在第 1 页，AMM 图在第 5 页，补充材料正文从第 9 页开始，三张 t-SNE 图在第 10–11 页，唯一参考文献在第 12 页。33 个标签无重复，引用目标完整，25 个引用键均存在，六份图文件全部接入；没有未定义引用或超宽盒。编译仍有常规 underfull 排版提示，逐页检查没有裁切或异常间距。

移除三处新增块后，Main 与 `paper-v003` 保存的用户原稿逐字节一致。Main、Supplement、样式、参考文献及六张图的 SHA256 见 [`Main-build-manifest.json`](archive/v004/Main-build-manifest.json)。输出为 [`Main.pdf`](archive/v004/Main.pdf) 和 [`MM-Mixer-v004-main-with-supplement.pdf`](archive/v004/Main.pdf)，两份 PDF 字节一致。版本标签：`paper-v004`；后续完成的 Main 修改沿用“记录—编译—核查—提交—推送”流程。

## 2026-09-30 · v005：场景图简化标注并重新导出全文

1. 按用户要求，从当前单栏场景图删除三处 “Clip audio envelope” 副标题和三处 train/test 样本编号；波形区域略微上移并增高，利用删除文字后留下的空间。原生尺寸仍为 84 × 72 mm，保留情绪标签、共同坐标轴和历史文本说明。
2. 修改图的生成脚本 `figures/motivation/build_figures.py`，重新导出根目录 `01_same_words_scenes_single_column.pdf` 及图稿目录的 PNG/SVG。样本编号与来源仍保存在 `source_data.csv` 和完整图注记录中；CSV、三个原始帧及历史宽幅图均不变。
3. 本版没有修改 `Main.tex` 或 `Supplement.tex`。替换 Main 引用的图资产后，沿用既有 `latexmk` 命令重新编译，更新 `Main.pdf` 并保存 `MM-Mixer-v005-scene-clean.pdf`。两份输出字节一致，均为 12 页。
4. 验证删除的文字未出现在当前单栏图或全文第一页；核对原生尺寸、数据来源和图像导出。人工核查单栏图及全文第一页通过，第 2–12 页渲染像素与 v004 一致。最终编译无未定义引用、超宽盒或 LaTeX 错误，仍有 7 条常规 underfull 提示。

本版图稿校验见 [`single_column_validation_report.json`](archive/v005/figures/motivation/single_column_validation_report.json)，编译依赖和输出哈希见 [`Main-build-manifest.json`](archive/v005/Main-build-manifest.json)。版本标签：`paper-v005`。

## 2026-09-30 · v006：同步 Main 的场景正文和图注

1. `Main.tex:187`：重写 Introduction 中的场景段落，明确这是同一说话人 Ross 的三个独立话语样本，每个样本的当前台词都仅标注为 “Hey!”，对应 joy、sadness、neutral。以简短问候的情绪解读引出对历史上下文、声音表达和面部表情的联合考虑，不声称 AMM 已正确识别这些样例。
2. `Main.tex:192`：同步 `fig:motivation_scenes` 的图注，将 `clip-audio envelopes` 改为 `audio waveform`，删除 PCM 术语及重复的示例说明；明确每行是原始视频帧与对应音频波形，共同时间与幅度标尺仅指音频面板。历史对话说明只在图注中保留一次，正文不再重复。
3. 本版只替换以上两处文字。反向还原这两段后，Main 与 v005 逐字节一致；CRLF 换行不变。`Supplement.tex`、原始稿、六张图以及实验表和数值均保持原样。
4. 重新编译并核查 12 页全文。33 个标签无重复，12 个引用目标与 25 个引用键均完整，六张图文件均存在；最终编译没有未定义引用、超宽盒或 LaTeX 错误，保留 5 条常规 underfull 提示。文字变化导致第 1–9 页重新排版，逐页视觉检查通过，第 10–12 页与 v005 渲染像素一致。

输出为 [`Main.pdf`](archive/v006/Main.pdf) 与 [`MM-Mixer-v006-scene-text.pdf`](archive/v006/Main.pdf)，两者字节一致。源文件和输出哈希见 [`Main-build-manifest.json`](archive/v006/Main-build-manifest.json)，版本标签：`paper-v006`。

## 2026-10-01 · v007：删除场景图注中的音频说明

1. `Main.tex:192`：按用户要求，整句删除 “Each row shows an original video frame and the corresponding audio waveform, with shared time and amplitude scales across the audio panels.”，不再将 `clip-audio envelopes` 换成另一个音频术语写在图注中。
2. 图注保留三个 Ross 样本、当前台词 “Hey!”、数据集情绪标签和历史上下文说明。本次只删除这一句；反向还原后 Main 与 v006 逐字节一致，CRLF 换行及其余编译输入均不变。
3. `latexmk` 成功生成 12 页全文；33 个标签无重复，12 个引用目标、25 个引用键和六张图均完整。最终编译没有未定义引用、超宽盒或 LaTeX 错误，保留 7 条常规 underfull 提示。逐页检查重新排版的第 1–9 页，第 10–12 页与 v006 渲染像素一致。

输出为 [`Main.pdf`](archive/v007/Main.pdf) 与 [`MM-Mixer-v007-caption-short.pdf`](archive/v007/Main.pdf)，两者字节一致。哈希与核查记录见 [`Main-build-manifest.json`](archive/v007/Main-build-manifest.json)，版本标签：`paper-v007`。

## 2026-10-01 · v008：顶层只保留当前版本，历史稿分别归档

1. 按用户最新要求整理目录。`paper/` 顶层仅保留 Main、Supplement、当前完整 PDF、当前图文件、编译依赖与索引；不再保留多个带版号的完整 PDF 或旧稿 TeX。
2. 将 v001–v007 分别存放于 `archive/v001/` 到 `archive/v007/`。归档完整 PDF 统一命名为 `Main.pdf`；每版对应的源文件、图文件、样式和参考文献取自相应 Git 标签，并核对原有 SHA256。作者原稿移动到 `archive/v001/MM-mixer.tex`，字节不变。
3. v003 的宽幅场景图、旧 PNG/SVG、原始图稿核查记录及 `exports/` 元数据移入相应归档目录。更新当前 README、版本索引、历史链接和工作约定，明确以后先归档上一版，再更新顶层当前稿。
4. 本次没有修改 Main 或 Supplement 的 TeX 内容、当前图文件、正文数字及当前完整 PDF。只整理文件位置和文档；当前 PDF 与 v007 字节一致。
5. 核对七份归档的源码、PDF 和依赖哈希，所有引用的图文件与补充材料均存在。将当前 Main 编译到临时目录验证，仍为 12 页，所有页面与保留的当前 PDF 渲染像素一致，无未定义引用、超宽盒或 LaTeX 错误；有 7 条既有 underfull 提示。

当前稿见 [Main.pdf](Main.pdf)，旧稿见 [archive/](archive/README.md)。本版清单见 [Main-build-manifest.json](Main-build-manifest.json)，版本标签为 `paper-v008`。当前完整 PDF 只保留 `Main.pdf`，不另存一个带版号的顶层副本。

## 2026-10-01 · v009：引言的场景衔接与多投影视角主线

1. 修改前将 v008 的 `Main.tex`、`Supplement.tex`、`Main.pdf`、参考文献、样式、图文件及图稿来源复制到 `archive/v008/`，共 26 个原文件；逐文件与 `paper-v008` 核对字节并生成归档哈希清单。
2. `Main.tex:187`：保留三个 Hey! 样本及其说明，段末增加一句桥接，将场景引向编码后的模态表示如何交互这一一般问题。模型任务仍是话语级 MERC，不限定为短话语。
3. `Main.tex:196`：将“许多现有方法”泛化批评缩窄为以整体向量为交互单位的融合设计；删除 obscured、diluted、insufficiently sensitive 等缺少直接证据的解释，明确问题是如何组织多个学习视角、区分模态内处理与跨模态交换。
4. `Main.tex:198`：AG 使用共享多模态参考校准已有特征，MCA 准备模态分支表示；为后续多视角交互建立联系。
5. `Main.tex:200`：补入多头注意力的多投影设计启发，将 latent sequence 解释为 learned projection views；分别说明投影轴内分支视角混合、模态轴跨分支交换、隐藏特征轴通道变换。保留“不是有时间顺序的话语序列”的说明，不声称恢复时间信息或赋予视角固定语义。
6. `Main.tex:202`：将重复的 simple fusion / dual path 描述压缩为两句，明确查询聚合形成主融合表示，EPIRC 以低秩成对乘性交互提供残差补充。
7. `aaai2027.bib`：新增 `vaswani2017attention`。作者、题名、会议、卷号和年份来自 NeurIPS 官方 BibTeX，并对照原论文第 3.2.2 节确认多投影设计。与当前文献表的字段风格一致，省略可选的编者和出版社信息；原有条目不变。来源见 `Main-build-manifest.json` 的 citation_provenance。
8. 范围核验：引言第一段、Figure 1 图注与图文件、摘要、实验总结、贡献列表、Related Work 及其后所有 TeX、Supplement 全部保持原字节。主稿继续使用 CRLF。此次不修改或启动实验；表格口径仍由作者后续处理。
9. 更新版本索引、README 和逐句清单中的进度；清单的原句定位继续固定到 v008，未把文字调整标记为实验问题已解决。

编译及验证：`latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/intro-v009 -jobname=Main Main.tex` 成功。完整稿为 **13 页**：新增文献后最后一个参考条目自然续排到第 13 页，没有修改模板字号、页边距或强制压缩间距。33 个标签无重复，12 个交叉引用目标和 26 个文献键均解析，六份图文件全部存在；无未定义引用或超宽盒，有 5 条 underfull 提示。检查全稿缩略图并详细检查引言、正文衔接、补充材料衔接和参考文献页，没有裁切或重叠；第 10–11 页与 v008 像素一致。独立文字复核通过，八份归档清单哈希通过。

当前文件为 [Main.tex](Main.tex) 和 [Main.pdf](Main.pdf)；旧稿为 [archive/v008/](archive/v008/Main.tex)。版本标签为 `paper-v009`，编译与范围检查记录见 [Main-build-manifest.json](Main-build-manifest.json)。

## 2026-10-02 · v010：Figure 1 替换为 AMM 三轴交互原理图

1. 修改前将 v009 的 `Main.tex`、`Supplement.tex`、`Main.pdf`、六张图、参考文献、样式、编译清单及图稿来源复制到 `archive/v009/`，共 26 个原文件；每个文件与 `paper-v009` 逐字节核对，并记录 SHA256。历史 PDF 保留原始字节。
2. `Main.tex:187`：将原有三个 Ross “Hey!” 样本的场景说明替换为一句对 AMM 轴向交互图的引导，不再用真实场景作为 Figure 1。
3. `Main.tex:189`：保留普通 `figure[t]` 和 `width=\columnwidth`，图片路径改为 `01_amm_axis_mixing.pdf`，标签改为 `fig:amm_axis_mixing`。图注说明三轴张量、各轴向量映射在其余位置共享、映射在 mixer block 内依次应用，并明确投影视角不是时间步；说明为清晰起见省略归一化和残差相加。
4. 修改范围只包含原场景段及该图的路径、图注、标签。反向还原这一连续块后，Main 与 v009 逐字节一致；摘要、Despite 段、后续方法介绍、实验总结、贡献、其余正文及 Supplement 均保持原字节。主稿继续使用 CRLF。
5. 更新 README、版本索引和归档索引，v009 路径指向 `archive/v009/`，新版本登记为 v010。图稿生成、完整稿编译和发布由本轮主流程完成。

编译及验证：`latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/amm-v010 -jobname=Main Main.tex` 成功，完整稿为 **13 页**。33 个标签无重复，12 个交叉引用目标、26 个引用键及 6 张图均解析；无未定义引用、超宽盒或 LaTeX 错误，保留 7 条 underfull 提示。检查独立图稿、全文缩略图和第 1–2 页，单栏图无裁切或重叠；独立图稿/第一页复核得分 95/100。与 v009 像素一致的页面为 [10, 11, 12, 13]。图以 SVG 为可编辑源，PyMuPDF 导出矢量 PDF，检查确认 0 个位图和可提取文字。完整旧图已在 v009 归档，旧场景 PDF 从顶层移除。哈希和检查结果见 `Main-build-manifest.json`；没有运行训练或修改实验代码。

当前入口为 [Main.tex](Main.tex)，旧稿为 [archive/v009/](archive/v009/Main.tex)。版本标签为 `paper-v010`。

## 2026-10-03 · v011：完整长方体与错开的三轴格子示例

1. 修改前将 v010 的主稿、补充材料、完整 PDF、六张图、参考文献、样式、编译清单、六个三轴图稿文件及原方法图来源复制到 `archive/v010/`，共 32 个原文件；逐文件与 `paper-v010` 核对字节并记录 SHA256，历史 PDF 保留原始字节。
2. 按作者要求，Figure 1 改为完整透明网格长方体，从同一起点引出三个坐标轴；投影、模态、隐藏特征三个示例条带分别以蓝、紫、橙色填满对应格子，并错开位置。移除下半部分映射、公式及块流程。可编辑图稿与导出产物由本轮主流程更新。
3. `Main.tex:192`：只替换 `fig:amm_axis_mixing` 图注，改为说明三模态分支、学习投影视角、特征维度及三个轴向向量示例，明确固定另外两个索引、特征轴为示意和视角不是时间步。删除关于图中映射、共享、顺序与归一化/残差省略的说明，避免描述已经移除的内容。
4. 图文件路径、标签、单栏宽度、浮动位置及引导句不变。反向还原图注后，`Main.tex` 与 v010 逐字节一致，CRLF 保留；摘要、全部正文、贡献、公式、表格及 Supplement 均未修改。
5. 更新当前 README、版本索引、归档索引及 `versions.json`，v010 文件路径指向 `archive/v010/`，新版本登记为 v011。

编译及验证：`latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/amm-v011 -jobname=Main Main.tex` 成功，全文为 **13 页**。33 个标签无重复，12 个交叉引用目标、26 个引用键和 6 张图均解析；没有未定义引用、超宽盒或 LaTeX 错误，保留 5 条 underfull 提示。核查独立图稿、全文缩略图及第 1–2 页，无裁切或重叠；独立图稿及单栏第一页复核得分 96/100。SVG 中完整长方体含 12 条边，S/M/D 主着色格子分别为 6/3/8 个，三组索引互不相交；D 轴 8 格仅为示意，真实维度 256。独立图 PDF 为 86 × 49.88 mm，0 个位图、104 条矢量路径且文字可提取。第 10–13 页与 v010 渲染像素一致，v010 归档的 32 个原文件均与 Git 标签逐字节一致。哈希及详细检查见 `Main-build-manifest.json` 和图稿目录的 `validation_report.json`；没有运行训练或修改实验代码。

当前入口为 [Main.tex](Main.tex)，旧稿为 [archive/v010/](archive/v010/Main.tex)。版本标签为 `paper-v011`。

## 2026-10-03 · v012：AMM 长方体布局与轴线、标签简化

1. 修改图稿前将 v011 的主稿、补充材料、完整 PDF、六张图、参考文献、样式、编译清单、六个三轴图稿文件及原方法图来源复制到 `archive/v011/`，沿用 v010 归档依赖清单，共 32 个原文件；逐文件与 `paper-v011` 核对字节并记录 SHA256，历史 PDF 保留原始字节。
2. 本版只调整 Figure 1 的视觉布局：移除重复标题和标签，取消透明内部网格，将 S/M/D 示例分别放在长方体顶部、右侧和前面；隐藏部分的坐标轴使用细虚线，并在外部衔接短箭头。隐藏边使用显式断段路径，避免 SVG 导出器忽略 `stroke-dasharray` 后变成实线；微调深度投影，消除 O 竖轴与前面网格近重合形成的双线。统一无衬线字体并移除跨面的彩色端帽。
3. `Main.tex` 和 `Supplement.tex` 均不修改；主稿正文、图注、图文件引用、标签和单栏宽度继续沿用 v011。已确认两份 TeX 与 `paper-v011` 逐字节一致，主稿 CRLF 保留。
4. 更新当前 README、版本索引、归档索引及 `versions.json`，v011 文件路径指向 `archive/v011/`，新版本登记为 v012。图文件继续使用 `01_amm_axis_mixing.pdf`，完整稿继续使用 `Main.pdf`，顶层不增加带版号副本。

编译及验证：`latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error -outdir=build/amm-v012 -jobname=Main Main.tex` 成功，全文仍为 **13 页**。33 个标签无重复，12 个交叉引用目标、26 个引用键及 6 张图均解析；无未定义引用、超宽盒或 LaTeX 错误，保留 5 条 underfull 提示。PDF 第 2–13 页与 v011 渲染像素一致。图稿为 86 × 46.44 mm 矢量 PDF，0 个位图、76 条矢量路径且文字可提取；核对 9 条可见边、3 条显式虚线隐藏边以及互不相交的 6/3/8 个 S/M/D 主着色格子，断段几何在 PDF 导出中保留。检查独立图稿、全文缩略图及第一页单栏，独立视觉复核为 90/100；O 和隐藏边较淡但可辨认，原图注偏长，留待文字修订。v011 归档的 32 个原文件与 Git 标签字节一致。详细哈希和检查见 `Main-build-manifest.json` 与图稿 `validation_report.json`；没有运行训练或修改实验代码。

当前入口为 [Main.tex](Main.tex)，旧稿为 [archive/v011/](archive/v011/Main.tex)。版本标签为 `paper-v012`。

## 2026-10-04 · v013：效率表加入 FLOPs

1. 修改前核验已有 `archive/v012/`：全部清单文件哈希与当前旧稿一致，保留归档原字节。
2. `Main.tex` 原 `tab:model_parameters`：单栏表从两列参数量扩展为两个数据集各列 Params/FLOPs，单位均为百万；数据逐项来自 `results/flops_20261004/baseline_comparison.csv`。
3. 参数列改为 registered downstream parameters，与实际实例一致。MELD 的 MM-Mixer 更正为 5.71M、SDT 为 78.39M、MM-DFN 按精确值舍入为 2.87M；其余数字同样从计数记录生成。
4. 表注明确 FLOPs 仅为矩阵/卷积、baseline 按 32 对话批含 padding 后用完整测试集有效话语归一；标注 DialogueRNN 输入模态差异及 CSS 缺权重、按原配置重建。
5. 将 Model efficiency 段改为 Downstream model size and computation，说明 2 FLOPs/MAC 与排除项，加入 MM-Mixer 的 69.00M/68.72M 计算量。只作有证据的四个基线比较，删除旧参数降幅和模块有效性的因果归因，不声称推理更快。
6. 通过反向还原两处修改逐字节复原原 Main.tex，确认其余正文不变，保留 CRLF；Supplement 与全部图文件不变。
7. 完整稿编译通过，仍为 13 页，无未定义引用或 overfull；检查第 7 页单栏表及第 8 页效率段，数字和表注清晰、无溢出或重叠。更新 Main.pdf、编译清单、版本与归档索引。

版本标签：`paper-v013`。证据见 `Main-build-manifest.json` 和 `results/flops_20261004/BASELINES.md`。

## 2026-10-05 · v014：独立 FLOPs 表

1. 修改前把 v013 源码、PDF、图稿及编译依赖复制至 `archive/v013/`，逐文件校验哈希，保存归档清单。
2. `Main.tex` 的 `tab:model_parameters` 恢复仅列参数量，新建 `tab:model_flops` 单独列出八个模型在 IEMOCAP/MELD 上的 FLOPs；两个表均为单栏。数值沿用 v013，未改变计数口径。
3. FLOPs 表保留 padding、输入差异与 CSS 重建等表注；参数表说明对应相同配置。效率分析的第一句改为分别引用两张表，其余分析不变。
4. 已验证仅替换原合并表并改一处引用句；保留 CRLF，Supplement 与所有图文件不变。更新 PDF、编译清单与版本索引。
5. latexmk 编译通过，无未定义引用或 overfull。两张表在第 7 页，视觉检查数字、表注清晰且无重叠；增加独立表后全文自然排为 14 页，未改模板或压缩间距。

版本标签：`paper-v014`。

## 2026-10-05 · v015：正文与补充材料合为单一 TeX

1. 修改前将 v014 的主稿、独立 Supplement、PDF、图稿和编译依赖原样归档到 `archive/v014/`，逐文件校验 SHA256。
2. `Main.tex` 原 `\input{Supplement}` 位置内联全部补充正文，仅去掉独立文件首行的过时说明注释，更新主稿对应注释；章节、文字、表格与公式不改。
3. 当前目录移除独立 `Supplement.tex`，其内容已完整保存在 Main 与历史归档中；当前稿不再含外部 `\input`/`\include` TeX 调用。同步更新 AGENTS、README、版本索引和编译清单的单文件约定。
4. latexmk 编译成功，仍为 14 页；与 v014 对全部页面逐像素比较完全一致，无未定义引用或 overfull。PDF 已更新，源码继续保留 CRLF。

版本标签：`paper-v015`。以后只修改 `paper/Main.tex`。

## 2026-10-05 · v016：落实 FLOPs 图注与百分比文字修改

1. 修改前将 v015 源码、PDF 和依赖按原字节归档到 archive/v015，校验文件哈希。
2. Main.tex 的 tab:model_flops 表注改为作者确认的简短版本，仅说明数据集和 MFLOPs/utterance 单位；无 Lower values indicate 句，删除原表注的模态/batch/重建说明及对应上下标，完整计数边界仍保留在 results/flops_20261004 的证据记录中。
3. 效率段加入相对 CSS、SDT、Ada2I 的 FLOPs 降幅：IEMOCAP 65.7%、76.2%、44.8%；MELD 76.0%、82.2%、21.9%。保留正文矩阵/卷积计数范围与不推断速度优势的说明。
4. 编译通过，共 13 页，无未定义引用或 overfull；更新 PDF、版本与编译清单。数值未重算或改变。

版本标签：paper-v016。

## 2026-10-05 · v017：修改 Conclusion

1. 修改前归档 v016 的主稿、PDF 和编译依赖，逐文件核验哈希。
2. 仅替换 Main.tex 的 Conclusion 正文段落：先概括 AMM 从话语向量构造学习投影视角及三个轴操作，AG/MCA 和聚合/成对残差压缩为配套步骤说明。
3. 将宽泛的性能与成本结论限定为两套数据集上的表现及对 CSS、SDT、Ada2I 的参数/矩阵计算量比较；不声称最低成本或更快推理。
4. 补充仅验证两套数据集、跨域与真实环境鲁棒性尚待验证的限制，保留少数类和长上下文的后续方向。
5. 反向还原该段后 Main.tex 与 v016 原字节一致，其他章节、表格、数值和注释不变。latexmk 编译通过，共 14 页，无未定义引用或 overfull；结论第 9 页视觉检查通过。

版本标签：paper-v017。

## 2026-10-05 · v018：Future Work 独立展开

1. 修改前原样归档 v017 源码、PDF 与依赖，核验 SHA256。
2. Main.tex 在 Conclusion 前新增独立 `\section{Future Work}`，分两段写少数类情绪识别与跨数据集泛化。前者衔接已有 MELD 结果，后者说明当前域内评测范围及未来兼容标签/一致特征设置的迁移验证；均明确为待开展工作。
3. 删除 Conclusion 末尾重复的限制及未来计划句，保留已有模型和结果总结，其余章节、表格及实验数据不变。
4. 参考此前查阅的 SDT 将未来方向衔接分析结果的写法，具体方向来自本稿和审稿意见，不照搬他文内容。
5. latexmk 编译成功，14 页，无未定义引用或 overfull；第 9 页 Future Work 位于 Conclusion 前，视觉检查通过。更新 PDF、编译清单、版本索引和操作记录。

版本标签：paper-v018。

## 2026-10-06 — v019：近期基线结果与复杂度

- 修改 `Main.tex` 的 IEMOCAP/MELD 主结果表：加入 ECERC、ConFilMER 三种子各类别 F1、ACC、WF1，均为均值 ± 样本标准差。IEMOCAP 六类和 MELD 七类直接从已验证预测文件统计，见 `results/baselines_20261006/classwise.json`。
- 新结果单列 released settings；Experiment Settings 说明沿用原特征及上下文，ConFilMER MELD 合并 train/dev，新增运行按 test WF1 选择 checkpoint。主比较 history-only 说明限定于原比较部分；表注排名限定于主比较。
- 参数表新增 ECERC 5.98/5.81M、ConFilMER 8.14/14.13M；FLOPs 表新增 ECERC 24.08/30.31、ConFilMER 34.04/50.32 MFLOPs（IEMOCAP/MELD）。
- FLOPs 为全测试集矩阵/卷积运算，2 FLOPs/MAC，含 padding 后除有效话语数；ECERC batch32、ConFilMER batch16。ConFilMER IEMOCAP 原权重的 1000 个 hyperedge 参数不支持 batch32，保持原模型，未扩展权重。四项计数 forward 与原始 forward 差异均为 0；完整证据见 `results/baselines_20261006/costs/`。
- `aaai2027.bib` 增加 ConFilMER ICASSP 2025 引用；ECERC 复用原引用。
- 修改前 v018 源码、PDF 和依赖按原字节归档至 `archive/v018/`，校验全部归档 SHA256。更新版本索引与构建清单。
- latexmk 编译成功，完整稿 14 页，无 undefined references 或 overfull boxes；检查第 7 页四张表无裁切或重叠。

## 2026-10-07 — v020：用 MAGTKD 替换 ECERC

- 按作者“ECERC 换一个”的要求，筛查官方代码与资源后选择 MAGTKD（IJCAI 2025）。两数据集各三个固定种子，原30轮、batch16配置；第一阶段作者蒸馏特征固定，只复现第二阶段融合，不声称端到端三种子。
- Main.tex 两个结果表仅替换 ECERC 行为 MAGTKD：按类别名称重排逐类 F1，加入 ACC/WF1，均值 ± 样本标准差来自全部三种子预测重算。其他模型行（特别是 CSS）逐字节验证未改。
- 参数表与 FLOPs 表仅将 ECERC 行换为 MAGTKD 全测试集真实计数；2 FLOPs/MAC、下游矩阵/卷积口径保持，排除第一阶段特征提取与蒸馏。
- Experiment Settings 的近期基线说明更换模型名，并明确固定作者蒸馏特征、原上下文/训练划分及 test-WF1 选 checkpoint 的比较边界。
- aaai2027.bib 增加 MAGTKD 的 IJCAI 官方引用；不删除仍在 Related Work 使用的 ECERC 引用。
- 上一版源码、PDF、图与依赖按原字节归档 archive/v019，并核验全部 SHA256；更新版本索引、构建清单与当前完整 PDF。
- 证据：results/replacement_20261007/magtkd/summary.json、costs/summary.json；代码/特征/运行配置见 experiments/replacement_20261007/magtkd/。ECERC 旧结果保留。
- latexmk 编译成功，无 undefined references/overfull boxes；结果与成本表视觉检查通过，完整页数见构建清单。

## 2026-10-07 — v021：统一新增基线结果行格式

- 按作者要求，Main.tex 两个结果表按 SDT → MAGTKD → ConFilMER → CSS → MM-Mixer 排列；MAGTKD 和 ConFilMER 去掉行内引用，保留 Experiment Settings 中的引用。
- 删除空出的独立近期基线分组；正文不再声称另列分组。图注明确原有最佳/次佳标注不覆盖采用不同发布设置的两条新增基线，避免仅移动行造成含义变化。
- 所有表格单元格内容与上一版逐项一致，没有改动分数、参数量或 FLOPs。
- v020 完整归档；更新 PDF、版本索引与构建清单。latexmk 成功，14页，无未定义引用或超宽框；第7页视觉检查通过。

## 2026-10-07 — v022：先加入四组补充消融表与分析

- Main.tex 的 Ablation Study 中，原 Modality contribution 段之后、Future Work 之前新增四个单栏表及对应加粗分析段：AMM/近容量MLP/Attention，S=1/2/4/6/8，Full/去EPIRC/MLP residual，AMM/MLP×有无辅助监督。
- 全部采用已核验三种子 WF1 均值±样本标准差；明确种子配对与 peak-test-WF1 checkpoint 口径。差值由未四舍五入的成对结果报告，不将轻微均值差称为统计显著。
- 保留 EPIRC 删除无稳定损失、IEMOCAP 无辅助时 AMM 低于 MLP 等结果；S 敏感性说明参数量也随S变化。
- 本轮只新增，不替换旧组件/模态表或其分析；移除新增块可逐字节恢复前版 Main.tex。原文与新结果的差异需下轮统一，不视为全文事实审校完成。未添加尚未完整核验的权重敏感性分数，未修改 Future Work/Conclusion。
- 新增表编号7–10；加 FloatBarrier 保证消融表出现在 Future Work 前。旧v021完整归档，更新PDF和版本索引。
- 数值对照实验JSON，latexmk编译通过，无未定义引用或超宽框，完整15页；第9–10页视觉检查通过。

## v023 · 2026-12-14 · ACL 初稿

1. 归档仓库 v022 及原 AAAI 依赖至 archive/v022，保留工作区根目录下用户新放的 PDF 和 TeX 原件。将旧版审稿任务、历史图和预览随原稿归档。
2. 以 ACL review 模板重写 Main.tex，重新组织标题、摘要、引言与相关工作。使用作者新图的第 4 页矢量区域，修正裁切范围使顶部标题和图例完整。重写图注及输入、模态混合、说话人注意力、FFN、输出、训练部分。删去与新实现不对应的旧模块、旧图及旧模型附录。
3. 增加三教师概率平均、同熵对照、类内重配参照、条件平均与 KL 权重公式。按训练档案重写三套数据设置、六张表、结果、结论、局限和伦理。按 CSS 仓库选轮依据补充可点击脚注，M3ED 主表使用验证集选轮。
4. 使用 references.bib 和 acl_natbib.bst。首次编译缺少 lineno，采用独立 TeX 搜索目录。修复长网址字体问题，调整标题、数学说明与披露段落，使结论落在第 8 页，第 9 页为披露与文献。最终编译无未解析引用和溢出，逐页核查。

## v024 · 2026-12-15 · 突出对话建模与竞争情绪蒸馏

- 归档 v023 后修改 Main.tex，重写标题、摘要、引言、贡献与结论，调整方法和结果小标题，补充模型概览。保留标准概率平均与单学生训练，区分主方法和目标分布干预。
- 首页增加对话示意图 turns.pdf，构造场景与概率均注明为示意。原模型图顺延为图 2。在分析部分新增 agreement.pdf、paired.pdf，分别呈现类别分解和同种子差值。精简第 7–8 节重复说明，原六张表数据不变。
- latexmk 编译通过，检查全部页面，正文 8 页，全文 9 页。核对四图位置、六表内容与归档哈希，未见未解析引用或溢出。

## v025 · 2026-12-16 · 区分竞争类别选择与话语配对

- 先归档 v024 并核验原始文件哈希。Main.tex 调整摘要、引言、贡献、7.2–7.3、结论和局限，保留完整概率平均训练。更新图 1、3、4 及图注，模型图不变。
- 表 5 依据三种子原始 WF1 修正 IEMOCAP 最强竞争类样本标准差 0.24 为 0.11。新增表 6，包含类内打乱、按 0.02 置信度分箱的匹配打乱及随机对照，原表 6 顺延。保留 M3ED 验证选轮和两英语数据集测试选峰的区别。
- 编译检查正文 8 页、全文 9 页、4 图 7 表，核对配对区间和表格数值，无溢出及未解析引用。沿用已有训练记录。

## v026 · 2026-12-16 · 统一评测说明

- 归档 v025 并核对文件哈希。Main.tex 第 5 页 Evaluation protocol 集中交代两套选轮依据、CSS 代码链接和测试选峰的影响。第 9 页 Limitations 删除重复句，保留固定检查点下的区间解释。
- 编译通过，核查第 5 和第 9 页。正文 8 页，全文 9 页，四张图和七个表格内容不变。未重训。

## v027 · 2026-12-16 · 首页对话示意图

- 已归档并校验 v026。重画 turns.pdf，复用模型图的说话人符号、字体、浅色分区和训练期虚线框。Main.tex 仅更新首页图注，标明台词及概率为示意。
- 编译通过，检查首页单栏排版及四图七表，正文 8 页、全文 9 页。其他图、实验和表格不变。

## v028 · 2026-12-16 · 统一分析图风格

- 归档 v027。Main.tex 未改动，替换其引用的 agreement.pdf 和 paired.pdf。沿用模型图的 TeX Gyre Termes X 字体、细黑边框与浅色分区。图 4 的两组增益共用比例尺。
- 对照原 CSV 检查六类一致率、六组配对得分、差值及均值，确认两张矢量图均排于第 7 页。编译后正文 8 页，全文 9 页。图 1、2 与所有实验数值不变。

## v029 · 2026-12-16 · 英文数据集对照与选轮说明

- 归档 v028。Main.tex 只在 Experimental Setup 明确说明 CSS 选轮依据和 M3ED 规则，删去摘要、图表及结果中的重复表述，保留区间的固定检查点条件。
- 表 1 加入历史单次 CSS、SDT、CDCP，对照实验记录核验六个数值，与三种子结果分组。第 6.1 节补充差值与单次复现局限，精简重复数字。无新增训练。
- 编译通过，表 1 单栏无溢出，正文 8 页、全文 9 页，4 图 7 表。

## v030 · 2026-12-16 · 精简结果说明

- 归档 v029。Main.tex 第 6.1 节删除对基线波动的评论，直接报告得分和差值。第 5 节合并评测协议，保留 CSS 来源和用于选轮的数据划分，表 1 保留运行次数分组。精简推理说明、结果图注和统计段落措辞。
- 编译及版面核查通过，正文 8 页、全文 9 页。核对原表内容和图文件哈希，均未改变。

## v031 · 2026-12-16 · 评测协议引用

- 归档并校验 v030。Main.tex 仅修改第 5 节 Evaluation protocol 首段，改为指标、IEMOCAP 与 MELD 对齐 CSS 的说明及出处。具体选轮信息保留在项目 README 和实验记录中。
- 核查 TeX、编译 PDF 与第 5 页版面，正文 8 页，全文 9 页。图表及实验结果不变。

## 2026-12-16 · v032

- 归档 v031。Main.tex 更新标题、摘要、引言和贡献，三个数据集集中在最后一项贡献。相关工作分对话、融合、蒸馏三节。
- 第三章 Methodology 使用符号表示参数。第四章集中实现细节，加入三张逐类主表并把监督、顺序消融和竞争情绪分析放在主结果之后。第五章总结。
- 复核单次基线和三个学生种子，M3ED 对 CSS 双侧配对检验 p = 0.136，无显著性星号。按显示精度处理并列。
- latexmk 编译通过，正文 9 页，全文 10 页，9 表 4 图，核对版面及交叉引用。

## 2026-12-16 · v033

- 归档 v032。Main.tex 表 1、2 根据历史日志恢复 CSS、SDT 三次运行，逐类与汇总统一用样本标准差，单次 CDCP 保留。修订实验设置、排名与主结果。
- 以 CSS 为三次运行中最强的外部方法，英文两库使用探索性 Welch 检验，M3ED 沿用配对检验。检查三表第 6 页排版，latexmk 通过，正文 9 页，全文 10 页。

## 2026-12-16 v034

恢复三库十个外部基线的逐类 F1、ACC、WF1 与样本标准差，补齐 CDCP。分组标注完整对话参考，说明 M3ED 输入适配、Fear 错误与检验方向。补齐引用，取消局限章节前强制换页。图 2 保持原文件。latexmk 编译共 11 页，三张主表均在第 6 页，归档 v033 并核对哈希。

## 2026-12-16 v035

Main.tex 的 Baselines、Table 3 及 M3ED 结果段移除缺少第一阶段蒸馏的 MAGTKD 适配对比，保留英文两库和原始记录。重新排序逐列标记，与 ConFilMER 配对检验 p=0.1489。latexmk 编译 11 页，核对第 6 页三张表与 v034 归档哈希。

## 2026-12-16 v035-story 写作消融

仅在独立副本改变标题、摘要、引言和贡献，以竞争情绪选择为研究主线。核对 Related Work 至文末字节相同，编译 11 页，完成 P-Accept 一次。正式主稿仍为 v035。[对照](archive/v035-story/comparison.md)

## 2026-12-16 v035-controls

独立稿调整标题、摘要、引言与结论，补充匹配置换实际改变的概率比例和组间差异。核对九表四图与方法和引用未变。11 页编译通过，完成一次 P-Accept 和同行差距分析。[对照](archive/v035-controls/comparison.md)

## v036 · 2026-12-16

- 先归档 v035。将标题、摘要、引言、贡献、相关工作、图 2 说明、方法和实验设置改为三 TAV 加 TV、TA、AV 各一位。图 2(c) 沿用原图，只展示 TAV 子组。
- 以 MELD-B 和 M3ED④ 更新表 1–3 的学生逐类 F1、ACC、WF1、排名和三项检验，同步重写结果、结论及局限。
- 轴顺序改为表 4。表 5 比较监督策略，六 TAV 英文两格、两组等权六格待测。三 TAV 的混合损失和集成分析留存于 v035。明确竞争情绪分析对象，附录 A 表 10 对照三、四、六、十二教师。
- latexmk 编译 11 页。核对表 5 与表 10 的 PDF 排版，引用均已解析。未启动新训练。

## v037 · 2026-12-16

- 归档 v036，补表 5 的六 TAV 两格、教师等权与视角等权六格。对照数据来自 results/o2_table5，保留原始学生与 M3ED④ 六 TAV 对照。
- 修改表注、消融解读与结论，区分改变教师输入和调整同一教师池的聚合权重。各库单独报告方向。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v038 · 2026-12-16

- 归档 v037。压缩摘要和引言，明确图 2(c) 展示的是三位全输入教师。调整外部比较与统计检验表述。
- 表 5 给出硬标签、六个全输入教师、视角等权和拟合权重的三种子均值与样本标准差。正文保留 IEMOCAP 教师等权的最高结果，附录 A 表 7 报告完整教师池对照。
- 区分三教师竞争情绪诊断与六教师主实验。将教师一致率分析移至附录 B，更新交叉引用、结论、局限和伦理说明。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v039 · 2026-12-16

- 归档 v038。Main.tex 正文表 4 后引用附录 E，增加表 11，按早期骨干分别报告 O0 的 M 轴对照、Clean 的联合升级、Run A 的单种子说话人对照。区分各项可识别的贡献，避免误读为 O2 独立消融。
- latexmk 编译 12 页，核对三种子均值、表格和引用。

## v040 · 2026-12-16

- 归档 v039。Main.tex 将附录 E 表 11 和解释移到正文 Ablation Study，轴顺序之后、蒸馏之前，改为表 5。保留早期架构、联合改动和单种子限制。合并竞争类别对照定义以保持正文 8 页，更新后续表号。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v041 · 2026-12-16

- 归档 v040。Main.tex 恢复 mm_review_1216_v035_controls 的实际评测稿及三教师实验。正文 Ablation Study 压缩轴序讨论，新增表 6 和 M/L 对照解读，保留历史架构限定。将教师一致率、匹配打乱与损失权重细节移入附录，正文保留主要结论。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v042 · 2026-12-16

- 归档 v041。Main.tex 正文 Ablation Study 表 6 及解读移除历史配置和 Softmax 比较。以同一 O2 硬标签骨干分别关闭中间 M 轴、合并历史、移除距离项、固定门控。表 4 的三教师实验保持不变。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v043 · 2026-12-16

- 归档 v042。Main.tex 正文 Ablation Study 合并为表 4，以硬标签骨干为结构消融基准，补 L 和 D，保留 M、门控与蒸馏。移除执行顺序、混合损失、集成推理、合并历史和距离对照。M3ED 既有音频对照移到附录以保留特征敏感性证据。同步表号。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v044 · 2026-12-16

- 归档 v043。Main.tex 改为方法型标题和摘要，从相同标签的不同判别难点引出说话人历史与分布监督。重写引言与贡献，三库结果放在最后一项。
- 调整方法概述、蒸馏小节、表 5 解读和结论，区分完整训练分布和候选干预。与 v043 逐项比对图、表和公式一致，保留原实验设置及限制。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v045 · 2026-12-16

- 归档 v044。Main.tex 调整标题、摘要、引言及贡献、竞争情绪分析和结论。保留方法框架，突出同熵与匹配打乱的区别。逐项核对图、表和公式与 v044 完全一致，未新增训练。
- latexmk 编译 11 页，核对三种子均值、表格和引用。

## v046 · 2026-12-17

- 归档 v045。Main.tex 重写摘要，调整引言动机、前两项贡献、方法概述与推理说明。实验设置明确三教师概率平均、学生只用完整分布，竞争类替换仅用于分析。补入 M3ED 两种音频对照的分数，收紧结论。
- 核对范围为术语、段落衔接、证据、方法与对照的区分、跨库结论。英语成绩和候选对照见 results/o2_candidate/summary.csv，M3ED 见 results/o2_e/M3ED.md，匹配打乱见 results/o2_e/matched.md。保留上游上下文和逐句匹配的不确定性。
- 正文 8 页，合计 11 页。编译通过，图表、公式及引用文件未变。没有增加实验。

## v047 · 2026-12-17

- 先归档 v046，保留原模型图及三张主表。Main.tex 改标题、摘要、引言、贡献与相关工作，补充非主类条件分布定义，更新模型图图注。
- 图 1 换真实对话与预测，图 3 展示人工标注核对，原配对图移至附录。独立 Analysis 加入历史移除、置换、跨对话替换、排序与幅值对照及表 6，调整结论与局限。
- 正文 8 页，全稿 12 页。核验原稿哈希、引用、图表和样本顺序。

## v048 · 2026-12-19

- 更新标题、摘要、引言、贡献和相关工作。首页图 1 展示真实对话，图 2 用三类假设分布展示同置信度、同熵、同 KL 下相反的竞争类更新。模型图顺延至图 3。
- 调整方法说明、分析顺序与结论，详细对照构造移至附录。沿用既有实验数据。
- 归档 v047，latexmk 编译通过，核验首页、反例数值和正文页数。正文 8 页，合计 12 页。

## v049 · 2026-12-19

- 归档 v048，在 Main.tex 恢复 v047 标题，重写摘要、引言、贡献与相关工作。用同一话语首选情绪不变、备选改变的现象引出问题，保留 v048 首页等熵反例解释更新方向。
- 改写方法概述、条件分布解释、历史干预分析与结论。分别说明教师与人工判断的一致性、学生学习效果和两套语料的差别。保留对顺序扰动和无关对话替换的限制。
- 对照 v048 核验表格、图和公式原文一致，未重训。latexmk 通过，正文 8 页，全稿 12 页。两份送评 PDF 与主稿哈希一致。

## v050 · 2026-12-19 · 恢复 v047

- 按作者选择归档 v049，恢复 v047 的 Main.tex、Main.pdf、README 和编译清单。v050 只记录恢复操作，稿件仍为 v047，未改论文内容。
- 独立编译到 build/restore047，12 页逐页文本相同。主稿 TeX 和 PDF 与 paper-v047 完全一致，PDF 与 ACL、EMNLP 送评文件一致。

## v051 · 2026-12-19

- 归档 v050。保留 v047 的标题、摘要和引言。Main.tex 表 4 采用固定三教师目标的学生消融，末行保留完整模型无蒸馏对照。将硬标签消融移到附录表 10。
- 由 results/o2_component_kd/scores.csv 中 0、1、42 三个种子的未舍入 WF1 重算均值和样本标准差。说明 IEMOCAP 两处单种子反转、门控和空注意力集合的行为，收紧结论中关于逐句匹配的表述。未重训。
- latexmk 通过，正文至第 8 页，共 12 页。核对第 7 页表 4 和第 12 页表 10。

## v052 · 2026-12-19

- 归档 v051。将 Model size 改为 Inference efficiency，在消融前加入表 4，对照 IEMOCAP 十个基线和单个学生的参数量、矩阵及卷积 MFLOPs、单线程 CPU 批量推理的每句均摊时间。CSS 使用保存配置初始化，未重训模型。
- 将种子编号与重复实验的统计说明集中到实验设置，精简消融图表说明、IEMOCAP 和 M3ED 结果讨论，保留 fear 错误分析。引言、方法及图源不变。
- 编译核验正文 8 页，含附录共 12 页。第 7 页表 4 覆盖全部 11 个模型。

## v053 · 2026-12-19

- 归档 v052。Main.tex 的 Experimental Settings 将 Baselines 压缩为一段，区分历史受限与完整对话对照。附录 E 逐段介绍十个模型并列出引用。
- 将输入适配与 M3ED 训练配置移至 Implementation Details，按运行记录补充 CSS、SDT、CDCP 的权重衰减。核对全部表格行未改，正文 8 页，全文 12 页，编译无未定义引用或超宽警告。

## v054 · 2026-12-19

- 归档 v053。Main.tex 按确认的目录统一相关工作、方法、实验与附录标题，Section 5 改为 Further Analysis，直接标明竞争情绪分布、对话上下文与蒸馏效果。
- 将效率分析移至消融后独立成 4.4，表 4 为消融，表 5 为效率。表 6 明确不同蒸馏策略与 Top-1 的范围。未增加 M3ED 消融。
- 核对所有表格数据列不变，正文 8 页，全文 12 页，编译无未定义引用及溢出。

## v055 · 2026-12-19

- 归档 v054。Main.tex 第 4 节改为 Datasets、Baselines、Evaluation Metrics、Main Results、Ablation Study、Efficiency Analysis 六个同级小节。输入特征随数据集描述，训练配置单列附录 F，正文引用。
- 核对所有表格内容不变，编译无未定义引用或溢出，结论位于第 8 页，共 12 页。

## v056 · 2026-12-19

- 归档 v055。Main.tex 第 5.2 节加入替换前后主类均判对的 365 句对照，第 5.3 节加入相同总变差下的四个方向，区分历史内容与软标签改动幅度。复算已有逐种子记录，未新增训练。
- 结论在第 8 页末，局限性从第 9 页开始，全文 13 页。编译无未定义引用或溢出。

## v057 · 2026-12-19

- 归档 v056。Main.tex 3.5 恢复 Distillation with Competing Emotions，衔接图 1。5.1 区分类别层面的混淆和逐句匹配。结论写明等熵下首选与随机候选的对照，保留 5.3 等幅实验和局限性。
- 公式与表格核对无变化，结论位于第 8 页，全文 13 页，无未定义引用或溢出。

## v058 · 2026-12-19

- Main.tex 以等熵对照说明竞争情绪选择的价值，重写摘要、引言和图 1 图注，区分上下文改变置信度与固定概率下替代类别的作用。归档 v057。
- Related Work 起内容不变。编译无溢出或未定义引用，正文 8 页，共 13 页。

## v059 · 2026-12-19

- Main.tex 更新标题、摘要、引言、5.4、结论与附录 G，加入跨对话配对交换检验、移除历史的对照与五教师分组分析，将等幅干预说明移至附录。区分教师判断复现与主类分类收益。Pair1 为中间候选稿，Pair2 为本次保存稿。归档 v058。
- Related Work 至主实验内容未改。送评 PDF 与独立编译稿逐页文本一致，正文 8 页，共 14 页。

## v060 · 2026-12-20

- 仅将标题改为 Beyond the Ground Truth: Distilling Context-Dependent Competing Emotions in Multimodal Conversations。归档 v059。
- 重新编译并核对首页标题，正文 8 页，共 14 页。无溢出和未定义引用。

## v061 · 2026-12-20

- 按作者原文替换摘要，保留正文及图表尺寸。
- 按 [ACL 官方示例](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) 配置匿名审稿模式、字体和微排版，更新 acl_natbib.bst。acl.sty 与官方文件一致。
- 重新编译共 14 页，结论位于第 8 页。旧稿归档至 archive/v060。

## v062 · 2026-12-20

- 统一层索引、模态矩阵、注意力头数、教师数及 KD 损失符号，明确门控的三个输入与计算公式。
- 用 c_i* 表示首选竞争情绪，r_i 表示非目标总概率，u_i 表示条件分布。同步修订历史干预、交换检验及附录，删除重复定义。
- Figure 2 保持原样。正文 8 页，全稿 14 页。

## v063 · 2026-12-20

- Figure 2 改用同目录 MM-Mixer_KD.pdf，保留双栏宽度设置，旧图随 v062 归档。重新编译并检查第 3 页，正文 8 页，全稿 14 页。

## v064 · 2026-12-20

- 按作者草稿调整引言，精简例子和贡献，明确配对条件、历史移除对照及 IEMOCAP 的两种 WF1 对照。摘要、图表、后续章节未改。正文 8 页，全稿 14 页。

## v065 · 2026-12-20

- 首页 Figure 1 改为上下排列，移除图内问句，采用作者选定的图注并更新子图引用。保留 v064 完整贡献段，结论暂在第 9 页，全稿 14 页。

## v066 · 2026-12-20

- 原样采用 11:47 上传的 MM-Mixer_KD.pdf，图注说明五根柱子为假想示例。第 3 页已检查，结论仍在第 9 页，全文 14 页。

## v067 · 2026-12-20

- 在正文加入 Figure 4，更新 Student transfer 段落并保留附录 G 的数值。交互效应使用原统计结果，单位为百分点。第 9 页已检查，全文 14 页。

## v068

新版框架图、单栏历史交互图，历史扰动细节移至附录，结论在第 8 页。实验数值不变。

## v069

突出配对交换检验，区分历史交互效应与单竞争类 WF1 对照。修改摘要、贡献、DKD 相关工作、竞争情绪分配分析与结论，实验数据不变。

## v070

图 3、4 与三个小标题改用描述式表达，引言仅保留核心研究问题。实验数据不变。

## v071

精修摘要，保留 excitement 和 happiness 的例子，区分配对检验与单竞争类实验。正文与实验数据不变。

## v072

精修引言，先说明配对交换检验，再介绍模型与蒸馏设置。摘要、图注、引用及后续章节保持不变。

## v073

精修相关工作，区分 DKD 的训练目标与逐话语配对检验。其余章节和引用键不变。

## v074

仅修改 3.1 第三句，说明可用模态如何影响各槽位对历史话语的注意力。保留 3.3 的文本槽位示例。

## v075

仅修改 3.1 第四句，明确每个话语的三个输出槽位先拼接再线性分类。

## v076

仅改 3.1 末句，说明三教师独立训练、冻结与概率平均蒸馏。

## v077

仅修改 3.2 首句，用 pre-extracted 描述输入特征。

## v078

明确 3.2 中说话人符号和下游网络可见的话语范围。仅改首段后两句。

## v079

仅修改 3.2 模态独立投影层的描述，保留掩码定义。

## v080

精简 3.2 末段，明确话语、模态与特征通道三轴，附录保留模态丢弃设置。

## v081

在 3.3 开头补一句，按顺序引出三个混合操作。

## v082

明确 3.3 跨模态混合的输入维度、对角掩码及投影顺序。仅改公式前的段落。
