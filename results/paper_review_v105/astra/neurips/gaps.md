# 同行差距分析

仅依据盲评意见整理，请对照原文核实。未重新评分。

## 1. [experiment] 核心结论的独立验证不足。三个数据集上的历史交互效应均支持学生对教师偏好的模仿，但学生的训练目标与评估目标来自同一教师池。两个人工标注数据集上的历史交互效应均未达到统计显著。

**位置**：图4

**同行对比**：P1 指出对比论文通过跨模型家族和跨训练方案的实验展示了实际收益。本文的诊断设计更细致，但核心发现对教师偏好的依赖限制了其独立解释力。

**建议**：增加教师池隔离实验，将评估教师完全排除在对应学生的蒸馏训练之外。沿用现有配对协议和对话级 bootstrap，分别报告独立教师与人工标注下的历史交互效应及置信区间。若人工证据仍不确定，将核心结论限定为上下文依赖的教师偏好迁移。

**依据**：P1.skeptic_cand, P1.verdict_reason, P2.skeptic_cand, methodology_and_soundness_audit, fatal_flaw_reason

## 2. [experiment] 尚未充分证明回复特异的候选类别知识能够改善实际分类。IEMOCAP 上的优势在更严格的匹配打乱对照下从 2.53 降至 0.61 个百分点，两个数据集的置信区间均包含零。

**位置**：表6

**同行对比**：P2 肯定对比论文具有更强的实际性能收益和可信的同数据比较。本文已有针对类别混淆的控制实验，但结果不足以确认回复特异信息带来的额外分类收益。

**建议**：将匹配打乱提升为主要分类对照，在相同训练配置、随机种子和检查点选择规则下重复原始蒸馏与匹配打乱实验。报告逐种子 WF1 差值及配对置信区间，核验打乱前后的类别混淆分布和目标熵是否保持一致。根据结果限定对分类收益来源的归因。

**依据**：P1.skeptic_cand, P2.skeptic_cand, P2.verdict_reason, P3.skeptic_cand, full_evaluation_and_visual_audit

## 3. [analysis] 交换统计量的精确抵消性质存在适用边界。总变差距离阈值 0.05 仍允许回复层面的预测差异，移除历史也可能引入分布偏移，两者均会影响上下文迁移的解释。

**位置**：公式14、图3、图4

**同行对比**：P3 将精确抵消性质和针对性控制视为本文相较对比论文的主要优势。P2 同时指出，该性质无法消除更细粒度的回复混杂，这一批评直接关系到本文最具辨识度的贡献。

**建议**：明确公式14仅保证抵消完全由匹配类别决定的偏好。使用更严格的匹配阈值重新计算交互效应，并按残余预测距离分层报告结果。将已有历史重排和跨对话替换干预应用于交换统计量，检查效应是否随匹配精度和历史干预方式发生系统性变化。

**依据**：P2.skeptic_cand, P3.advocate_cand, P3.verdict_reason, methodology_and_soundness_audit, full_evaluation_and_visual_audit

## 4. [writing] 贡献定位需要突出配对交换诊断的原创增量。MM-Mixer 的主要组件和蒸馏目标已有相近方法，现有消融也显示模态与通道混合的边际贡献有限。

**位置**：公式14、表4

**同行对比**：P2 和 P3 均将诊断方法视为本文胜出的关键。P3 对混合器创新性的质疑表明，突出架构新颖性可能削弱真正具有比较优势的方法学贡献。

**建议**：将配对交换诊断列为首要贡献，说明其与 Winoground 式匹配思想的联系，明确新增的孤立预测匹配、上下文候选交换及蒸馏前后历史交互测量。结合表4区分对话注意力与其他混合组件的贡献，逐项核对创新性表述能否由公式或消融结果支持。

**依据**：P2.advocate_cand, P2.verdict_reason, P3.skeptic_cand, P3.verdict_reason, novelty_and_delta_audit, full_evaluation_and_visual_audit

## 5. [analysis] 核心诊断缺少足够醒目的配对样本统计和检查点选择信息，读者难以判断样本覆盖范围、重复配对的影响及结果的可复现性。

**位置**：图4、表6

**同行对比**：P1 和 P2 均认可本文控制实验的细致程度。现有证据未提供对比论文的配对统计或检查点披露情况，因此该问题属于本文自身的证据透明度缺口。

**建议**：按数据集补充合格配对数、独立话轮数、测试集覆盖率、每个话轮的配对次数分布及检查点选择准则。核对统计量与实际评估输入一致，并通过每个话轮等权的敏感性分析检查高频配对样本是否主导结论。

**依据**：P1.advocate_cand, P2.advocate_cand, writing_and_presentation_audit, full_evaluation_and_visual_audit

## 盲评原文摘录

### P1.skeptic_cand DeltaPrompts: Escaping the Zero-Delta Trap in Multimodal Distillation

> The central history interaction establishes improved imitation of the teacher ensemble, but the corresponding interaction against independent human annotations is statistically inconclusive on both evaluated datasets. The matched-shuffling WF1 advantages also have confidence intervals crossing zero, limiting claims that reply-specific competitor knowledge materially improves recognition beyond familiar class confusions.

### P1.verdict_reason DeltaPrompts: Escaping the Zero-Delta Trap in Multimodal Distillation

> Paper B narrowly wins because its substantial cross-family and cross-training-regime improvements establish the value of its synthesis pipeline even if its theoretical justification for answer divergence is overstated. Paper A offers a more carefully delimited diagnostic contribution, but its strongest contextual transfer findings remain anchored to teacher agreement, with limited independent evidence of downstream benefit.

### P2.skeptic_cand AffectGPT-RL: Revealing Roles of Reinforcement Learning in Open-Vocabulary Emotion Recognition

> The exchange statistic cancels preferences based on the matched categories but cannot eliminate finer reply-level confounding, and the distilled student has learned from the same teacher pool that defines its evaluation targets. The history interaction for direct human agreement and the weighted-F1 advantages over matched shuffling both have confidence intervals including zero, limiting claims about semantic validity and downstream benefits.

### methodology_and_soundness_audit 

> The masked multimodal mixer, separate speaker attention distributions, and forward-KL decomposition are mathematically coherent, and caching averaged teacher probabilities preserves student gradients. Equation 14 correctly cancels preferences determined solely by the matched categories, but the 0.05 total-variation threshold permits residual reply-specific differences, and removing history introduces distribution shift. Rotating the held-out hard-label judge avoids direct self-scoring, yet every student learned from the same teacher pool that defines its evaluation targets, limiting independent validation of contextual understanding. Figure 2 and Table 5 establish inexpensive downstream inference, although training three teachers, extracting multimodal features, and quadratic dialogue attention remain relevant costs outside the headline efficiency comparison.

### fatal_flaw_reason 

> The strongest potential veto is the limited independent validation of the central contextual-transfer interpretation: the significant effects concern reproduction of the training teachers' preferences, while human-grounded history interactions and confusion-preserving classification controls remain statistically inconclusive.

### P2.verdict_reason AffectGPT-RL: Revealing Roles of Reinforcement Learning in Open-Vocabulary Emotion Recognition

> Paper_A narrowly wins because its original diagnostic and carefully constructed controls yield a more distinctive scientific contribution while explicitly delimiting what the evidence establishes. Paper_B delivers stronger practical performance gains and credible same-data comparisons, but its reliance on established optimization machinery and the evaluation metric itself leaves greater uncertainty about the broader significance of those gains.

### P3.skeptic_cand Need-Aware Multi-Objective Reinforcement Learning for Emotionally Intelligent LLM Agents

> The exchange statistic establishes context-dependent teacher imitation, but the corresponding improvement in direct human agreement has a history interaction statistically indistinguishable from zero. The matched-shuffling WF1 advantages also have intervals crossing zero, leaving the practical contribution of reply-specific alternatives unresolved, while the mixer itself combines largely established components.

### full_evaluation_and_visual_audit 

> Tables 1–3 cover 1,623 IEMOCAP, 2,610 MELD, and 4,201 M3ED test utterances, with MM-Mixer achieving 73.35% versus CSS's 71.51% WF1, 66.66% versus 66.28%, and 51.30% versus ConFilMER's 50.83%, respectively, with the last difference nonsignificant (p = 0.1489). Table 4 shows substantial dependence on dialogue attention on IEMOCAP (73.35% to 65.19%) but marginal contributions from modality and channel mixing, while Table 5 reports an impressive downstream 0.824 ms per turn and 2.61M parameters under heterogeneous input configurations. Figure 3 provides persuasive intervention evidence on 1,121 turns, with secondary-label agreement falling from 67.26% to 57.63% without history and 45.41% with another dialogue, yet remaining 66.99% after reordering. Figure 4 convincingly establishes teacher-relative history interactions of 2.34, 4.72, and 2.70 pp with dialogue-bootstrap intervals excluding zero, but corresponding student improvements against human annotations are only 0.62 and 0.70 pp and their history interactions are inconclusive. Table 6 and the matched-shuffling analysis expose the central qualification: the IEMOCAP competitor advantage shrinks from 2.53 to 0.61 pp under a stronger control, with matched-shuffling intervals including zero on both evaluated datasets, leaving the contribution of turn-specific knowledge to classification gains under-validated.

### P3.advocate_cand Need-Aware Multi-Objective Reinforcement Learning for Emotionally Intelligent LLM Agents

> The paired exchange test makes a genuinely useful methodological contribution by canceling category-level preferences and measuring context-dependent transfer on matched replies. Independent human annotations, entropy-controlled interventions, matched shuffling, and consistent history interactions across three datasets provide unusually strong evidence for a carefully bounded claim.

### P3.verdict_reason Need-Aware Multi-Objective Reinforcement Learning for Emotionally Intelligent LLM Agents

> Paper A narrowly wins because its distinctive diagnostic has an exact cancellation property and its central empirical claim survives targeted controls across three datasets. Paper B has greater potential practical impact and encouraging external evidence, but its reward construction and simulator-dependent validation leave substantially more uncertainty about whether the proposed mechanism achieves its stated objective.

### P2.advocate_cand AffectGPT-RL: Revealing Roles of Reinforcement Learning in Open-Vocabulary Emotion Recognition

> The paired exchange test makes a genuinely useful methodological contribution by mathematically canceling shared categorical preferences and probing whether distillation transfers reply-specific contextual information. Human secondary annotations, entropy-matched controls, history interventions, and consistent interactions across three datasets provide unusually careful evidence for a phenomenon that conventional accuracy comparisons cannot isolate.

### novelty_and_delta_audit 

> The genuinely new contribution is the paired exchange diagnostic that matches isolated predictions, exchanges contextual competitors, and measures how distillation changes pairing preferences with versus without history. Its symmetric scoring provides a useful cancellation property against coarse class-confusion heuristics, although the underlying matching principle resembles Winoground. MM-Mixer itself is incremental engineering combining CubeMLP-style axis decomposition, speaker-conditioned attention, learned gating, and conventional ensemble distillation. The conceptual delta is moderate for evaluation methodology and incremental/derivative for architecture and learning objectives.

### P1.advocate_cand DeltaPrompts: Escaping the Zero-Delta Trap in Multimodal Distillation

> The paired exchange test is a genuinely insightful diagnostic that exactly cancels category-level preferences and probes whether distillation transfers reply-specific contextual knowledge. Its combination of human annotations, matched shuffling, entropy-preserving interventions and consistent history interactions across three datasets provides unusually careful evidence about what students actually learn.

### writing_and_presentation_audit 

> The manuscript clearly distinguishes teacher imitation, human agreement, and primary-label accuracy, with unusually candid limitations and informative Figures 1–4. Reproducibility and statistical interpretation would benefit from prominent reporting of eligible pair counts, unique-turn coverage, pair multiplicity, and checkpoint selection procedures alongside the central results.
