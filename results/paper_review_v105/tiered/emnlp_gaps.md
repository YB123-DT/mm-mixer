# 同行差距分析

仅依据盲评意见整理，请对照原文核实。未重新评分。

## 1. [experiment] 训练与评估共用教师池，教师一致性提升无法独立证明学生更符合人类对上下文情绪的判断。两个具有人类标注的数据集上，直接衡量人类一致性的历史交互效应均未达到统计显著。

**位置**：unlocated

**同行对比**：P1 认为对比论文在多项任务上取得了可重复的实质性改进。本文的优势在于诊断设计，但最强结果仍衡量教师模仿，独立语义验证较弱。P3 同时指出，对比论文本身也存在独立验证不足的问题。

**建议**：优先复用现有人类标注，在固定配对上分别报告教师一致性与人类一致性的历史交互效应、置信区间和有效样本量。增加留一教师验证，用未参与蒸馏的教师构造评估目标，检验结果能否跨教师泛化。若人类一致性证据仍不确定，将核心结论限定为上下文相关的教师偏好迁移。

**依据**：P1.skeptic_cand, P1.verdict_reason, P2.skeptic_cand, P3.skeptic_cand, P3.verdict_reason, methodology_and_soundness_audit, full_evaluation_and_visual_audit

## 2. [experiment] 回复特异性竞争情绪知识的下游收益尚未得到充分验证。保留类别混淆结构的匹配置乱使 IEMOCAP 上的优势从 2.53 个百分点缩至 0.61 个百分点，后者置信区间包含零。

**位置**：Table 6

**同行对比**：P1 强调对比论文具有跨任务重复验证的实际收益，P2 也认可其应用收益更强。本文已有较严谨的混淆控制，但控制后的结果尚不足以支持同等强度的实用性主张。

**建议**：在相同训练配置和配对随机种子下重复原始蒸馏与匹配置乱对照，优先补足现有比较的统计精度。逐数据集报告 WF1 配对差值、置信区间及各次运行结果，检验保留类别混淆后是否仍有稳定增益。将未能排除零效应的结果明确列为未决证据。

**依据**：P1.skeptic_cand, P1.verdict_reason, P2.verdict_reason, P3.skeptic_cand, full_evaluation_and_visual_audit

## 3. [analysis] 配对交换检验的精确抵消性质仅覆盖完全依赖匹配类别的偏好。教师分布总变差距离不超过 0.05 的近似匹配仍可能保留回复或对话层面的混杂因素，且配对覆盖范围不够透明。

**位置**：Equation 14

**同行对比**：P2 和 P3 将精确抵消性质视为本文相较对比论文的重要方法优势。现有批评针对这一保证的适用边界，现有证据未提供对比论文采用类似匹配方法的信息。

**建议**：在公式附近明确抵消成立的假设及不受保证的混杂因素。补充更严格和更宽松匹配阈值下的合格配对数、独立话轮覆盖率、匹配后分布差异及历史交互效应置信区间，核查结论是否依赖特定阈值或少量重复话轮。

**依据**：P1.advocate_cand, P2.advocate_cand, P2.verdict_reason, P3.verdict_reason, methodology_and_soundness_audit, writing_and_presentation_audit

## 4. [writing] 论文需要进一步突出配对交换检验的原创价值，并区分对话特异性信息与时序推理。替换历史使次级标签一致率从 67.26% 降至 45.41%，重排历史后仍为 66.99%，对时序推理的支持有限。

**位置**：unlocated

**同行对比**：P2 认为本文凭借更明确的诊断机制和数学保证占优，同时认可对比论文的实际收益更强。P1 则认为本文的整体影响受独立验证不足限制。两者均支持把诊断方法作为主要贡献。

**建议**：将孤立预测匹配、双向交换和固定配对历史移除的组合列为首要贡献，明确 MM-Mixer 与均值教师蒸馏承担的实验角色。并列解释历史替换和重排结果，逐项核查贡献陈述，避免将对话特异性信息迁移表述为已验证的时序推理能力。

**依据**：P1.verdict_reason, P2.advocate_cand, P2.verdict_reason, P3.advocate_cand, novelty_and_delta_audit, full_evaluation_and_visual_audit

## 5. [analysis] 跨数据集性能结论需要更清楚地呈现弱结果和模型选择规则。M3ED 上相对 ConFilMER 的 WF1 优势为 0.47 个百分点，未达到统计显著，且恐惧类别 F1 为零。IEMOCAP 和 MELD 的检查点选择规则也需明确。

**位置**：Tables 1–3

**同行对比**：P1 将对比论文的竞争性基线和跨任务重复收益视为主要优势。本文已有三个数据集和多次运行的证据，但不同数据集的收益强度不一，现有评审未说明对比论文的检查点选择细节。

**建议**：补充 IEMOCAP 和 MELD 实际使用的验证指标、检查点选择时点及并列处理规则。逐数据集列出各次运行结果和相对基线的差值，保留 M3ED 的显著性检验与恐惧类别结果，核对总结中关于稳定提升的措辞是否与逐项证据一致。

**依据**：P1.verdict_reason, P2.verdict_reason, full_evaluation_and_visual_audit, writing_and_presentation_audit

## 盲评原文摘录

### P1.skeptic_cand MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation

> The strongest transfer result measures agreement with the same teacher pool that trained the students, while the corresponding history interaction against independent human annotations is statistically inconclusive. The confusion-preserving controls also yield confidence intervals spanning zero, leaving the downstream benefit of instance-specific competitor knowledge unresolved despite the sound diagnostic construction.

### P1.verdict_reason MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation

> Paper B combines a consequential training intervention with substantial, replicated improvements over competitive baselines across diverse tasks, giving it greater demonstrated scientific and practical impact. Paper A contributes an elegant and unusually careful diagnostic, but its strongest evidence establishes teacher imitation while independent human alignment and downstream benefits remain uncertain.

### P2.skeptic_cand Counteraction-Aware Multi-Teacher On-Policy Distillation for General Capability Recovery with Domain Preservation

> The strongest contextual-transfer evidence measures agreement with teachers that also supervised the students, while the corresponding history interactions for direct human agreement have confidence intervals containing zero. The matched-shuffling performance gains are likewise statistically inconclusive, and the incremental architecture, shared teacher pool, and uncertain upstream feature context limit broader causal claims.

### P3.skeptic_cand A Contextual Measure of Ambiguity in Prescriptive Texts

> The student learns from all three teachers, including those defining the evaluation pairs, so enhanced teacher agreement does not independently establish improved human-aligned contextual understanding. The direct human-agreement interactions and matched-shuffling WF1 gains have confidence intervals spanning zero, limiting claims about practical benefits beyond teacher imitation.

### P3.verdict_reason A Contextual Measure of Ambiguity in Prescriptive Texts

> Paper A narrowly wins because its distinctive diagnostic has a precise cancellation guarantee and convergent evidence across three datasets, while its conclusions remain appropriately bounded by the weaker human-alignment results. Paper B has broader potential significance, but uncertainty about what its score actually measures and limited independent validation weaken the foundation of its substantive applications.

### methodology_and_soundness_audit 

> The masked mixing architecture is technically coherent, and the equivalence between averaged teacher KL losses and distillation from mean probabilities is mathematically correct. Equation 14 exactly cancels judges relying solely on the matched categories, but matching teacher distributions within 0.05 total variation cannot eliminate finer reply-level or dialogue-specific confounds. More importantly, students learn from the same teacher pool that defines the evaluation targets, making increased teacher agreement an expected consequence of training whose independent semantic value requires human validation. Table 5 establishes inexpensive downstream inference, while excluding three-teacher training, upstream feature extraction and the quadratic dialogue-attention cost at increasing sequence lengths.

### full_evaluation_and_visual_audit 

> Tables 1–3 cover 1,623 IEMOCAP, 2,610 MELD and 4,201 M3ED test utterances across three runs, with WF1 improvements over CSS of 1.84 and 0.38 pp on the first two datasets and a nonsignificant 0.47 pp advantage over ConFilMER on M3ED (p = 0.1489), where fear F1 is zero. Table 4 identifies dialogue mixing as the dominant architectural component on IEMOCAP, reducing WF1 from 73.35% to 65.19% when removed, whereas removing modality mixing costs just 0.39 pp. Figure 3 compellingly shows secondary-label agreement falling from 67.26% to 45.41% under history replacement but remaining at 66.99% after reordering, supporting conversation-specific information more strongly than temporal reasoning. Figure 4 establishes positive teacher-matching history interactions of 2.34, 4.72 and 2.70 pp with bootstrap intervals excluding zero, yet the corresponding direct human-agreement interactions remain nonsignificant on both annotated datasets. Table 6 and the matched-shuffling analysis further reduce the IEMOCAP competitor advantage from 2.53 to 0.61 pp, with the latter interval including zero, so the narrow teacher-transfer claim is supported while the downstream benefit of reply-specific emotional knowledge remains under-validated.

### P2.verdict_reason Counteraction-Aware Multi-Teacher On-Policy Distillation for General Capability Recovery with Domain Preservation

> Paper A narrowly wins because its original diagnostic has an exact mathematical cancellation property and its controlled experiments support a carefully bounded scientific conclusion. Paper B delivers stronger practical gains on a broader application problem, but its mechanistic interpretation is less securely established and its methodological novelty is more incremental.

### P1.advocate_cand MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation

> The paired exchange test is a genuinely insightful diagnostic that mathematically cancels preferences based solely on matched categories, exposing context-dependent knowledge transfer that conventional accuracy metrics obscure. Its human-annotation checks, entropy-matched interventions, and confusion-preserving controls reveal how substantially naive comparisons can overestimate the value of instance-specific distillation.

### P2.advocate_cand Counteraction-Aware Multi-Teacher On-Policy Distillation for General Capability Recovery with Domain Preservation

> The paired exchange test is a genuinely insightful diagnostic whose bidirectional cancellation eliminates preferences based solely on matched emotion categories, while history removal probes contextual transfer on identical pairs. Consistent history interactions across three datasets, independent human-annotation checks, and entropy-controlled distillation experiments provide unusually careful evidence about what students learn beyond ordinary class confusions.

### writing_and_presentation_audit 

> Figures 1–4 communicate the diagnostic logic effectively, and the manuscript unusually clearly acknowledges negative results and limitations. Reproducibility would improve substantially with explicit checkpoint-selection rules for IEMOCAP and MELD, eligible-pair counts, unique-turn coverage and matching-threshold sensitivity in the main evaluation.

### P3.advocate_cand A Contextual Measure of Ambiguity in Prescriptive Texts

> The paired exchange test makes a genuinely useful methodological contribution by mathematically canceling shared categorical preferences and testing whether distillation transfers context-dependent competing emotions. Consistent history interactions across three datasets, secondary human annotations, entropy-controlled interventions, and an efficient student architecture provide unusually complementary evidence for the central finding.

### novelty_and_delta_audit 

> The paired exchange test is the genuinely interesting contribution, adapting controlled matching to distinguish reply-specific teacher preferences from aggregate emotion confusions. Its combination of isolated-prediction matching, bidirectional exchange and fixed-pair history removal constitutes a moderate methodological advance. MM-Mixer itself is incremental and derivative, combining established axis-wise mixing, speaker-partitioned attention, distance biases and adaptive gating. Averaging three teachers and minimizing forward KL adds essentially no algorithmic novelty, so the paper's research value rests primarily on the diagnostic framework.
