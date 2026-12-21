# 同行差距分析

仅依据盲评意见整理，请对照原文核实。未重新评分。

## 1. [experiment] 蒸馏监督与诊断目标来自同一教师池，显著的教师一致性提升尚不能证明学生学到了人类认可的情绪区分。两个有人工标注的数据集上，直接人类一致性的交互效应均未达到统计显著。

**位置**：图4

**同行对比**：P1 的比较认为对方在异质任务和多种模型骨干上取得了可复现的实际收益。本文最有力的证据集中在对监督教师的模仿，独立语义效度仍是主要差距。

**建议**：将核心结论限定为依赖对话历史的教师偏好迁移。在同一批固定配对上并列报告教师与人工目标的交互效应、置信区间及有效样本量。若要保留人类情绪理解改善的主张，按预先设定的最小有意义效应补充独立盲标，并检验人工交互效应能否排除零。

**依据**：P1.skeptic_cand, P1.verdict_reason, P3.skeptic_cand, methodology_and_soundness_audit, full_evaluation_and_visual_audit

## 2. [experiment] 保留类别混淆结构的匹配置乱后，IEMOCAP 上的 WF1 优势从 2.53 个百分点缩至 0.61 个百分点，后者的置信区间包含零。现有证据不足以将分类收益归因于回复特异的情绪信息。

**位置**：表6

**同行对比**：P2 肯定本文用匹配置乱区分教师模仿与分类收益，同时指出置乱对照下的优势仍不确定。P2 对另一篇工作的批评也涉及因果解释不足，并未认定对方已解决这一问题。

**建议**：在相同特征、训练配置和检查点选择规则下，对原始蒸馏与匹配置乱蒸馏增加成对随机种子，逐次报告 WF1 差值及汇总置信区间。若区间仍包含零，明确说明尚无法确认回复特异信息带来额外分类收益。

**依据**：P2.advocate_cand, P2.skeptic_cand, P2.verdict_reason, full_evaluation_and_visual_audit

## 3. [analysis] 公式14的精确抵消仅适用于完全依赖已匹配类别的判断。孤立预测分布的总变差距离允许达到 0.05，仍可能留下回复或对话层面的混杂，且缺少配对覆盖率和阈值敏感性信息。

**位置**：公式14、图4

**同行对比**：P3 将类别偏好的精确抵消和固定配对的历史干预视为本文相对优势，同时指出上游特征能否访问上下文尚难核实。该优势的适用范围取决于匹配质量和历史干预是否完整。

**建议**：在公式旁写明精确抵消的条件。在原阈值及更严格阈值下，分别报告合格配对数、覆盖的唯一话轮数及占比、实际总变差距离分布和交互效应区间。核实并披露孤立预测所用上游特征能否访问历史，无法核实时明确保留这一限制。

**依据**：P3.advocate_cand, P3.skeptic_cand, methodology_and_soundness_audit, writing_and_presentation_audit

## 4. [writing] 论文最具辨识度的贡献是配对交换检验。MM-Mixer 的组件及教师概率平均已有成熟做法，历史替换与重排的结果也更支持对话特异信息的作用，对时序推理的支持有限。

**位置**：公式14、表4、图3

**同行对比**：P2 和 P3 均认为本文的诊断设计比各自比较对象的机制解释更有说服力。P1 则指出常规模型架构难以单独支撑新颖性。应突出评审认可的诊断贡献，并收窄机制解释。

**建议**：将孤立预测匹配、双向交换和固定配对移除历史的组合列为首要贡献，将混合器与平均教师蒸馏定位为验证载体。用表4区分对话混合与模态混合的贡献，并对照图3中历史替换和重排后的结果，逐处检查是否把依赖特定对话误写为依赖时间顺序。

**依据**：P1.skeptic_cand, P2.verdict_reason, P3.verdict_reason, novelty_and_delta_audit, full_evaluation_and_visual_audit

## 5. [analysis] 跨数据集性能比较缺少足够的复现信息。IEMOCAP 和 MELD 的检查点选择规则不明确，基线特征存在差异，M3ED 的总体优势未达显著且恐惧类 F1 为零。

**位置**：表1–3

**同行对比**：P1 肯定比较对象跨任务和模型骨干的可复现收益。P2 对本文的具体疑虑包括仅运行三个种子和基线特征不同，这限制了对小幅性能差异的解释。

**建议**：补列 IEMOCAP 和 MELD 的验证指标、检查点选择及并列处理规则，逐项标明基线特征和结果来源。依据运行记录复核三个种子的选点与汇总值，将特征不一致的比较单独标注，并在总体结论中保留 M3ED 的显著性结果和恐惧类失败案例。

**依据**：P1.verdict_reason, P2.skeptic_cand, writing_and_presentation_audit, full_evaluation_and_visual_audit

## 盲评原文摘录

### P1.skeptic_cand MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation

> The strongest contextual-transfer result measures agreement with teachers whose distributions supplied student supervision, while the corresponding interaction against independent human annotations remains statistically inconclusive. The matched-shuffling WF1 intervals also include zero, and the comparatively conventional mixer architecture offers limited independent novelty if the diagnostic contribution proves narrow.

### P1.verdict_reason MAIGO: Mitigating Lost-in-Conversation with History-Cleaned On-Policy Self-Distillation

> Paper_B delivers a more consequential intervention with substantial, reproducible improvements across heterogeneous tasks and model backbones, including an 8.5-point SHARDED advantage over RLSTA on the primary model. Paper_A offers an insightful diagnostic contribution, but its strongest evidence establishes contextual teacher imitation more convincingly than independently validated improvements in emotion recognition.

### P3.skeptic_cand X3-OPD: Distilling Reasoning into Large Audio-Language Models via On-Policy Alignment

> The exchange statistic establishes context-dependent imitation of teacher preferences, but the corresponding interaction for direct human agreement is statistically inconclusive, leaving the human relevance of the transferred distinctions uncertain. The matched-shuffling WF1 intervals also include zero, and shared teachers, limited seeds, and unverifiable upstream context restrict causal interpretation and generalization.

### methodology_and_soundness_audit 

> The masked mixing architecture is technically coherent, and the equivalence between averaged teacher KL losses and distillation from mean probabilities is mathematically correct. Equation 14 exactly cancels judges relying solely on the matched categories, but matching teacher distributions within 0.05 total variation cannot eliminate finer reply-level or dialogue-specific confounds. More importantly, students learn from the same teacher pool that defines the evaluation targets, making increased teacher agreement an expected consequence of training whose independent semantic value requires human validation. Table 5 establishes inexpensive downstream inference, while excluding three-teacher training, upstream feature extraction and the quadratic dialogue-attention cost at increasing sequence lengths.

### full_evaluation_and_visual_audit 

> Tables 1–3 cover 1,623 IEMOCAP, 2,610 MELD and 4,201 M3ED test utterances across three runs, with WF1 improvements over CSS of 1.84 and 0.38 pp on the first two datasets and a nonsignificant 0.47 pp advantage over ConFilMER on M3ED (p = 0.1489), where fear F1 is zero. Table 4 identifies dialogue mixing as the dominant architectural component on IEMOCAP, reducing WF1 from 73.35% to 65.19% when removed, whereas removing modality mixing costs just 0.39 pp. Figure 3 compellingly shows secondary-label agreement falling from 67.26% to 45.41% under history replacement but remaining at 66.99% after reordering, supporting conversation-specific information more strongly than temporal reasoning. Figure 4 establishes positive teacher-matching history interactions of 2.34, 4.72 and 2.70 pp with bootstrap intervals excluding zero, yet the corresponding direct human-agreement interactions remain nonsignificant on both annotated datasets. Table 6 and the matched-shuffling analysis further reduce the IEMOCAP competitor advantage from 2.53 to 0.61 pp, with the latter interval including zero, so the narrow teacher-transfer claim is supported while the downstream benefit of reply-specific emotional knowledge remains under-validated.

### P2.advocate_cand OSPD: On-Policy Self-Distillation for Persona-Consistent Dialogue

> The paired exchange test makes a genuine methodological contribution by exactly cancelling category-level preferences and measuring context-dependent transfer on matched replies across three datasets. Independent human annotations, entropy-controlled interventions, matched shuffling, and an efficient competitive architecture provide unusually thorough evidence distinguishing teacher imitation from downstream classification gains.

### P2.skeptic_cand OSPD: On-Policy Self-Distillation for Persona-Consistent Dialogue

> The strongest statistically supported result establishes context-dependent agreement with the supervising teacher ensemble, while the corresponding interaction for human annotations and the matched-shuffling WF1 advantages remain statistically inconclusive. Shared teachers, three seeds, uncertain upstream context access, and differing baseline features further limit causal interpretation and generalizability, although the paper explicitly acknowledges these boundaries.

### P2.verdict_reason OSPD: On-Policy Self-Distillation for Persona-Consistent Dialogue

> Paper_A contributes a more distinctive diagnostic with a mathematically defensible cancellation property and carefully controlled evidence supporting its central claim. Paper_B tackles a consequential problem and reports promising gains, but its central mechanistic novelty and causal interpretation are substantially less established relative to acknowledged prior methods.

### P3.advocate_cand X3-OPD: Distilling Reasoning into Large Audio-Language Models via On-Policy Alignment

> The paired exchange test makes a genuinely useful methodological contribution by exactly canceling preferences based on matched categories and measuring residual context dependence through a controlled history intervention. Consistent interactions across three datasets, independent human-annotation checks, and entropy-preserving competitor controls provide unusually informative evidence about what distillation transfers, alongside a computationally efficient student.

### writing_and_presentation_audit 

> Figures 1–4 communicate the diagnostic logic effectively, and the manuscript unusually clearly acknowledges negative results and limitations. Reproducibility would improve substantially with explicit checkpoint-selection rules for IEMOCAP and MELD, eligible-pair counts, unique-turn coverage and matching-threshold sensitivity in the main evaluation.

### P3.verdict_reason X3-OPD: Distilling Reasoning into Large Audio-Language Models via On-Policy Alignment

> Paper_A provides a more distinctive and carefully validated scientific contribution through its diagnostic design, with conclusions appropriately bounded by its negative and inconclusive controls. Paper_B demonstrates meaningful practical gains, but its central algorithmic novelty and causal explanation remain substantially less established because the experimental design confounds several major changes.

### novelty_and_delta_audit 

> The paired exchange test is the genuinely interesting contribution, adapting controlled matching to distinguish reply-specific teacher preferences from aggregate emotion confusions. Its combination of isolated-prediction matching, bidirectional exchange and fixed-pair history removal constitutes a moderate methodological advance. MM-Mixer itself is incremental and derivative, combining established axis-wise mixing, speaker-partitioned attention, distance biases and adaptive gating. Averaging three teachers and minimizing forward KL adds essentially no algorithmic novelty, so the paper's research value rests primarily on the diagnostic framework.
