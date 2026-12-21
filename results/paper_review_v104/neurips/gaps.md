# 同行差距分析

仅依据盲评意见整理，请对照原文核实。未重新评分。

## 1. [analysis] 核心结论缺乏独立于蒸馏教师的人类情感标注证据。学生接受三位教师的监督，因此教师一致性的提升存在一定循环论证问题。

**位置**：Figure 4

**同行对比**：P1 认可对照论文在跨模型和训练范式知识迁移方面的实证贡献。本论文虽然验证了上下文依赖的教师一致性，但尚未充分证明这种迁移能够改善人类情感判断的一致性。

**建议**：利用现有独立人工标注，以人类标注的竞争情感作为评价目标，比较蒸馏学生与对应非蒸馏基线在不同对话历史条件下的表现。报告配对效应量及考虑对话内相关性的置信区间，根据结果限定人类情感对齐方面的结论。

**依据**：methodology_and_soundness_audit, full_evaluation_and_visual_audit, fatal_flaw_reason, P1.skeptic_cand, P1.verdict_reason

## 2. [experiment] 话语特异性竞争情感对识别性能的独立贡献尚未得到充分验证。更严格的匹配打乱控制显著缩小了原先观察到的性能优势。

**位置**：Table 6

**同行对比**：P2 认可对照论文通过有效的完全恢复条件和互补失效机制产生具有实际指导意义的发现。本论文的机制诊断具有价值，但其诊断结果能否转化为有效的训练策略仍缺乏可靠证据。

**建议**：将类别与置信度匹配的打乱实验作为主要性能对照，在相同训练配置下补充多个随机种子和配对统计检验，同时保留目标熵控制。报告真实竞争情感分配相对于严格匹配对照的效应量及不确定性，并据此调整性能收益声明。

**依据**：full_evaluation_and_visual_audit, methodology_and_soundness_audit, P1.skeptic_cand, P2.skeptic_cand, P2.verdict_reason

## 3. [analysis] 配对交换检验只能消除由匹配类别决定的系统性偏好，其结果仍可能受到话语层面的混杂因素及历史移除引起的输入分布变化影响。

**位置**：Equation 14; Figure 3; Figure 4

**同行对比**：P3 将受控机制诊断视为本论文相对于依赖模拟器证据和启发式奖励构造的对照论文的主要优势，同时明确指出现有配对检验的混杂控制边界。

**建议**：补充匹配阈值敏感性分析、有效配对数量和独立对话样本数量，并采用对话级重采样估计置信区间。在条件允许时增加历史长度匹配的替换对照，检验观察到的交互效应是否对匹配规则及历史干预方式稳健。

**依据**：methodology_and_soundness_audit, writing_and_presentation_audit, P3.skeptic_cand, P3.verdict_reason

## 4. [writing] 论文对核心原创贡献的定位不足，增量式架构组合可能削弱配对交换检验作为独立研究方法的创新价值。

**位置**：Figure 2; Equation 14; Table 4

**同行对比**：P1 和 P2 均认可配对交换检验的机制诊断价值，但更重视各自对照论文在知识迁移或多模态学习中的广泛科学意义。本论文尚未充分呈现诊断方法的通用研究价值。

**建议**：调整贡献陈述与实验叙事，将配对交换检验及其可辨识条件置于首要位置，明确其能够区分的蒸馏行为、适用假设和解释边界。结合架构消融结果准确界定 MM-Mixer 的增量贡献，并将跨任务适用性表述为有待验证的研究方向。逐项核对贡献声明与现有实验证据。

**依据**：novelty_and_delta_audit, champion_reason, P1.advocate_cand, P1.verdict_reason, P2.verdict_reason

## 5. [analysis] 模型效率评价未完整覆盖训练与特征提取成本，现有结果不足以支持端到端效率优势。

**位置**：Figure 2; Table 5

**同行对比**：P1 指出对照论文的计算效率仍存在不确定性，同时认可本论文的高效识别架构。当前证据能够支撑学生模型的下游推理效率，但尚未形成完整的计算成本比较。

**建议**：补充三位教师与学生的训练时间及计算资源开销，明确上游特征提取成本和下游推理指标的统计范围。在统一硬件与测量协议下核实效率数据，并将复杂度声明限定在实际测量的计算环节。

**依据**：methodology_and_soundness_audit, full_evaluation_and_visual_audit, P1.advocate_cand, P1.verdict_reason

## 盲评原文摘录

### methodology_and_soundness_audit 

> The symmetric exchange statistic in Equation 14 correctly cancels preferences determined exclusively by the matched primary label and isolated-turn competitor, but cannot eliminate finer utterance-level confounders. Holding annotated-class confidence and per-example target entropy fixed in the single-competitor experiments is a technically sound intervention that improves upon conventional distillation ablations. Figure 2 presents a coherent, feasible architecture, although its dense temporal attention retains quadratic dialogue-length complexity and training requires three independently fitted teachers plus the student. The central methodological limitation is that students learn from all three teachers, making subsequent agreement with teacher-defined competitors partially circular and providing limited independent evidence of improved human-aligned emotion recognition.

### full_evaluation_and_visual_audit 

> Tables 1–3 evaluate 1,623 IEMOCAP, 2,610 MELD, and 4,201 M3ED test utterances against established recurrent, graph-based, attention-based, and distillation baselines, with WF1 improvements over the strongest reported competitors of 1.84, 0.38, and 0.47 percentage points respectively, although the M3ED improvement is statistically insignificant (p = 0.1489) and fear F1 is exactly zero. Table 4 shows that temporal attention accounts for the dominant IEMOCAP architectural gain of 8.16 points, while modality and channel mixing contribute only 0.39 and 0.15 points, and Table 5 demonstrates competitive downstream efficiency at 2.61M parameters, 22.22 MFLOPs, and 0.824 ms per utterance while excluding upstream feature extraction and teacher-training costs. Table 6 initially suggests a substantial 2.53-point benefit from selecting the correct competitor over random assignment on IEMOCAP, but the stronger class-and-confidence-matched shuffle reduces this advantage to 0.61 points with a confidence interval containing zero. Figure 3 provides meaningful human-annotation evidence across 1,121 turns, with agreement falling from 67.26% under original history to 57.63% without history and 45.41% under unrelated history, while reordering barely changes agreement at 66.99%. Figure 4 convincingly establishes checkpoint-conditional teacher-matching interactions of 2.34, 4.72, and 2.70 points across the three datasets, with all displayed confidence intervals excluding zero, but direct improvements against independent human annotations of only 0.62 and 0.70 points leave the broader human-alignment claim under-validated.

### fatal_flaw_reason 

> The principal potential veto is the gap between demonstrating context-dependent agreement with teachers that supplied the training targets and demonstrating meaningful transfer of contextually appropriate emotion ambiguity to human-aligned predictions. The stronger matched-shuffling and independent human-annotation comparisons do not establish statistically reliable benefits for the latter interpretation.

### P1.skeptic_cand DeltaPrompts: Escaping the Zero-Delta Trap in Multimodal Distillation

> The strongest evidence for contextual knowledge transfer measures agreement with teachers whose predictions supplied the student's training targets, while improvements in direct agreement with human annotators are small and the history-dependent gains are statistically inconclusive. Moreover, the matched-shuffling performance advantages have confidence intervals encompassing zero, limiting the evidence that turn-specific competing emotions materially improve recognition beyond conventional class-confusion knowledge.

### P1.verdict_reason DeltaPrompts: Escaping the Zero-Delta Trap in Multimodal Distillation

> Paper B makes the more scientifically consequential contribution by connecting prompt disagreement, diversity, and distillation scaling with substantial demonstrated transfer across models and training paradigms. Although its theoretical framing is overstated and computational efficiency remains uncertain, its empirical contribution survives these weaknesses, whereas Paper A's strongest diagnostic findings have limited demonstrated impact on human-validated emotion understanding.

### P2.skeptic_cand When to Align, When to Predict: A Phase Diagram for Multimodal Learning

> The architecture and distillation objective largely combine established techniques, leaving the paired exchange methodology as the principal novelty. The stronger controls substantially reduce the estimated performance benefit, with confidence intervals encompassing zero for matched shuffling and direct human-annotation history interactions, limiting evidence that context-specific competitor transfer materially improves recognition.

### P2.verdict_reason When to Align, When to Predict: A Phase Diagram for Multimodal Learning

> Paper_B narrowly wins because its theoretically motivated comparison addresses a broader and more consequential problem with actionable implications across multimodal learning domains. Its incorrect interpretation of partial recovery materially weakens the diagnostic claims, but the valid full-recovery conditions and complementary failure mechanisms retain sufficient scientific value to outweigh Paper_A's narrower, experimentally careful contribution.

### writing_and_presentation_audit 

> The manuscript is unusually precise about its operational definitions, experimental controls, negative findings, and limitations, with Figures 1–4 directly supporting the experimental narrative. Reproducibility and statistical assessment would benefit from explicit eligible-pair counts, matching-threshold sensitivity, and effective independent sample sizes alongside the paired exchange results.

### P3.skeptic_cand Need-Aware Multi-Objective Reinforcement Learning for Emotionally Intelligent LLM Agents

> The paired exchange test cancels preferences determined by the matched categories but cannot eliminate finer utterance-level confounders or distribution shifts introduced by removing dialogue history. The matched-shuffling performance gains are statistically inconclusive, direct improvements in student agreement with human annotations are small, and MM-Mixer itself largely combines established architectural components.

### P3.verdict_reason Need-Aware Multi-Objective Reinforcement Learning for Emotionally Intelligent LLM Agents

> Paper_A makes a narrower but more convincingly established scientific contribution through controlled experiments that distinguish competing explanations of distillation behavior. Paper_B addresses a potentially broader problem, but its simulator-dependent evidence and heuristic reward construction leave the central claim of improved user-state optimization substantially less established.

### novelty_and_delta_audit 

> The strongest contribution is the paired exchange test, which distinguishes utterance-specific competitor assignment from systematic class-level confusions through symmetric scoring and matched isolated-turn predictions. MM-Mixer itself is an incremental architectural combination of MLP-Mixer, CubeMLP, speaker-aware attention, learned gating, and conventional ensemble knowledge distillation. Averaging frozen teacher distributions and minimizing forward KL divergence are established techniques, with no fundamental optimization innovation. The overall conceptual delta is moderate because the diagnostic methodology provides an independently valuable research contribution beyond the derivative architecture.

### champion_reason 

> A senior PC member could reasonably champion acceptance for the diagnostic methodology, carefully designed controls, honest negative results, and replicated context-dependent teacher-matching effect across three datasets. The incremental architecture and inconclusive independent validation preclude a Best Paper recommendation.

### P1.advocate_cand DeltaPrompts: Escaping the Zero-Delta Trap in Multimodal Distillation

> Paper A introduces a carefully controlled paired exchange test that distinguishes context-dependent transfer of competing emotions from the acquisition of generic class-confusion patterns, offering a diagnostic contribution relevant to knowledge distillation beyond emotion recognition. Its secondary human annotation checks, fixed-entropy interventions, matched shuffling controls, and consistent history-dependent effects across three datasets establish a nuanced empirical contribution alongside an efficient recognition architecture.
