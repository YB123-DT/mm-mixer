# 同行差距分析

仅依据盲评意见整理，请对照原文核实。未重新评分。

## 1. [experiment] 最强对照下，教师竞争类别与具体话轮的匹配是否带来额外收益仍未确定。粗粒度置信度分箱、打乱后保持原分配的样本，以及每个种子仅一次打乱，都限制了对照的辨别力。

**位置**：表8

**同行对比**：P1 将受控实验视为 Paper A 的优势，同时指出，随机对手对照支持选择合理的竞争类别，而类别与置信度匹配的对照尚未确立逐话轮匹配的收益。P2 认可这种区分本身的价值，也指出两个已测试语料的区间均跨零。

**建议**：沿用现有模型和教师，为每个学生种子生成多组分层打乱，并补齐 MELD 的同协议结果。核验每个样本的标注类概率和排序后目标分布、各层竞争类别计数均保持不变。报告实际改派比例、各语料的配对差值及区间，并注明估计基于共享教师池。

**依据**：methodology_and_soundness_audit, full_evaluation_and_visual_audit, P1.advocate_cand, P1.verdict_reason, P2.skeptic_cand, P3.skeptic_cand

## 2. [writing] 论文最有辨识度的贡献是固定标注类概率与目标分布后重新分配竞争类别的实验设计。逐话轮收益和架构新颖性的表述需要与各自的证据对齐。

**位置**：表4、表5、表7、表8

**同行对比**：P3 认可 Paper A 将竞争类别身份与教师置信度分离，并认为这一点比 Paper B 的融合结果更能支撑方法层面的贡献。P1 则肯定 Paper B 的配对证据与解释标注具有复用价值，同时质疑 MM-Mixer 的常见组件组合能否独立解释性能差异。

**建议**：将贡献陈述聚焦于受控目标构造及其能回答的问题。结果中并列说明 IEMOCAP 的随机对手对照、硬标签基线和匹配打乱对照，明确随机对手低于硬标签基线、匹配打乱的差值区间跨零。将轴顺序结果表述为已测试顺序之间的差异，并逐条核对摘要和结论中的主张是否有对应对照支持。

**依据**：novelty_and_delta_audit, full_evaluation_and_visual_audit, P1.skeptic_cand, P1.verdict_reason, P3.verdict_reason

## 3. [experiment] 英文语料的模型比较混用了不同输入特征，并复用了此前已选定的基线运行，难以判断报告差异中有多少来自架构。

**位置**：表1–3

**同行对比**：P1 和 P2 的质疑针对 Paper A 的模型间比较条件。已报告的比较中，MM-Mixer 在 MELD 的加权 F1 高于 CSS，CSS 的准确率仍领先。两项指标的排序各有依据，现有比较也保留了输入特征和运行选择的影响。

**建议**：在 IEMOCAP 的既有划分上，用相同输入特征、相同调参预算及相同的验证集选模规则重跑 MM-Mixer 和 CSS。核对最终生效配置，并按种子报告加权 F1、准确率和配对差值。将其余异协议结果标明为参考比较。

**依据**：writing_and_presentation_audit, full_evaluation_and_visual_audit, P1.skeptic_cand, P2.skeptic_cand, P3.skeptic_cand

## 4. [analysis] 下游注意力屏蔽了未来话轮，上游特征提取的上下文范围仍未核实，因此端到端因果性缺少验证。

**位置**：unlocated

**同行对比**：Paper A 已提供下游掩码机制的证据，上游仍待验证。P2 另行指出 Paper B 的核心流式主张也悬而未决。该评价没有提供 Paper B 的特征提取细节，无法据此判断两者的端到端行为。

**建议**：记录各模态提取器在预测时可见的输入范围。对相同前缀和带后续话轮的完整对话运行推理流程，核对前缀话轮的特征与预测是否在数值容差内一致。若检查发现未来话轮依赖，将因果性主张限定在已验证的下游模块。

**依据**：methodology_and_soundness_audit, P2.verdict_reason

## 5. [analysis] 学生参数量只覆盖模型本体，现有成本报告缺少特征提取开销及三位教师的训练开销。

**位置**：unlocated

**同行对比**：P3 质疑现有架构比较能否把性能差异归因于混合器设计。成本比较也有具体的口径缺口，学生参数量已报告，完整流程的开销仍缺量化。评审没有提供可用于比较的同行端到端成本数据。

**建议**：在一个已报告配置上，记录硬件、批量大小及特征缓存状态，分项报告特征提取与学生前向的耗时，以及三位教师各自的训练时长。用阶段日志核对统计范围，并标明教师训练属于离线成本。

**依据**：methodology_and_soundness_audit, writing_and_presentation_audit, P3.skeptic_cand

## 盲评原文摘录

### methodology_and_soundness_audit 

> The matched-entropy construction correctly isolates the allocation of residual probability in a two-class target, and the KL identities correctly justify caching the ensemble mean and decomposing the loss. The class-and-confidence shuffle preserves competitor counts within each stratum, but coarse bins, unchanged assignments, and one shuffle draw per seed limit what the comparison can resolve. Figure 2 shows a feasible two-block student with three frozen teachers used during training, but the parameter counts omit the cost of feature extraction and the paper does not quantify the cost of fitting the three teachers. The downstream attention masks future turns, while the unverified context of upstream feature extractors leaves end-to-end causality unestablished.

### full_evaluation_and_visual_audit 

> Tables 1–3 test on 1,623 IEMOCAP utterances from one held-out session, 2,610 MELD utterances, and 4,201 M3ED utterances, with three runs per row. Against CSS, MM-Mixer reaches 73.35 versus 71.51 WF1 on IEMOCAP and 66.66 versus 66.28 on MELD, where CSS still leads on accuracy, while M3ED reaches 51.30 versus 50.83 for the full-dialogue ConFilMER reference (p = 0.1489) and the student never predicts fear. Table 7 and Figure 4 show gains over random rivals of 2.53 points on IEMOCAP and 0.51 on MELD, with the MELD interval spanning zero, and the IEMOCAP random-rival score of 70.58 falls below the 71.84 hard-label baseline in Table 4. Table 8's stronger, confidence-matched shuffle leaves gains of 0.61 points on IEMOCAP (95% interval −1.11 to 2.32) and 0.39 on M3ED (−0.03 to 0.84), with no corresponding MELD result. Table 5 shows only 0.39 and 0.13 points of spread across tested axis orders on IEMOCAP and MELD, and changing M3ED audio to IS10 reverses the distillation gain from 53.79 to 53.48 WF1, leaving the evidence strongest for the narrow IEMOCAP result against random rivals.

### P1.advocate_cand Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation

> By holding the annotated-label probability and the entire sorted target distribution fixed, Paper A isolates a specific question about distillation and finds that assigning residual mass to the teacher’s leading rival instead of a random rival improves IEMOCAP weighted F1 by 2.53 points. Its agreement analysis and within-label, confidence-matched shuffles distinguish shared class confusions from the harder question of whether matching a rival to a particular turn helps the student.

### P1.verdict_reason Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation

> Paper B narrowly wins because its paired evidence and explanation annotations provide a reusable capability the compared benchmarks lack, even though its baseline gains are modest and grounding is only partially evaluated. Paper A offers the cleaner controlled experiment, but its strongest evidence supports the value of choosing a plausible rival, with the added value of choosing one for the particular turn still uncertain.

### P2.skeptic_cand EmoS: A High-Fidelity Multimodal Benchmark for Fine-grained Streaming Emotional Understanding

> The 2.53-point IEMOCAP gain over random competitors falls to 0.61 points against the label- and confidence-matched shuffle, with intervals spanning zero on both corpora tested with that control. The mixer combines familiar components, and the external rankings are hard to interpret given heterogeneous input features and the reuse of previously selected baseline runs.

### P3.skeptic_cand Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation

> The confidence-matched gains have intervals spanning zero on both tested corpora, and the three student seeds share a teacher pool, so the evidence for turn-specific transfer remains weak. The mixer combines familiar operators, and architecture comparisons with differing feature pipelines and selected baseline runs cannot cleanly attribute the reported gains to its design.

### novelty_and_delta_audit 

> The conceptual and architectural delta is incremental/derivative. MM-Mixer combines CubeMLP-style axis separation with speaker-conditioned causal attention, learned distance penalties, a gate, and standard probability-averaged ensemble distillation. The genuinely distinct contribution is an experimental control that fixes each target's annotated-class probability and entropy while reassigning its leading competitor within class and confidence strata. That control sharpens an existing question about non-target probabilities, but the experiments leave the added value of matching a competitor to an individual turn unresolved.

### P1.skeptic_cand Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation

> The confidence-matched shuffle shrinks the estimated gains to 0.61 points on IEMOCAP and 0.39 on M3ED, with both intervals spanning zero, leaving the turn-specific benefit unresolved under one shared teacher pool per configuration and a single held-out IEMOCAP session. The mixer largely combines familiar components, and English comparisons using model-specific features and previously selected baseline runs provide limited evidence that the architecture accounts for the reported gains.

### P3.verdict_reason Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation

> Paper A makes the stronger scientific contribution by experimentally separating competitor identity from teacher confidence and showing how much class-level confusions can explain. Paper B offers a useful fusion result, but its main methodological claims are less cleanly isolated and its contrastive objective is underspecified for ordinary batch compositions.

### writing_and_presentation_audit 

> Figure 1's illustrative 80/20/0 versus 80/0/20 example makes the entropy control easy to understand, and Figure 2 clearly marks the teacher path as training-only. The manuscript provides detailed settings and acknowledges key limitations, but different English input representations and reuse of previously selected CSS and SDT runs weaken the reproducibility of the head-to-head comparisons.

### P2.verdict_reason EmoS: A High-Fidelity Multimodal Benchmark for Fine-grained Streaming Emotional Understanding

> A wins narrowly because its controlled interventions establish that competitor identity matters on IEMOCAP and quantify how much weaker the evidence is for turn-specific matching. B offers a valuable bilingual resource, but its experiments leave the benefits of curation and the central streaming claim unresolved.
