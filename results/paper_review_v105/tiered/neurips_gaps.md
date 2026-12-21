# 同行差距分析

仅依据盲评意见整理，请对照原文核实。未重新评分。

## 1. [experiment] 核心结论缺乏充分的独立验证。学生训练与配对评估共享教师池，轮换留出的评判教师只能避免直接自评，仍无法排除学生复现教师特有偏好的解释。人工标注上的历史交互效应尚无统计定论。

**位置**：Figure 4

**同行对比**：P1 和 P2 分别肯定了对比论文的预测外推能力和评估异质性研究，认为其科学意义更广。本文的主要差距在于最有力的结果集中于教师一致性，尚未充分证明学生获得了更符合独立人工判断的上下文知识。

**建议**：在现有人工标注子集上，以人工次级标签独立构造配对并重复历史交互检验，报告有效样本量、效应量及对话级 bootstrap 置信区间。若结果仍不确定，将核心结论限定为上下文依赖的教师偏好迁移，并明确区分人工一致性证据。

**依据**：P1.skeptic_cand, P1.verdict_reason, P2.verdict_reason, P3.skeptic_cand, methodology_and_soundness_audit, full_evaluation_and_visual_audit

## 2. [experiment] 尚未证明轮次特异性知识对分类性能提升具有独立贡献。IEMOCAP 上的竞争标签优势在更严格的匹配打乱对照下从 2.53 个百分点缩小至 0.61 个百分点，两个已评估数据集的置信区间均包含零。

**位置**：Table 6

**同行对比**：P3 肯定本文对竞争性解释的区分能力，同时指出对比论文具有更大的实际收益和有意义的监督对照。本文已有较强的诊断设计，但严格对照下的下游收益仍不确定。

**建议**：将保留类别混淆结构的匹配打乱作为主要分类对照，在相同数据划分、训练配置和检查点选择规则下增加配对随机种子。报告各次运行的 WF1 差值及考虑种子和对话变异的置信区间，依据结果限定轮次特异性知识对分类增益的归因。

**依据**：P1.skeptic_cand, P2.skeptic_cand, P3.skeptic_cand, P3.verdict_reason, full_evaluation_and_visual_audit

## 3. [analysis] 配对交换的代数抵消性质容易被过度延伸。公式能够抵消仅由匹配类别决定的偏好，但总变差阈值 0.05 仍允许孤立预测存在回复特异性差异，删除历史也可能引入分布偏移。

**位置**：Equation 14、Figure 3、Figure 4

**同行对比**：P3 将区分竞争性解释视为本文相对优势，P1 和 P2 也肯定了类别偏好的精确抵消性质。现有证据未说明对比论文采用了相同诊断，因此这里的缺口是本文自身识别假设的验证程度。

**建议**：明确写出精确抵消成立的条件，在更严格的匹配阈值下重复交互分析，并报告各阈值的残余总变差、配对覆盖率和置信区间。复用已有的跨对话替换与历史重排干预，在相同配对上检验结论对历史处理方式的敏感性，同时说明上游特征是否已访问上下文。

**依据**：P1.advocate_cand, P2.advocate_cand, P3.verdict_reason, P3.skeptic_cand, methodology_and_soundness_audit, full_evaluation_and_visual_audit

## 4. [writing] 贡献定位应更突出配对交换诊断的独创部分。MM-Mixer 和蒸馏目标主要组合已有技术，且诊断目前仅在一个模型家族和共享教师池中得到验证。

**位置**：Equation 14、Table 4

**同行对比**：P1 和 P2 认为对比论文的研究框架具有更广的科学意义，P3 则认为本文的诊断更具原创性。三者的分歧表明，本文最值得强化的是诊断方法的增量与适用范围，架构创新的证据相对有限。

**建议**：将配对交换诊断列为首要贡献，明确说明它与 Winoground 式匹配原则的联系，以及孤立预测匹配、竞争标签交换和历史交互测量各自新增的能力。结合消融结果区分对话注意力与其他混合模块的贡献，并将跨架构适用性列为待验证问题。逐项核查创新表述是否有对应公式或实验支持。

**依据**：P1.verdict_reason, P2.verdict_reason, P2.skeptic_cand, P3.verdict_reason, novelty_and_delta_audit, full_evaluation_and_visual_audit

## 5. [analysis] 核心配对结果缺少足够醒目的样本覆盖与复现信息，读者难以判断重复使用同一轮次、配对筛选及检查点选择对结果稳定性的影响。

**位置**：Figure 4、Table 6

**同行对比**：P2 肯定对比论文对评估异质性的系统研究，也认可本文更严密的控制设计。本文可进一步展示诊断结果对样本构成和选择程序的依赖程度。现有评述未提供对比论文的配对统计或检查点报告细节。

**建议**：在核心结果旁按数据集和评估条件列出合格配对数、唯一轮次数及覆盖率、每轮参与配对次数的分布、随机种子和检查点选择规则。核对这些统计与实际评估记录是否一致，并补充按唯一轮次等权的敏感性分析，检查高频轮次是否主导结果。

**依据**：P1.skeptic_cand, P2.verdict_reason, P3.advocate_cand, writing_and_presentation_audit

## 盲评原文摘录

### P1.skeptic_cand Scaling Laws for Multimodal Data Mixtures

> The strongest result establishes increased agreement with the supervising teacher ensemble, while the corresponding history interaction for independent human annotations remains statistically inconclusive and confusion-preserving WF1 controls yield intervals containing zero. The architecture largely recombines established components, and shared teachers, limited seeds, and uncertain upstream context restrict the generality of the findings.

### P1.verdict_reason Scaling Laws for Multimodal Data Mixtures

> Paper_B offers a substantially broader scientific contribution through its controlled investigation of multimodal scaling and demonstrated predictive extrapolation, even after discounting its stronger mechanistic and resource-allocation claims. Paper_A presents a compelling diagnostic contribution, but its strongest evidence concerns teacher imitation, with less convincing evidence that contextual transfer improves independently validated emotion recognition.

### P2.verdict_reason Are Evaluation Outcomes Artifacts of Design Choices? Evidence from 1,134 Counterfactual Resume Screening Studies

> Paper B narrowly wins because its literature-grounded experimental framework and evidence of predictable evaluation heterogeneity have broader scientific significance. Paper A offers tighter controls and a genuinely useful diagnostic, but its strongest findings concern teacher fidelity, with weaker evidence that the transferred distinctions improve human-aligned judgments.

### P3.skeptic_cand AffectGPT-RL: Revealing Roles of Reinforcement Learning in Open-Vocabulary Emotion Recognition

> The paired test establishes context-dependent imitation of teachers that also supplied the student's training targets, leaving open whether students acquire more accurate contextual emotion judgments or reproduce teacher-specific biases. The direct human-agreement interactions and matched-shuffling WF1 gains have confidence intervals spanning zero, while shared teachers and uncertain upstream context access further constrain interpretation.

### methodology_and_soundness_audit 

> The masked multimodal mixer, separate speaker attention distributions, and forward-KL decomposition are mathematically coherent, and caching averaged teacher probabilities preserves student gradients. Equation 14 correctly cancels preferences determined solely by the matched categories, but the 0.05 total-variation threshold permits residual reply-specific differences, and removing history introduces distribution shift. Rotating the held-out hard-label judge avoids direct self-scoring, yet every student learned from the same teacher pool that defines its evaluation targets, limiting independent validation of contextual understanding. Figure 2 and Table 5 establish inexpensive downstream inference, although training three teachers, extracting multimodal features, and quadratic dialogue attention remain relevant costs outside the headline efficiency comparison.

### full_evaluation_and_visual_audit 

> Tables 1–3 cover 1,623 IEMOCAP, 2,610 MELD, and 4,201 M3ED test utterances, with MM-Mixer achieving 73.35% versus CSS's 71.51% WF1, 66.66% versus 66.28%, and 51.30% versus ConFilMER's 50.83%, respectively, with the last difference nonsignificant (p = 0.1489). Table 4 shows substantial dependence on dialogue attention on IEMOCAP (73.35% to 65.19%) but marginal contributions from modality and channel mixing, while Table 5 reports an impressive downstream 0.824 ms per turn and 2.61M parameters under heterogeneous input configurations. Figure 3 provides persuasive intervention evidence on 1,121 turns, with secondary-label agreement falling from 67.26% to 57.63% without history and 45.41% with another dialogue, yet remaining 66.99% after reordering. Figure 4 convincingly establishes teacher-relative history interactions of 2.34, 4.72, and 2.70 pp with dialogue-bootstrap intervals excluding zero, but corresponding student improvements against human annotations are only 0.62 and 0.70 pp and their history interactions are inconclusive. Table 6 and the matched-shuffling analysis expose the central qualification: the IEMOCAP competitor advantage shrinks from 2.53 to 0.61 pp under a stronger control, with matched-shuffling intervals including zero on both evaluated datasets, leaving the contribution of turn-specific knowledge to classification gains under-validated.

### P2.skeptic_cand Are Evaluation Outcomes Artifacts of Design Choices? Evidence from 1,134 Counterfactual Resume Screening Studies

> The exchange statistic establishes increased agreement with the teachers, but the corresponding history interaction for direct human agreement remains statistically inconclusive, and matched-shuffling controls yield uncertain downstream benefits. The architecture and distillation objective combine established techniques, leaving the paper's principal novelty dependent on a diagnostic validated within one model family and a shared teacher pool.

### P3.verdict_reason AffectGPT-RL: Revealing Roles of Reinforcement Learning in Open-Vocabulary Emotion Recognition

> Paper A narrowly wins through a more original diagnostic contribution and stronger experimental separation of competing explanations, with conclusions appropriately calibrated to its evidence. Paper B delivers larger practical gains and a meaningful supervised control, but its reliance on optimizing an exploitable benchmark metric leaves greater uncertainty about the scientific advance beyond task-specific optimization.

### P1.advocate_cand Scaling Laws for Multimodal Data Mixtures

> The paired exchange test makes a genuinely useful methodological contribution by mathematically cancelling shared categorical preferences and probing whether distillation transfers reply-specific contextual knowledge. Its combination of human secondary annotations, entropy-matched interventions, confusion-preserving controls, and consistent history interactions across three datasets provides unusually careful evidence about what students learn.

### P2.advocate_cand Are Evaluation Outcomes Artifacts of Design Choices? Evidence from 1,134 Counterfactual Resume Screening Studies

> The paired exchange test makes a precise methodological contribution by exactly canceling category-level preferences while probing whether distillation transfers context-dependent alternatives. Consistent history interactions across three datasets, independent human annotation checks, and entropy-controlled interventions provide unusually careful evidence about what students learn beyond conventional classification accuracy.

### novelty_and_delta_audit 

> The genuinely new contribution is the paired exchange diagnostic that matches isolated predictions, exchanges contextual competitors, and measures how distillation changes pairing preferences with versus without history. Its symmetric scoring provides a useful cancellation property against coarse class-confusion heuristics, although the underlying matching principle resembles Winoground. MM-Mixer itself is incremental engineering combining CubeMLP-style axis decomposition, speaker-conditioned attention, learned gating, and conventional ensemble distillation. The conceptual delta is moderate for evaluation methodology and incremental/derivative for architecture and learning objectives.

### P3.advocate_cand AffectGPT-RL: Revealing Roles of Reinforcement Learning in Open-Vocabulary Emotion Recognition

> The paired exchange test makes a genuinely useful methodological contribution by algebraically cancelling shared categorical preferences and measuring context-dependent transfer on identical matched pairs. Secondary human annotations, history interventions, entropy-preserving controls and consistent interaction effects across three datasets provide unusually careful evidence about what distillation transfers.

### writing_and_presentation_audit 

> The manuscript clearly distinguishes teacher imitation, human agreement, and primary-label accuracy, with unusually candid limitations and informative Figures 1–4. Reproducibility and statistical interpretation would benefit from prominent reporting of eligible pair counts, unique-turn coverage, pair multiplicity, and checkpoint selection procedures alongside the central results.
