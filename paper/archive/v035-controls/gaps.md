# 同行差距分析

仅依据盲评意见整理，请对照原文核实。未重新评分。

## 1. [writing] 逐轮匹配教师竞争类别的收益仍未确立，但论文的主要结论超出了现有对照所支持的范围。

**位置**：表 7、表 8

**同行对比**：均匀随机分配可能引入不合理的竞争类别，主动损害训练。按标签和置信度匹配的打乱对照更接近保留总体混淆偏好，两套语料上的收益区间均包含零。评审同时肯定，固定标注类别概率及排序后的目标分布，使这一干预本身具有复用价值。

**建议**：将匹配打乱设为检验逐轮信息的主要对照，把随机对照的结论限定在 IEMOCAP 的实验设置。逐项核对摘要和结论中的收益表述能否由对应对照及其区间支持。

**依据**：P1.advocate_cand, P1.skeptic_cand, P3.verdict_reason, full_evaluation_and_visual_audit

## 2. [experiment] 逐轮收益的区间以已训练的检查点为条件，现有结果也对留出会话和音频表征敏感。

**位置**：表 7、表 8

**同行对比**：IEMOCAP 最明确的正向结果来自单个留出会话上的随机对照。匹配打乱在两套语料上的估计均有较大不确定性，M3ED 的完整蒸馏收益还随音频表征切换而反转。该反转涉及完整蒸馏，现有证据未说明匹配打乱的效应是否同样敏感。

**建议**：用相同检查点选择规则和配对种子重跑真实分配与匹配打乱，在额外的 IEMOCAP 留出会话以及 M3ED 的两种现有音频表征上报告配对差值。分别呈现会话、种子和音频表征之间的差异，并注明对话自助法区间以哪些检查点为条件。

**依据**：P1.skeptic_cand, P3.skeptic_cand, full_evaluation_and_visual_audit

## 3. [experiment] 现有榜单比较难以归因于架构，英语基线复用的运行也难以追溯。

**位置**：表 1–3

**同行对比**：英语对照使用不同输入表征和训练协议，CSS 与 SDT 各自从十次运行中选出三次复用，选取细节披露有限。CSS 在 MELD 的准确率领先。M3ED 上的 ConFilMER 使用全对话，Ada2I 限于历史，两者的可见上下文不同。

**建议**：公开复用运行的标识、对应代码版本及选取规则。选一个英语基线，在相同冻结特征、数据划分、种子和检查点选择规则下做配对复跑，并检查表中是否同时呈现准确率和加权 F1，以及各基线可见的上下文范围。

**依据**：P2.skeptic_cand, P3.skeptic_cand, writing_and_presentation_audit, full_evaluation_and_visual_audit

## 4. [writing] 架构新颖性的表述超出了消融证据，容易掩盖更有辨识度的目标干预。

**位置**：表 4–5

**同行对比**：MM-Mixer 延续 CubeMLP 式轴分离，并结合因果注意力、门控和概率平均蒸馏。已有消融中，轴顺序变动对应的指标变化小于完整蒸馏相对硬标签的变化。评审肯定的独特贡献是对竞争类别分配的受控检验。

**建议**：在贡献陈述中优先说明目标干预及其适用边界，将 MM-Mixer 描述为实现该实验的架构组合。逐项核对架构主张，将组件效果限定在已有消融实际检验的范围。

**依据**：P2.advocate_cand, P2.skeptic_cand, P3.verdict_reason, novelty_and_delta_audit, full_evaluation_and_visual_audit

## 5. [analysis] 下游注意力的因果掩码只能约束下游模型，端到端因果性取决于冻结特征的生成过程。

**位置**：unlocated

**同行对比**：评审指出英语基线之间的输入特征和训练协议有差异。另有方法审计指出，掩码限制下游模型访问未来轮次，但现有描述未交代上游特征是否使用了这些轮次。

**建议**：补充每种冻结特征的提取上下文。在相同确定性设置下，对选定样本分别用完整对话和截至目标轮的前缀重新提取特征，检查同一目标轮的特征是否一致。若无法核实某路特征的生成过程，将因果性声明限定在已验证的下游注意力范围。

**依据**：P3.skeptic_cand, methodology_and_soundness_audit

## 盲评原文摘录

### P1.advocate_cand Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation

> Paper A isolates which alternative emotion receives the teacher’s residual probability while holding the annotated-class probability and the entire sorted target distribution fixed, showing that the teacher’s choice beats a random alternative by 2.53 weighted F1 points on IEMOCAP. Its label- and confidence-matched shuffle provides a stronger diagnostic by nearly preserving aggregate confusion patterns while testing whether assigning a specific alternative to a specific turn adds value.

### P1.skeptic_cand Locate and Explain: Joint Multimodal Emotion Cause Extraction and Summarization in Conversation

> A random competitor can actively degrade training, and under the stronger matched shuffle the gains shrink to 0.61 and 0.39 weighted F1 points, with both dialogue-bootstrap intervals spanning zero even conditional on the fitted checkpoints. The clearest positive result comes from one held-out IEMOCAP session, leaving limited evidence that teachers convey useful turn-specific information beyond ordinary class confusions.

### P3.verdict_reason Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation

> A provides a reusable intervention that separates competitor identity from target confidence and shows how a stronger control changes the scientific conclusion. B offers a credible fusion result, but the gap between its stated contrastive objective and its claimed mechanism leaves its more distinctive contribution less well established.

### full_evaluation_and_visual_audit 

> Figure 1 illustrates the control with 80% Happy and a 20% allocation to either Excited or Neutral, and Tables 1–3 report three-run results on 1,623 IEMOCAP, 2,610 MELD, and 4,201 M3ED test utterances. Weighted F1 is 73.35 versus CSS at 71.51 on the single held-out IEMOCAP session, 66.66 versus CSS at 66.28 on MELD where CSS leads in accuracy, and 51.30 versus full-dialogue ConFilMER at 50.83 and history-restricted Ada2I at 50.80 on M3ED, with p = 0.1489 against ConFilMER. Tables 4–5 show full-distillation gains over hard labels of 1.52 and 0.31 points on IEMOCAP and MELD, while changing axis order spans just 0.39 and 0.13 points. Table 7 and Figure 4 support the strongest-versus-random contrast on IEMOCAP at +2.53 points with a checkpoint-conditioned 95% interval of [0.43, 4.94], while MELD's +0.51 interval is [−0.27, 1.27]. The headline turn-specific benefit remains under-validated because Table 8's tighter shuffle redirects 46.2% and 56.4% of residual mass on IEMOCAP and M3ED yet yields gains of +0.61 [−1.11, 2.32] and +0.39 [−0.03, 0.84], and M3ED's full-distillation effect reverses when wav2vec is replaced with IS10 audio.

### P3.skeptic_cand Emotion-Wheel-Guided Audio-Referred Text Representation for Multimodal Emotion Recognition in Conversation

> The matched-shuffle confidence intervals include zero on both tested corpora, and the 2.53-point IEMOCAP gain against uniform random competitors comes from a single held-out session where arbitrary competitors can actively harm training. The architecture mostly combines established components, and differences in input features and training protocols weaken the English leaderboard comparisons.

### P2.skeptic_cand EmoS: A High-Fidelity Multimodal Benchmark for Fine-grained Streaming Emotional Understanding

> The uniform-rival baseline can actively degrade training, and the more diagnostic confidence-matched shuffle yields gains of 0.61 and 0.39 weighted-F1 points with intervals spanning zero, leaving the value of turn-specific matching unresolved. The mixer combines familiar components, and the headline English comparisons use differing input representations and previously selected baseline runs, so they provide weak independent evidence of an architectural advance.

### writing_and_presentation_audit 

> The paper defines its target interventions precisely, and the attached Figures 1 and 2 make the illustrative example and training-only teacher path easy to follow. Reproducing the English comparisons requires tracing checkpoint selection through the referenced CSS revision, and the manuscript gives limited detail about how the three reused CSS and SDT runs were selected from ten.

### P2.advocate_cand EmoS: A High-Fidelity Multimodal Benchmark for Fine-grained Streaming Emotional Understanding

> Paper A gives distillation researchers a clean intervention that changes which class receives the teacher's residual probability while preserving the annotated-class probability and the entire sorted target distribution. Its class- and confidence-matched shuffle shows how much the apparent value of teacher guidance depends on the control: the IEMOCAP advantage falls from 2.53 points over a uniform random rival to 0.61 points over reassigned teacher rivals.

### novelty_and_delta_audit 

> The architectural delta is incremental/derivative. MM-Mixer combines CubeMLP-style axis separation with causal attention over same-speaker and other-speaker histories, a learned gate, and conventional probability-averaged distillation. The most original contribution is the experimental control that holds each target's annotated-class probability and entropy fixed while preserving competitor frequencies within label and confidence groups. That control asks a sharper question than a hard-label comparison, but the measured turn-specific gains are too uncertain to establish a substantial empirical advance.

### methodology_and_soundness_audit 

> The fixed-entropy comparison is mathematically sound because moving the residual mass between competitors merely permutes target entries, and the averaged-target KL gives the same student gradients as the mean teacher KL. Figure 2 shows two modality–temporal–feature blocks, a signed 3×3 slot mixer, separate causal attention branches, and three teachers used only in training. The causal mask restricts downstream dialogue attention, while end-to-end causality also depends on how the frozen feature files were generated. Caching targets keeps inference to one downstream student, but the method still requires three teacher fits and target generation, and dense temporal attention scales quadratically with dialogue length.
