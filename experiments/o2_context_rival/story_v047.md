# MM-Mixer 论文主线讨论稿

对应 [v047 主稿](../../paper/Main.tex)。保留原始三教师蒸馏为完整方法的一部分。用下面的问题串起模型和训练。

**当一句回复的主要情绪已经判对时，对话历史还能提供什么值得学生学习的信息？**

第一张图里，有无历史都判为兴奋。读到前文后，最强备选从中性变成了另一位标注者选择的快乐。一个只检查首选标签的评价看不到这次变化。用这句话引出模型如何读前文，再引出训练目标如何保留变化。

## Proposed title

MM-Mixer: Distilling Competing Emotions from Multimodal Dialogue Context

## Introduction draft

Multimodal emotion recognition in conversation (MERC) draws on what people say, how they sound, and what they express visually to interpret each turn in a dialogue \\citep{mmgcn,sdt,dialoguernn}. In Figure~\\ref{fig:turns}, two annotators labeled a reply as excitement and a third chose happiness. Our models predict excitement both with and without the preceding exchange. What changes is their second choice. With the reply alone, they favor neutrality as the alternative. With the conversation, they favor happiness.

Dialogue models track a speaker's emotional state and responses to other participants \\citep{dialoguernn,dialoguegcn}. Yet a one-hot training label gives every excited reply the same target. It leaves open which other emotion a listener might plausibly hear in that particular exchange. This distinction matters even when a model already predicts the annotated emotion correctly.

We introduce \\textbf{\\mm{}} to learn these distinctions from multimodal dialogue. Within each turn, the mixer first combines textual, acoustic, and visual cues. The resulting representation guides two separate searches through the dialogue, one over the speaker's own turns and the other over turns by other participants. A learned gate combines the two sources of context. This ordering allows a cue in the speaker's delivery to influence which earlier remarks the model attends to.

We use knowledge distillation \\citep{kd} to carry these contextual judgments into training. Three independently trained instances of the mixer assign probabilities to the emotion classes for each training turn. A single student learns their average distribution. Two replies can therefore receive the same target probability for excitement and different probabilities for happiness and neutrality. At inference, only the student is needed.

A teacher might frequently pair excitement with happiness simply because the two classes are often confused. To test what the dialogue contributes, we change the history available to the teachers while keeping the student's input intact. We first check whether the teachers' alternatives match other annotators' judgments on turns whose primary prediction stays correct. We then hold the target probability of the annotated emotion fixed and vary which competitors receive the remaining probabilities. This lets us examine what the student learns from the identities of the alternatives at a fixed level of teacher confidence.

## Contributions

- We introduce \\mm{}, a dialogue model that mixes modalities within each turn before attending separately to the speaker's own turns and those of other participants.
- We use distributions from multiple instances of the mixer to supervise a single student and develop controlled comparisons that separate teacher confidence from the assignment of probability to competing emotions.
- We evaluate \\mm{} on IEMOCAP, MELD, and M3ED. On IEMOCAP, access to dialogue history improves agreement with alternative human judgments even when the teachers correctly identify the primary emotion in both conditions.

## Evidence and placement

1. Figure 1 保留原例。引言不堆数字。正文先写模型，再写三教师完整分布蒸馏。条件分布只用于分析，不引入新的训练项。
2. 主结果后先报去蒸馏和骨干消融。IEMOCAP 硬标签 71.84，完整模型 73.35。去 L 的 63.46 对照硬标签行。MELD 对应 66.35、66.66、65.71。M3ED 主配置 50.82 到 51.30，替代音频配置 53.79 到 53.48。保留差异及实际选轮口径。见 [实验记录](../../results/KD_DECISIONS.md)。
3. 分析先回答前文改变了什么。IEMOCAP 有次要标注且两种输入都判对的 564 条中，备选命中率从 57.09% 到 64.72%，原始差为 7.62 个百分点。分母不同于 1,121 条全组。次要标注只用于分析。[原始统计](factorial/both_correct.json)
4. 再问学生能否用到。真类概率和其余概率的数值集合都固定，按当前句重排备选后为 72.45，原始为 73.35。只换数值为 73.21。排序主效应区间跨零，作为方向性证据。重排同说话人历史为 73.39，不主张精确时序不可缺。无关历史使教师本身严重退化，1.66 不宜领衔摘要。[对照](factorial/scores.csv) · [区间](factorial/contrasts.csv)
5. 最后讨论跨库边界。保留一个竞争类在 IEMOCAP 为 73.34，在 MELD 为 66.29，完整分布各为 73.35 和 66.66。支持使用完整分布，不宣称每库只需一个备选。[候选实验](../../results/o2_candidate/README.md)
6. 若主张三教师优于单教师，需同温度、同损失和同选轮。旧单教师对照含 0.7 CE + 0.3 KL，不能与纯 KL 直接相减。[旧协议](../o2_seedkd/README.md) 本稿不主张教师数量最优、概率平均首创或架构与蒸馏存在已验证的协同增益。
