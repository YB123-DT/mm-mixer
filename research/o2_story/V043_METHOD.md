# MM-Mixer 方法稿主线建议

依据 [v043](https://github.com/YB123-DT/mm-mixer/blob/paper-v043/paper/Main.pdf)。保持三位全输入教师、一个学生、两个训练阶段。本文件是写作方案，未修改稿件。

## 一句话

同样标为开心，一句难在区分开心与兴奋，另一句难在区分开心与中性。MM-Mixer 结合当轮的多模态表现与说话人历史来判断这些区别，再用教师给各候选情绪的概率指导学生学习。

## 标题建议

MM-Mixer: Speaker-Aware Multimodal Mixing and Knowledge Distillation for Emotion Recognition in Conversation

## 主线选择

| 切入点 | 判断 |
|---|---|
| 相同标签下的不同辨别难点 | 主线。能用同一例子解释模型读哪些证据、训练提供什么监督。 |
| 三轴执行顺序更优 | 不主推。历史顺序实验中 MELD 另一个顺序略高。 |
| 多视角教师纠正模态偏差 | 排除。当前三位教师的输入相同。 |

## Introduction 五段

1. 用图 1 的两段构造对话开篇。同样说“太好了”，一个人听到好消息后提高音调，另一人在日常交谈中只略带笑意。两句都标为开心，值得比较的候选却可能不同。说明这是例子。
2. 单一标签能监督正确类别，却没有指明哪些其他情绪值得区分。即使统一做标签平滑，两句同标签话语也获得相同目标。把这点写成监督形式的局限，避免泛称现有研究忽视上下文。
3. 先讲建模。回应别人的好消息和延续自己的兴奋状态，可能需要回看不同的发言。MM-Mixer 在每一轮内先交换文本、声音和表情信息，再分开汇聚本人和他人的发言，由门控决定两者的比重。D 轴更新通道表示。保留三个槽位直至拼接分类。
4. 再讲训练。把两句都标成开心，并未告诉模型兴奋和中性应当各占多少概率。以同一骨干训练三位教师，平均其类别概率，用完整分布训练一个学生。推理只用学生。最强候选用于分析，训练不做候选截断。
5. 贡献依次写框架、受控实验、三个数据集上的性能和适用范围。将同熵对照留到实验部分展开。

## 英文衔接段

Two replies labeled as happy may pose different classification problems. A rise in pitch after good news may make excitement a plausible alternative, whereas a faint smile during a routine exchange may leave the listener uncertain between happiness and neutrality. In both cases, the label identifies the intended class but leaves the competing interpretation unspecified.

We propose MM-Mixer to learn these distinctions from multimodal conversations. Within each turn, the model exchanges information across text, audio, and visual representations. It then weighs the speaker’s own history against the remarks of other participants. To provide supervision beyond the annotated class, we train a single student on the mean predictive distribution of three independently trained MM-Mixer teachers. The distribution preserves how the teachers allocate probability among competing emotions.

## 证据顺序

- 表 1–3 先报学生 WF1，IEMOCAP 73.35、MELD 66.66、M3ED wav2vec 51.30。保留各库输入与选轮说明。M3ED 换 IS10 后蒸馏从 53.79 降至 53.48。
- 表 4 结构行以硬标签模型为基准。去 L 分别下降 8.38、0.65，固定门控分别下降 0.67、0.18。M、D 作为实现细节。蒸馏行比较同一骨干的两种监督，分别提高 1.52、0.31。不能据此推出结构与蒸馏有额外交互收益。
- 表 5 在 IEMOCAP 上完整分布 73.35，保留真类概率而均分其余概率为 71.59，恢复最强候选原概率为 73.34。这是解释训练设计的关键对照。另用同熵随机对照检验候选身份。
- 表 7 同标签、相近置信度内打乱候选，原配对领先 0.61、0.39 点，但区间均含零。不能断言教师准确识别了每句话独有的歧义，或学生已经减少了某个特定类别对的混淆。

## 审稿边界

概率平均和 KL 是常规训练手段。模型贡献应落在轮内交换和分说话人历史建模如何组织，分析贡献应落在如何区分候选身份、软化程度与逐句配对。图 1 中的例子提出问题，不能用作解决问题的证据。
