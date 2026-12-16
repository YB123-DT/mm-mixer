# MM-Mixer 应该讲哪一个研究问题？

[核对过的证据与反例](EVIDENCE.md) · [新框架以来的 185 条记录](INDEX.md) · [等预算替换明细](substitution.csv)

本稿先整理研究材料，再按问题重要性、对照能否隔离机制、反例和可复述性选择主线。只涉及对话级 MM-Mixer。没有修改论文或重新选择实验结果。

## 最强故事

> 一句话可能有几种合理的情绪解读。教师能把这些解读间的区别教给学生，但几位教师一致认可某个解读时，究竟有多少不同的模态证据在支持它？

假设一个人听到好消息后低声说“太好了”。文字支持喜悦，克制的语气让中性也成为可能。三位教师都把中性排在前面，可能共同重视语气。让一位教师只看文字和表情，可以检查缺少语气时是否还有相同判断。这个视角也可能错失关键线索。**实际要解决的问题是，如何让学生利用不同证据条件下的情绪判断，同时保留完整输入提供的有用信息？**

上述情境是示意。独立训练的双模态教师也会改变参数，不能把预测差当成单一模态的因果贡献。现有方法在留出集上给每种视角估一个全局权重，不会为这句话实时选择教师。

## 三条路线的取舍

|顺位|候选主线|最有力的检验|为什么放在这里|
|---|---|---|---|
|1|哪些模态视角值得用来教全模态学生？|同样三位教师，只替换第三位。再在四教师下固定教师池比较等权与拟合权重|两次对照分别对应构造视角和分配权重，能解释为什么不固定删某一路。英语上同构教师仍很强，限制结论范围。|
|2|软目标中，竞争情绪的身份是否重要？|逐句固定真类概率和熵，替换最强候选，再做类内匹配置乱|是很好的分析发现，可以解释为什么保留完整分布。权重估计没有直接拟合竞争情绪，不能把它写成方法唯一解决的问题。|
|3|表示和监督能否同时利用模态互补？|需要在相同训练协议下交叉比较多种骨干与多种监督|适合组织模型图及方法章节。当前实验没有证明轴向结构与多视角监督产生额外协同，暂不把这种协同写成核心发现。|

## 这个故事为什么成立

真正的矛盾是**有价值的相似判断和共同犯错可以同时出现**。IEMOCAP 上在三位教师第一预测有分歧的训练话语中，85.49% 仍有相同的最强竞争类。三位都错的 133 句里也有 89.47% 指向同一个错误类别。两组定义不同，不用二者的差值推断风险。让读者先看到这个问题，再引入教师能观察哪些证据。

关键转折来自固定教师数的替换实验。三个 TAV 在 IEMOCAP 与 MELD 上的均值均高于换入某个双模态教师。换入 AV 对 M3ED① 有利，换入 TV 对④有利。**省略哪个模态都可能丢掉信息，预先指定某一种双模态教师缺少依据。** 随后才能自然引出对称构造 TAV、TV、TA、AV 和在留出数据上估权。这个对照没有证明拟合权重一定最优。

对读者最有用的结论是，在决定添加教师前，先固定数量检验教师看到的证据是否有用。审稿人可以直接检查替换与加权这两个独立对照。三个数据集主结果负责回答最终学生表现如何。同库音频变化只在后文检验适用条件。

## 引言按传统模型论文写

1. **任务与场景。** 同一句正面回应在热烈和克制的表达下，可能分别需要区分喜悦与兴奋、喜悦与中性。第一张图用同标签不同竞争类，注明示意。
2. **研究进展。** 先写说话人历史和多模态融合，再说明硬标签只指定一个类别，软标签让学生看到其他可能的判断。相关工作按任务、融合、蒸馏三段展开。
3. **具体局限。** 教师在接触相同证据时可能重复相同的混淆。增加随机初始化并不保证增加证据来源。删去一条流也可能删去决定性线索。避免泛称整个领域都依赖同构教师。
4. **设计动机。** 让不同教师在不同证据条件下独立学习，再依据留出对话中的表现决定各视角对训练目标的影响。学生保留完整输入。
5. **模型。** 当句先融合，再按说话人取历史。将这一骨干用于不同输入视角，汇总完整情绪概率，训练单个学生。方法里写变量与计算，具体种子、权重、训练成本放实验。
6. **贡献。** 先框架，再写视角构造和监督分析，最后一条统一列三个数据集。

### 建议英文过渡段

A soft target can tell a student which emotions are plausible alternatives for a particular reply. Yet several teachers may favor the same alternative because they rely on the same cue. For instance, a subdued tone may lead multiple teachers to interpret a positive reply as neutral. A teacher trained on words and facial expressions alone can offer a different assessment, but it may also miss the very cue that distinguishes the two emotions. This raises a question for multimodal distillation. Which combinations of evidence should inform the supervision of a student that has access to all available modalities?

We propose MM-Mixer, a speaker-aware model that combines multimodal cues within each turn before attending to earlier turns. During training, we construct teacher views by retaining all modalities or omitting one modality at a time. We estimate a weight for each view on held-out dialogues and combine the resulting emotion distributions into a soft target. At inference, a single student predicts the emotion of the current turn.

### 标题与贡献草案

**MM-Mixer: Distilling Complementary Modality Views for Emotion Recognition in Conversation**

- We present MM-Mixer, an axis-wise dialogue model that combines cues within each utterance before attending separately to turns by the same speaker and by other participants.
- We train a single multimodal student with distributions from full and leave-one-modality-out teachers. We estimate the contribution of each view on held-out dialogues.
- We examine what students learn from competing emotions by controlling target confidence and entropy, and isolate the effect of teacher inputs by replacing one teacher at a fixed ensemble size.
- We evaluate MM-Mixer on IEMOCAP, MELD, and M3ED and identify conditions under which partial-view teachers improve on full-view distillation.

## 实验与图表顺序

|位置|读者的问题|证据选择|
|---|---|---|
|图 1|同一标签还缺什么信息？|沿用两条回复的示意。增加同一判断可能依赖同一条线索的解释，不伪造逐样本权重。|
|图 2|信息怎样流动？|保持 M→L→D 主干，训练侧画四种输入视角、视角内平均、全局加权、单学生。图中区分教师数量和视角数量。|
|表 1–3|与已有模型怎样比较？|一库一表，逐类 F1、ACC、WF1，M3ED 主表固定④。新学生须重算显著性与逐类排名。|
|主消融|整套训练给同一个模型带来什么？|CE → 三 TAV → 四视角。分开报告相对 CE 与相对同构蒸馏的差值。|
|机制对照|改变输入有用，还是教师数量变多？|三教师替一位。四教师池内等权与拟合权重。4、6、12 教师成本与成绩放补充。|
|深入分析|哪些软标签信息值得传递？|固定真类概率和熵换候选，配合匹配置乱。标明这些对照来自三个 TAV。|
|边界条件|什么时候不需要部分视角？|保留英语上同构教师表现，最后放 M3ED 的音频对照与估权划分敏感性。|

## 投稿前最值得补的一项

若主模型定为六教师，优先固定同一池教师，比较**视角等权**与现有拟合权重。等权时 TAV、TV、TA、AV 各占 25%，其中三名 TAV 平分该视角的 25%。六位教师直接平分会让 TAV 占 50%，回答另一个问题。四教师已有这项对照，六教师不能直接借用四教师的增益。此次只做证据整理。

## 重写边界

- 现稿摘要、图 2(c)、Related Work 末段、Methodology 的教师均值公式、主表和 Conclusion 均描述三位同输入教师。若切换主模型必须同步更新，并重算各项比较。不得直接沿用原稿 p 值。
- 固定 TV 混合在④为 55.36，高于四视角六教师的 54.82。英语与①上固定 TV 表现较差。应展示统一规则的取舍，避免宣称每个配置最佳。
- 六教师均值在四种特征设置下均高于 CE。相对同构蒸馏，IEMOCAP 略低，MELD 受估权划分影响。缺少证据证明学生已消除共同错误、能识别真实次要情绪、或每句话都能选到可靠模态。
