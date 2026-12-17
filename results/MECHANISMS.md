# 按数学机制检索实验

[先看蒸馏结论与重复风险](KD_DECISIONS.md) · [下载筛选表](MECHANISMS.csv) · [原始索引](EXPERIMENT_INDEX.md)

覆盖对话级重构以来的记录，截止 2026-12-17。R001–R178 对应旧 CSV 的数据行，N01–N28 补充后续对照。每条按主要干预归一类。分组代码 K1–K13 与各原实验的 K0、K1 等局部编号无关。

206 条记录覆盖 106 个 O2 结果目录。一个方向可含多次训练，同一训练也可支持多个诊断。不能将条数当作独立方法数或训练次数。训练表示含训练对照，可复用历史结果；诊断表示主要分析已有预测或表示；拟合表示求融合系数；归档表示原记录含多种操作或只按原文收录。分支资料保留原链接。

K 为蒸馏与相关教师诊断，A 为架构，B 为优化与正则，D 为诊断和评测，H 为重构后 O2 定型前的对照。旧单句 AMM、EPIRC 等不在内。跨主题可搜索关键词，例如 MSCR 在 B1，M3ED 特征在 D4，学生几何在 K13。

|组|记录数|主要改变或测量的对象|
|---|---:|---|
|[K1 教师构成与集成预算](#k1)|10|改变教师数量、架构或代际。集成推理另算成本。|
|[K2 蒸馏强度与尺度](#k2)|8|改变温度、硬软标签配比或逐句标准化。|
|[K3 教师轨迹与可见信息](#k3)|5|改变教师训练阶段、交叉拟合或可见的历史和未来。|
|[K4 蒸馏基线迁移](#k4)|5|复现 CSS 类监督，分离种子、折和超参数。|
|[K5 共识与互补诊断](#k5)|16|统计错误集合、JS、条件正确率或干预响应。诊断不代表蒸馏泛化。|
|[K6 概率聚合与教师选择](#k6)|10|改变教师权重 w 或聚合空间，区分逐批、全局和逐句。|
|[K7 真类质量与竞争分布](#k7)|17|分解 q=(a,(1−a)r)，分别干预真类质量 a、候选身份和相对次序 r。|
|[K8 错误教师与边界纠正](#k8)|2|改变错误样本的监督或竞争类间隔，检查学生能否反超。|
|[K9 额外标注与模拟](#k9)|6|用真实投票或代理估计候选分布。先确认额外标签预算。|
|[K10 模态依赖与排序校准](#k10)|7|用单模态、删模态、训练阶段或排序修正目标。|
|[K11 教师输入与特化](#k11)|4|改变教师实际看见的模态，或对照只遮学生输入。|
|[K12 关系与表示迁移](#k12)|4|在输出分布之外约束话语对、隐空间或时间变化。|
|[K13 学生优化与隐空间监督](#k13)|4|保持教师目标来源，改变学生损失、更新或训练样本。|
|[A1 O2 轴与顺序](#a1)|5|改变轴、层数、轴顺序或拆除具体操作。|
|[A2 M 轴特征映射](#a2)|11|替换跨模态算子、投影或图滤波，比较通道分组和非线性。|
|[A3 跨时间跨模态传播](#a3)|5|改变 QKV 来源、时间与模态连接、时滞或筛选。|
|[A4 上下文方向与感受野](#a4)|5|干预历史范围、注意力头、双向路径或模型容量。|
|[A5 递推与状态更新](#a5)|7|共享块反复计算，或用历史预测、差分和观测更新。|
|[B1 模态平衡与正则](#b1)|7|改变输入失活、负学习或敏感度约束。MSCR 含 CE 和 KD 两种底座。|
|[B2 梯度冲突与优化路径](#b2)|4|区分样本分组、参数投影与架构间训练轨迹。|
|[B3 初始化与复现波动](#b3)|4|固定其余因素检查初始化和随机性。|
|[B4 损失与边界](#b4)|2|检查损失函数、距离项及选轮差异。|
|[D1 槽位与输入归因](#d1)|5|分解分类头贡献、检验表示相似性或声学偏差。|
|[D2 路径干预](#d2)|6|冻结后改变某条边、层、路径或传播距离，区分重新训练。|
|[D3 说话人与情境泛化](#d3)|5|比较跨场次、同异说话人、情绪变化与标注分歧。|
|[D4 数据和评测协议](#d4)|3|独立复现、特征比较及数据集内调参。|
|[H1 前身训练协议](#h1)|8|对话级重构初期的基线、训练预算及学习率。|
|[H2 前身输入与辅助头](#h2)|6|物理缺失、输入干预、熵反馈及辅助监督。|
|[H3 前身路由与时间建模](#h3)|13|Run A、C1、F1-linear 等的时序、M 轴与残差变体。|
|[H4 前身读出与参数共享](#h4)|7|拼接、独立 FFN、类别权重、特征校准。|
|[H5 前身冲突与捷径](#h5)|5|子集干预、稳定翻转、冲突与微扰。|

<a id="k1"></a>
## K1 教师构成与集成预算

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R001|训练|[跨种子同构教师](../results/o2_seedkd)|O2 三教师概率平均，硬 CE 0.7 + KL 0.3，学生独立训练。|
|R002|训练|[单教师对照](../results/o2_singlekd)|同种子单教师与三教师逐类、逐句翻转。λ=0.3，不可直接解释纯 KL 的增量。|
|R003|训练|[教师数量](../results/o2_kd_count)|IEMOCAP 1–5 位教师、不同组合与配对。2–5 位均值跨度约 0.09，未见数量单调收益。|
|R004|训练|[MELD 教师数](../results/o2_kd_count/meld/summary.csv)|λ=0.3 时单教师 66.47，三教师 66.40，五教师 66.38。不能外推到 λ=1。|
|R016|归档|[集成推理](../results/o2_ensemble)|三个模型的概率平均，用于区别集成自身与单学生成绩。|
|R017|诊断|[集成与学生](../results/o2_peak_gain)|教师概率集成、原模型、单学生峰值及差异。|
|R018|训练|[跨代蒸馏](../results/o2_generations)|第一代学生再做教师，检查第二代的增益。|
|R020|训练|[异构教师](../results/o2_hetero)|MELD 的 O2、CSS、SDT、CDCP 单教师及 A/B/C 组合、同构平均。|
|N07|训练|[四教师等权与加权](../results/o2_lomo_four)|每个视角一位，对照十二位。|
|N08|训练|[六教师加权](../results/o2_lomo_six)|三位 TAV 和三位双模态各一，沿用单种子估计权重。|

<a id="k2"></a>
## K2 蒸馏强度与尺度

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R005|训练|[温度与权重首扫](../results/o2_kd_grid)|IEMOCAP 第一代蒸馏的 T × λ。|
|R006|训练|[逐话语 Logit Z-score KD](../results/o2_zkd)|T=λ=1，三位 TAV 教师分别标准化后平均。IEMOCAP 与 M3ED④ 的 Z0 原始、Z1 仅教师、Z2 仅学生、Z3 双端。双端相对原始分别 −0.09、+0.14 个百分点，均仅一个种子提升。|
|R014|训练|[扩展网格与纯蒸馏](../results/o2_kd_extended)|IEMOCAP、MELD，T=0.5–2，λ 至 1。锁定 T=1、λ=1 作为统一参考。|
|R019|训练|[跨代温度](../results/o2_kd_temperature)|调整教师分布温度、比较不同代的概率信息。|
|R027|训练|[不确定性加权](../results/o2_beta)|Beta-KD 适配，固定混合、全局、教师级、逐句逐教师精度系数。|
|R174|归档|[M3ED① 蒸馏权重](../results/o2_m3ed/weight)|降低 λ，固定温度。|
|R175|归档|[M3ED① 测试峰值](../results/o2_m3ed/peak)|λ 从 0 到 1，峰值和验证选轮并列。|
|N10|训练|[四教师学生调参](../results/o2_meld4_tune)|MELD 单独划分，学习率与 dropout，独立于 MELD-B。|

<a id="k3"></a>
## K3 教师轨迹与可见信息

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R007|训练|[分阶段教师蒸馏](../results/o2_phase)|五阶段固定平均、正序、倒序。固定平均相对原三教师在 IEMOCAP、M3ED①、④ 分别为 −0.40、+0.27、−0.33 个百分点。|
|R028|训练|[时间特权信息](../results/o2_p5)|教师看未来 0、1、2 句或更长上下文，学生保持因果。与双向学生分开。|
|R051|训练|[固定教师阶段](../results/o2_kd_stages)|IEMOCAP 多个固定 epoch 教师，学生预算固定，分析训练进度。|
|R052|训练|[跨特征阶段](../results/o2_kd_cross_stage)|MELD 与 M3ED 不同进度，检查泛化和过早拟合。|
|R053|训练|[场次交叉拟合](../results/o2_kd_folds)|OOF 与见过学生样本的教师，固定学生训练阶段。|

<a id="k4"></a>
## K4 蒸馏基线迁移

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R021|训练|[CSS 式蒸馏](../results/o2_csskd)|软监督分项与原实现对齐，初期用四个留出场次。|
|R022|训练|[第五场复跑](../results/o2_csskd_ses05)|单独核对 Session 5 的 CSS 式蒸馏与 CE。|
|R023|训练|[额外随机种子](../results/o2_csskd_seeds)|种子 42–45，检查偶然高峰。|
|R024|训练|[第五场超参](../results/o2_kdtune)|学习率、dropout 和蒸馏设置的探索性比较。|
|R025|训练|[MELD P1](../results/o2_meld_tune)|配方搜索与种子配对验证。|

<a id="k5"></a>
## K5 共识与互补诊断

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R015|诊断|[全错、分歧、类别坍缩](../results/o2_kd_extended/pure)|测试分歧组 IEMOCAP ACC 46.14→54.80，MELD 36.91→38.20。三教师均错时学生命中率 4.00% 和 0.52%。事后分组不能证明因果。|
|R030|诊断|[分歧收益分层](../results/o2_kd_evidence)|正确教师数、JS 分位、置信度选教师、模态槽位增量，参照为单教师。|
|R031|诊断|[熵与概率来源](../results/o2_kd_entropy)|平均熵分解、第二名来源。IEMOCAP 94.40% 的 JS 来自真类与其余类总质量分歧，不等于 94.40% 的性能贡献。|
|R032|诊断|[候选共识](../results/o2_kd_consensus)|真类置信跨度、第一竞争类、同类置乱期望。IEMOCAP 首选分歧时 85.49% 的首选竞争类相同。|
|R033|诊断|[均值之外的信息](../results/o2_kd_mean)|探针检验均值以外的教师信息是否有增量预测价值。|
|R034|诊断|[唯一正确教师](../results/o2_kd_minority)|少数正确者的删模态翻转、真实类对竞争类间隔。|
|R055|诊断|[模型间共错](../results/o2_kd_views)|教师与学生错误 Jaccard、共同盲区、表示相似度、移除输入后翻转。|
|R063|归档|[同构教师冗余](../results/o2_redundancy)|JS 删除向量余弦、主导模态、逆相似度加权、少数投票、独特教师，未救回原平均也错的三教师全错样本。|
|R064|诊断|[共同干扰](../results/o2_redundancy/interference.csv)|共同删除后真类概率增加 5 或 10 个百分点、同时纠正与类内随机期望。|
|R065|诊断|[跨教师干扰选择](../results/o2_redundancy/transfer.csv)|轮流用一位教师选 JS、Gain 或乘积，检验另两位的纠错与新错。使用标签的诊断。|
|R067|诊断|[跨对话候选判断](../results/o2_rival_support/heldout.csv)|候选质量的留出检查，另见同目录 cv_runs 与 cv_summary。|
|N02|诊断|[四视角独立质量](../results/o2_view_quality)|seed 42 教师的 NLL、Brier、条件误差和人工次选命中。|
|N15|诊断|[按预测情绪对选择教师](../results/o2_teacher_pair_audit)|按 TAV 前二类分组，跨划分统计纠错与误伤。单种子，未训练学生。|
|N16|诊断|[学生最强竞争类错配](../experiments/o2_rival_audit)|以学生最强非真类为方向，检查教师竞争类和概率。|
|N17|诊断|[槽位证据与反事实](../experiments/o2_rival_audit/evidence.md)|对照间隔分解、删模态及屏蔽历史。不能将槽位视为纯输入。|
|N26|诊断|[历史与人类次要标注](../experiments/o2_context_rival/factorial/)|固定当前输入，检查单句、同人历史重排和主类都正确子集。|

<a id="k6"></a>
## K6 概率聚合与教师选择

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R035|训练|[唯一正确者加权](../results/o2_kd_vote)|0.6/0.2/0.2，加权后的真类质量匹配对照。|
|R038|训练|[自适应平均与课程 E0–E3](../results/o2_e)|每批优化教师权重、逐步增加竞争类、反向课程。未实现跨库稳定提升。|
|R039|训练|[M3ED 候选迁移](../results/o2_e/M3ED.md)|①④ 同时列出测试峰值与验证选轮后的测试值。|
|N03|拟合|[NLL 与 Brier 单纯形](../results/o2_view_quality/simplex.csv)|在同批预测上求四视角最优权重，英语含测试集探索。|
|N04|拟合|[内部留出 Brier](../results/o2_lomo_brier)|训练校准教师，仅估计权重，未在本记录训练学生。|
|N09|训练|[固定教师池等权](../results/o2_table5)|六教师等权、四视角等权、六 TAV，以及已有六教师 Brier。|
|N11|训练|[校温后 NLL 收缩](../experiments/o2_calpool/scores.csv)|IEMOCAP 单种子校准，按教师等权先验正则化，几何池。|
|N12|训练|[Reg-Brier Linear](../experiments/o2_calpool/reg_scores.csv)|未校温概率上拟合 Brier + 0.05 KL，算术池。MELD-B 单种子校准代理。|
|N13|训练|[Cal-PoE Prior](../experiments/o2_calpool/reg_scores.csv)|按视角校温后用固定先验对数池。MELD-B 同上。|
|N14|训练|[Cal-PoE Reg-Brier](../experiments/o2_calpool/reg_scores.csv)|温度与正则权重共同使用，仍为全局系数。MELD-B 同上。|

<a id="k7"></a>
## K7 真类质量与竞争分布

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R029|训练|[拆分监督来源](../results/o2_kd_parts)|标签平滑、真类概率加权、仅正确教师、仅目标类项或非目标类项、CE、单教师与三教师。|
|R036|训练|[均分非真类](../results/o2_uniform)|保留每句真类概率，其余均分。|
|R037|训练|[最强竞争类 K0–K5](../results/o2_candidate)|完整、均分、保留真类与最强候选、全部余量给最强或随机类。IEMOCAP 73.35、71.59、73.34、73.11、70.58。|
|R040|训练|[固定 Top-2、Top-3](../results/o2_e/fixed.md)|全程不变的候选数、候选质量覆盖与共识。IEMOCAP 73.31、73.23。|
|R041|训练|[候选置乱](../results/o2_e/shuffle.md)|同真类打乱首选候选，保持类别计数、每句真类概率与熵。|
|R042|训练|[置信度匹配置乱](../results/o2_e/matched.md)|进一步按真类概率分箱，控制话语难度。M3ED④ 原配对优于匹配置乱，IEMOCAP 区间跨零。|
|R043|诊断|[学生保留什么](../results/o2_e/retention.md)|教师与学生的最强竞争类别一致率、非真类 Spearman 排名相关。|
|R044|训练|[置信度与竞争分布解耦](../results/o2_e/conditional.md)|平均乘积与乘积平均、两票一票门控、匹配随机。全量解耦 IEMOCAP 73.47，④ 51.62，未稳定获益。|
|R045|训练|[竞争类条件 KL](../results/o2_e/strength.md)|拆分二元真类 KL 与其余类条件 KL，改变 r 的倍数及固定系数。没有统一提升。|
|R048|训练|[错误排序修正](../results/o2_rival)|pool、mass、partial，对齐真类质量后再比较竞争类重分配。|
|R059|训练|[质量匹配](../results/o2_kd_mass_controls)|TA、AV、早期 TV、温度匹配、同类别难度排序。|
|R066|训练|[同类先验和混淆对照](../results/o2_rival_support/competition.csv)|cehalf、centroid、return、directed、flat，以及投票混合、只换质量、只换候选、分层打乱、同类平均。|
|N05|训练|[双视角 Mass 网格](../results/o2_mass_grid)|改变 TV 对真类质量的贡献，固定 TAV 竞争类条件分布。|
|N06|训练|[十二教师 Full 与 Mass](../results/o2_lomo_students)|四视角各三位，比较整分布和只换真类质量。|
|N25|训练|[历史竞争分布 D4/D2](../experiments/o2_context_rival/)|固定完整主类质量，替换全部非真类分布。|
|N27|训练|[竞争排序与概率形状](../experiments/o2_context_rival/factorial/)|交叉交换非真类排序和排序后概率，成对等熵。|
|N28|训练|[重排历史蒸馏](../experiments/o2_context_rival/factorial/)|仅打乱同说话人的历史特征，保留主类质量及学生输入。|

<a id="k8"></a>
## K8 错误教师与边界纠正

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R046|训练|[教师错误纠正](../results/o2_e/correction.md)|仅错例软硬混合、完全替换、全局等预算、边界概率转移、释放与重复、成对视图及一致性对照。|
|R047|训练|[纠错分项](../results/o2_e/correction_summary.csv)|change 跨轮对数赔率、release 解除成对 KL、repeat 双 dropout 一致性、boundary 边界、errors/uniform/replace，mixture、pairmean、twice、agree、stop。|

<a id="k9"></a>
## K9 额外标注与模拟

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R049|训练|[人工投票额外监督](../results/o2_rival_support)|只改候选、无额外候选时硬标签、两者联合、直接票分布与标注预算。IEMOCAP 74.00 用了额外标注。|
|R050|训练|[模仿投票](../results/o2_vote_mimic)|教师熵百分位、固定质量、真实投票质量、人工分布。教师熵替代没有复现 IEMOCAP 的人工监督提升。|
|R068|训练|[多人标注与主标签](../results/o2_rival_support/co)|联合选择比例、反转、重分配，训练、回放与配对。|
|R069|训练|[分清晰与有候选话语](../results/o2_rival_support/clear)|无候选时采用硬标签、同数量随机硬标签；另比较按主类误差选择、均匀混合、分层置乱。|
|R070|训练|[标注预算](../results/o2_rival_support/budget)|固定教师数下对比 onece、onevote、allvotes、halfvote，另列六教师。|
|R071|训练|[标注员集合](../results/o2_rival_support/panel)|候选先归一或后归一、句内打乱、投票教师及 panelid、panelcross、panelmix。|

<a id="k10"></a>
## K10 模态依赖与排序校准

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R054|诊断|[模态轨迹](../results/o2_kd_axes)|only、drop、输入与输出槽位、真类 margin 的训练和测试变化。|
|R056|诊断|[依赖传递](../results/o2_kd_transfer)|删模态对教师与学生的影响及训练与测试差距。|
|R057|诊断|[模态响应继承](../results/o2_kd_student)|匹配完整输入预测再比较删除后的响应、纠错与损失。|
|R058|训练|[音频删除与去饱和](../results/o2_kd_attenuate)|修正训练话语的真类质量，保留或替换其余分配。|
|R060|训练|[早晚期排序](../results/o2_kd_time_rank)|真类置信轨迹、训练阶段和排名信息。|
|R061|训练|[FinalRank](../results/o2_kd_final_rank)|最终教师概率排序变换与打乱控制。FinalRank 是目标构造方式，和学生选轮有区别。|
|R062|训练|[R0–R3](../results/o2_kd_rank_sensitivity)|均值、排序、敏感度、两者联合。固定阶段，跨特征结果不一致。|

<a id="k11"></a>
## K11 教师输入与特化

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R072|训练|[同一对话换特征](../results/o2_view_transfer/replication.csv)|②③ 补测完整+TV，验证替换音频后效应是否相反。|
|R073|训练|[完整与缺失视图](../results/o2_view_transfer)|独立 TV、六 TAV、TV-only、原教师二次推理、学生遮音频或文本、教师 LA、mass、rivals、共同盲区恢复、M3ED②③复核。|
|R074|训练|[顺序训练的三位 TAV 教师](../experiments/o2_gainkd)|第一位不变，第二位按 Gain，第三位按共同 Gain，阈值 0.05，遮蔽概率 0.30。|
|R075|训练|[等预算模态替换](../experiments/o2_three_views)|原 0、1 两位不动，种子 42 分别替换为 TV、AV、TA。只在①④及两个英文数据配置进行。|

<a id="k12"></a>
## K12 关系与表示迁移

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R026|训练|[对话关系蒸馏](../results/o2_relation)|先平均概率再算话语 Gram、先算 Gram 再平均、仅 KL。固定轮次。|
|N18|训练|[同说话人跨轮间隔变化](../experiments/o2_motion/scores.csv)|教师逐人计算当前及上次同说话人对数赔率差再汇总。IEMOCAP 73.20。|
|N19|诊断|[教师结构一致性](../experiments/o2_struct/results.md)|扣除概率相似后，检查隐空间几何、同异说话人注意力及门控。|
|N20|训练|[隐空间几何蒸馏](../experiments/o2_struct/results.md)|KL 加几何监督，三个配置 WF1 均值均下降。仅训练几何项。|

<a id="k13"></a>
## K13 学生优化与隐空间监督

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|N21|训练|[G1 SupCon](../experiments/o2_g14/results.md)|投影至 128 维，监督对比权重 0.05。|
|N22|训练|[G2 类原型](../experiments/o2_g14/results.md)|投影后可学习单位球面原型，权重 0.05。|
|N23|训练|[G3 SAM](../experiments/o2_g14/results.md)|KL 基础上半径 0.05 的二次扰动更新，非 ASAM。|
|N24|训练|[G4 Manifold Mixup](../experiments/o2_g14/results.md)|最后线性头前混合表示及软标签，与分类 logits 混合等价。|

<a id="a1"></a>
## A1 O2 轴与顺序

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R077|训练|[冻结与重训四项](../results/o2_axes)|QK 与 V 来源解耦、分头联合混合、FFN 秩 128、跨层共享。|
|R086|训练|[分层 M 重训](../results/o2_stages_20261212)|区分 M1、M2 的作用。|
|R165|归档|[O0–O3](../results/dialogue_css_block_order_20261211)|LMD+MLD、LMD×2、MLD×2、MLD+LMD。O2 采用 MLD×2。|
|R166|归档|[堆叠深度](../results/dialogue_css_depth_20261211)|独立参数下比较 O0/O2 的 2、3、4 层，与共享迭代区分。|
|N01|训练|[O2 原位结构消融](../results/o2_component/summary.csv)|双层同步去 M、L、D，合并同异说话人，移除距离衰减或改固定门控。|

<a id="a2"></a>
## A2 M 轴特征映射

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R091|归档|[变换算子](../results/o2_operators)|有向边通道旋转、Kronecker 展开、角度学习率。|
|R093|归档|[条件残差化与图滤波](../results/o2_residual_graph)|留一槽岭回归、均值与偏差分解、仅首层方案。|
|R094|归档|[双分支与投影](../results/o2_branch)|graph、linear、shrink、project，冻结重绑。|
|R095|归档|[独立 Value](../results/o2_value)|G1/G2 与 Graph、shrink 比较。|
|R098|归档|[接近基线的结构复查](../results/o2_shortlist)|重审第一层 Kron、双层 Kron、旋转、图及联合混合。|
|R099|归档|[四视角 Mixer](../results/o2_views)|四组 64 维，同视角与跨视角。|
|R100|归档|[小规模 Mixer 改写](../results/o2_hirelocal)|Hire 和 Local/Global。|
|R101|归档|[扩大 Mixer 变体](../results/o2_wide)|Hire、Local/Global、Dense、Shuffle、History。|
|R108|归档|[有符号矩阵谱性质](../results/o2_spectral)|正交初始化、训练期维持、配方与额外种子。|
|R109|归档|[谱方法外推](../results/o2_spectral_meld)|MELD 对照。|
|R110|归档|[放松正交约束](../results/o2_relax)|第五场对照。|

<a id="a3"></a>
## A3 跨时间跨模态传播

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R078|归档|[联合时间模态边](../results/o2_joint_ml)|直接跨时间跨模态交互与原 M→L 串行分解。|
|R079|归档|[显式时滞](../results/o2_lag36)|增加 36 个时滞系数，检验来源模态与滞后关系。|
|R080|归档|[软时滞门控](../results/o2_softlag)|保留原更新，调节附加时滞消息。|
|R081|归档|[关系筛选](../results/o2_filter)|静态和样本动态选择、关闭内容项的反事实干预。|
|R085|归档|[跨层信息来源](../results/o2_source12)|第一、二层传播路径与来源组合。|

<a id="a4"></a>
## A4 上下文方向与感受野

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R082|诊断|[历史距离](../results/o2_horizon)|不同距离的因果历史依赖诊断。|
|R083|诊断|[短程与长程头](../results/o2_heads)|冻结注意力头干预。|
|R084|归档|[短程头门控](../results/o2_headgate)|因果局部信息调制。|
|R089|归档|[方向性](../results/o2_direction)|过去、未来与方向对照。|
|R090|归档|[平行双路与扩宽](../results/o2_parallel)|单因果、单双向、正向+反向、等参双正向，扩宽与约 30M 容量。未来可见组只适合离线。|

<a id="a5"></a>
## A5 递推与状态更新

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R087|训练|[共享块迭代](../results/o2_iter)|共享一块运行 1–4 步，重引入输入，检查输出变化。|
|R088|训练|[多步情绪判别](../results/o2_refine)|四步迭代与中间监督、分类反馈变体。|
|R128|归档|[说话人历史差分](../results/o2_contrast)|历史摘要、当前减同人或异人、仅减异人。|
|R129|归档|[第二层差分](../results/o2_diff)|跨模态差分与时间关系。|
|R130|归档|[预测与观测](../results/o2_state)|说话人状态递推和情绪判断。|
|R131|归档|[状态替换 L](../results/o2_state_axes)|W2、W3，比较 WF1、转折、延续与历史误导。|
|R132|归档|[状态动态门控](../results/o2_gate)|W4 动态分配 L 轴状态信息。|

<a id="b1"></a>
## B1 模态平衡与正则

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R008|训练|[MSCR](../results/o2_mscr)|CE 和三教师 KD 分别叠加三模态 MSCR，M3ED④ 两组峰值均约 +0.025。含逐轮 JS 和门控。|
|R009|训练|[MSCR 门控](../results/o2_mscr/gates)|CE 主任务。固定门控在 IEMOCAP 达到 72.00。M3ED④ 两种门控均增强正则，音频 JS 变化很小。|
|R010|训练|[MSCR 投影与权重](../results/o2_mscr/projection)|M3ED④ 接通投影梯度并提高反主导权重。M8 测试峰值 53.54，验证选轮测试 53.45。|
|R011|训练|[MSCR 扩库](../results/o2_mscr/cross)|三档常开与 JS 门控。动态门控在 M3ED④ 达 53.96，在 MELD 低于 CE 1.31 个百分点。|
|R012|训练|[过拟合感知门控](../results/o2_mscr/gap)|IEMOCAP 96 段训练、24 段门控。Gap 70.53，CE 70.65。三个种子均主要选中音频。|
|R013|训练|[上下文 MNL](../results/o2_mnl)|共享 L/D 跳过 M，控制辅助 CE 和接收方额外 CE。未见跨库稳定收益。|
|R076|训练|[零教师对照](../results/o2_brake)|训练期模态失活与槽位边际约束，另查输入依赖变化。|

<a id="b2"></a>
## B2 梯度冲突与优化路径

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R092|归档|[训练干扰](../results/o2_training)|旋转分支与原始优化轨迹。|
|R096|诊断|[梯度冲突诊断](../results/o2_ce_groups)|音视频改对、改错样本的 CE 梯度相似性。|
|R097|训练|[梯度解耦](../results/o2_mgrad)|保护互补学习，抑制干扰梯度，检查跨数据集效果。|
|R122|诊断|[梯度视角](../results/o2_scale_20261212/GRADVIEW.md)|共享梯度与出口可替代性。|

<a id="b3"></a>
## B3 初始化与复现波动

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R104|归档|[随机性分解](../results/o2_seed_split)|27 个初始化、顺序、GPU 随机数组合。|
|R105|归档|[初始化交换](../results/o2_init_swap)|不同随机初始化的影响。|
|R106|归档|[初始化方案](../results/o2_init_policy)|0、1、42 的多种策略运行记录。|
|R107|归档|[初始化复核](../results/o2_init_confirm)|43、44、45 的追加运行记录。|

<a id="b4"></a>
## B4 损失与边界

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R111|诊断|[损失峰值轨迹](../results/o2_losses_20261212/trajectory)|逐种子最高轮、逐轮均值的峰值及选择偏差。|
|R112|归档|[损失与决策距离](../results/o2_losses_20261212)|训练期 Logit Adjustment 0.25/0.50/0.75、DARTS 非对称约束。|

<a id="d1"></a>
## D1 槽位与输入归因

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R103|归档|[声学说话人基线](../results/o2_speakerprobe)|音频出边去均值诊断。|
|R113|诊断|[三层尺度诊断](../results/o2_scale_20261212)|输入与出口范数、带符号 logit 和 margin 贡献、分类头权重、类别幅度、边界距离、置信度。|
|R114|诊断|[匹配类别对](../results/o2_scale_20261212/PAIRS.md)|近邻错、少数类→Neutral、槽位与偏置。|
|R115|诊断|[槽位同质性](../results/o2_scale_20261212/CLOSURE.md)|输入与出口余弦及独立单模态共错。|
|R123|诊断|[架构同质性](../results/o2_similarity)|表示相似与错误集合重合。|

<a id="d2"></a>
## D2 路径干预

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R116|诊断|[六条有向边](../results/o2_scale_20261212/EDGES.md)|IEMOCAP 冻结删边。|
|R117|诊断|[逐层逐边](../results/o2_scale_20261212/LAYER_EDGES.md)|第一层、第二层分别删除。|
|R118|诊断|[有向路径](../results/o2_scale_20261212/PATHS.md)|传播路径干预、路径拆分与滞后。|
|R119|诊断|[传播分量](../results/o2_scale_20261212/SPLIT_PATHS.md)|拆分路径，核查跨层作用。|
|R120|诊断|[T/A 跨层](../results/o2_scale_20261212/TA_LAYERS.md)|文本和声学路径的层间差异。|
|R121|诊断|[历史滞后](../results/o2_scale_20261212/LAG.md)|滞后干预证据。|

<a id="d3"></a>
## D3 说话人与情境泛化

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R102|归档|[边的跨场次稳定性](../results/o2_edgecv)|有向交互在不同留出场次是否一致。|
|R124|归档|[留场泛化](../results/o2_general)|IEMOCAP 分场验证、类别、曲线与误差。|
|R125|诊断|[一致错例](../results/o2_consensus)|多种配置与原始标注员选择对齐，检查标签歧义。|
|R126|归档|[转折与延续](../results/o2_shift)|Shift / Non-Shift ACC、HER、历史方向、置信度、残差探针，含 CSS、SDT、CDCP 对照记录。|
|R127|诊断|[历史预测残差](../results/o2_shift/residual)|有历史与屏蔽历史的预测差值及识别能力。|

<a id="d4"></a>
## D4 数据和评测协议

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R171|归档|[M3ED 复现](../results/o2_m3ed)|四套特征，O2 CE、KD，④ 上 CSS、SDT、CDCP，单列验证选轮。|
|R172|归档|[音频独立对照](../results/o2_m3ed/audio)|A、T、TV 与全模态，检查音频信息来源。|
|R173|归档|[M3ED① 调参](../results/o2_m3ed/tune)|按验证集选择学习率、dropout 和批量，固定配置训练学生。|

<a id="h1"></a>
## H1 前身训练协议

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R133|归档|[对话级第一版](../results/dialogue_css_20261209)|CSS pickle、变长对话、缺失掩码、同异说话人注意力、动态路由、辅助头。|
|R134|归档|[批量与学习率](../results/dialogue_css_b16_b32_20261209)|IEMOCAP 的 batch 以对话计。|
|R135|归档|[Run A / B](../results/dialogue_css_controlled_20261209)|物理与随机缺失分离、投影后或首层 L 后辅助头、类权重与对角线问题。|
|R138|归档|[余弦调度](../results/dialogue_css_run_a_cosine_20261209)|固定批量后扫 LR。|
|R139|归档|[独立 LR](../results/dialogue_css_run_a_lr_only_20261209)|固定宽度 256 补测。|
|R140|归档|[容量与正则](../results/dialogue_css_staged_capacity_20261209)|宽度、层数、dropout、辅助权重、模态失活，按实际已跑配置查表。|
|R158|归档|[MELD LR](../results/dialogue_css_meld_lr_refine_20261211)|F1-linear 第一轮学习率细扫。|
|R159|归档|[MELD LR 复核](../results/dialogue_css_meld_lr_refine2_20261211)|第二轮细扫。|

<a id="h2"></a>
## H2 前身输入与辅助头

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R136|归档|[Run A 四项消融](../results/dialogue_css_ablation_20261209)|无 L、无说话人解耦、静态 M、无辅助与熵。|
|R137|归档|[先验校正熵](../results/dialogue_css_entropy_audit_20261209)|训练先验与原始熵比较。|
|R141|诊断|[Run A 输入干预](../results/dialogue_css_input_removal_20261209)|推理删掉模态，区别于独立训练。|
|R142|诊断|[CSS 输入干预](../results/css_meld_input_removal_20261209)|原版 MELD 的删模态对照。|
|R143|归档|[辅助监督 A0–A6](../results/dialogue_css_aux_entropy_20261210)|关辅助、只开 CE、熵进入路由或聚合或两处、加性熵偏置。|
|R178|训练·分支|[输入 dropout](https://github.com/YB123-DT/mm-mixer/tree/experiment/input-speaker-20261211/results/dialogue_css_input_speaker_20261211)|详见分支训练或诊断记录|

<a id="h3"></a>
## H3 前身路由与时间建模

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R144|归档|[L/M 升级](../results/dialogue_css_multiseed_structure_20261210)|A4、A0、A1、静态 M、模态×关系×头衰减、独立输出、四组路由及模态嵌入。|
|R145|归档|[时间轴归因](../results/dialogue_css_temporal_modalities_20261210)|分别关闭 T、A、V 的时间混合。|
|R146|归档|[C0–C4](../results/dialogue_css_clean_matrix_20261210)|去辅助，原始与升级 L、静态有符号 M、去 M、TinyNet、双向。|
|R155|归档|[N1–N5](../results/dialogue_css_mechanisms_20261210)|个体历史差分、情绪转移、分类头音视频收缩、R-Drop、非对称跨说话人联合 K/V。|
|R156|归档|[双支路 M](../results/dialogue_css_gated_m_20261211)|有符号 Value × Gate。|
|R157|归档|[正则与第四槽](../results/dialogue_css_regularization_synergy_20261211)|模态失活、全局 dropout、学习率、协同槽、类别权重。|
|R160|归档|[M0–M4](../results/dialogue_css_m_axis_controls_20261211)|无 M、单位矩阵、可学习对角、纯非对角、完整有符号矩阵。|
|R161|归档|[M5](../results/dialogue_css_m_axis_softmax_20261211)|等参行 Softmax 与有符号矩阵。|
|R162|归档|[非线性 M](../results/dialogue_css_m_axis_nonlinear_20261211)|线性基座加零初始化 GELU、SwiGLU 残差。|
|R163|归档|[非线性分支训练](../results/dialogue_css_m_axis_up_lr_20261211)|输出投影学习率 ×10。|
|R164|归档|[双向 F1-linear](../results/dialogue_css_f1_bidirectional_20261211)|单因果与开放未来比较。|
|R176|诊断·分支|[注意力距离](https://github.com/YB123-DT/mm-mixer/tree/experiment/causal-dwconv-k3-20261210/results/dialogue_css_attention_distance_20261210)|详见分支训练或诊断记录|
|R177|训练·分支|[因果深度卷积 k=3](https://github.com/YB123-DT/mm-mixer/tree/experiment/causal-dwconv-k3-20261210/results/dialogue_css_causal_conv_20261210)|详见分支训练或诊断记录|

<a id="h4"></a>
## H4 前身读出与参数共享

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R147|归档|[读出与参数共享](../results/dialogue_css_extended_axes_20261210)|F0 加权和、F1 拼接、F2 加权拼接、F1-linear，G=16/256、Z-score、L 模态特定参数。|
|R148|归档|[T3a/T3b 与类别权重](../results/dialogue_css_power_ffn_20261210)|独立 FFN、L+FFN、音频标准化、温和幂次权重。|
|R149|归档|[仅出口独立](../results/dialogue_css_exit_adapter_20261210)|末层私有 FFN、共享主干加低秩 Adapter。|
|R150|归档|[出口方案诊断](../results/dialogue_css_exit_adapter_inputs_20261210)|MELD 输入删除。|
|R151|归档|[仅入口独立](../results/dialogue_css_early_calibration_20261210)|早期 FFN 和偏置、模态干预。|
|R152|归档|[偏置原始记录](../results/dialogue_css_bias_logits_20261210)|F1-linear、T3a 的 logits 元数据。|
|R153|归档|[类别校准](../results/dialogue_css_bias_calibration_20261210)|判别排序、阈值与精确率召回率取舍。|

<a id="h5"></a>
## H5 前身冲突与捷径

|编号|证据|实验与原记录|具体对照|
|---|---|---|---|
|R154|诊断|[类别 × 模态](../results/dialogue_css_class_modality_20261210)|逐类别输入干预、Disgust 等少数类。|
|R167|诊断|[协同需求](../results/dialogue_synib_phase1_20261211)|七种输入、文本充分、双模态及三模态候选、负迁移与未解决样本。|
|R168|诊断|[稳定负迁移](../results/dialogue_synib_negative_followup_20261211)|跨种子交集、TA/TV/AV/T 桶、独立 T/A/V、熵与间隔。|
|R169|诊断|[T/A 冲突](../results/dialogue_synib_history_20261211)|同说话人历史一致性、有无对话上下文。|
|R170|归档|[捷径探针](../results/dialogue_shortcut_probes_20261211)|近邻错误、Top-2、说话人、音频去基线、温度和 ECE、台词审计与噪声扰动。|
