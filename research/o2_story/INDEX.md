# 新框架实验材料索引

[返回研究判断](README.md) · [原始登记表](../../results/EXPERIMENT_INDEX.csv)

以 90ae471 为截点。按研究问题重排原登记的 178 条，补入七个后续方向，覆盖本分支 141 个新框架及关联对照结果目录。含三条其他分支记录、协议、诊断与复用对照，185 条不等于 185 次独立训练。链接指向证据入口，摘要沿用历史登记，含不同选轮方式和阶段性结论。正文判断以同协议复核为准。旧单句框架、未归档的临时任务不在范围内。

## 监督来源与教师构成（28）

|实验入口|问题、对照或历史结果|
|---|---|
|[跨种子同构教师](../../results/o2_seedkd/)|O2 三教师概率平均，硬 CE 0.7 + KL 0.3，学生独立训练。|
|[单教师对照](../../results/o2_singlekd/)|同种子单教师与三教师逐类、逐句翻转。λ=0.3，不可直接解释纯 KL 的增量。|
|[教师数量](../../results/o2_kd_count/)|IEMOCAP 1–5 位教师、不同组合与配对。2–5 位均值跨度约 0.09，未见数量单调收益。|
|[MELD 教师数](../../results/o2_kd_count/meld/summary.csv)|λ=0.3 时单教师 66.47，三教师 66.40，五教师 66.38。不能外推到 λ=1。|
|[温度与权重首扫](../../results/o2_kd_grid/)|IEMOCAP 第一代蒸馏的 T × λ。|
|[逐话语 Logit Z-score KD](../../results/o2_zkd/)|T=λ=1，三位 TAV 教师分别标准化后平均。IEMOCAP 与 M3ED④ 的 Z0 原始、Z1 仅教师、Z2 仅学生、Z3 双端。双端相对原始分别 −0.09、+0.14 个百分点，均仅一个种子提升。|
|[分阶段教师蒸馏](../../results/o2_phase/)|五阶段固定平均、正序、倒序。固定平均相对原三教师在 IEMOCAP、M3ED①、④ 分别为 −0.40、+0.27、−0.33 个百分点。|
|[MSCR](../../results/o2_mscr/)|CE 和三教师 KD 分别叠加三模态 MSCR，M3ED④ 两组峰值均约 +0.025。含逐轮 JS 和门控。|
|[MSCR 门控](../../results/o2_mscr/gates/)|CE 主任务。固定门控在 IEMOCAP 达到 72.00。M3ED④ 两种门控均增强正则，音频 JS 变化很小。|
|[MSCR 投影与权重](../../results/o2_mscr/projection/)|M3ED④ 接通投影梯度并提高反主导权重。M8 测试峰值 53.54，验证选轮测试 53.45。|
|[MSCR 扩库](../../results/o2_mscr/cross/)|三档常开与 JS 门控。动态门控在 M3ED④ 达 53.96，在 MELD 低于 CE 1.31 个百分点。|
|[过拟合感知门控](../../results/o2_mscr/gap/)|IEMOCAP 96 段训练、24 段门控。Gap 70.53，CE 70.65。三个种子均主要选中音频。|
|[上下文 MNL](../../results/o2_mnl/)|共享 L/D 跳过 M，控制辅助 CE 和接收方额外 CE。未见跨库稳定收益。|
|[扩展网格与纯蒸馏](../../results/o2_kd_extended/)|IEMOCAP、MELD，T=0.5–2，λ 至 1。锁定 T=1、λ=1 作为统一参考。|
|[全错、分歧、类别坍缩](../../results/o2_kd_extended/pure/)|测试分歧组 IEMOCAP ACC 46.14→54.80，MELD 36.91→38.20。三教师均错时学生命中率 4.00% 和 0.52%。事后分组不能证明因果。|
|[集成推理](../../results/o2_ensemble/)|三个模型的概率平均，用于区别集成自身与单学生成绩。|
|[集成与学生](../../results/o2_peak_gain/)|教师概率集成、原模型、单学生峰值及差异。|
|[跨代蒸馏](../../results/o2_generations/)|第一代学生再做教师，检查第二代的增益。|
|[跨代温度](../../results/o2_kd_temperature/)|调整教师分布温度、比较不同代的概率信息。|
|[异构教师](../../results/o2_hetero/)|MELD 的 O2、CSS、SDT、CDCP 单教师及 A/B/C 组合、同构平均。|
|[CSS 式蒸馏](../../results/o2_csskd/)|软监督分项与原实现对齐，初期用四个留出场次。|
|[第五场复跑](../../results/o2_csskd_ses05/)|单独核对 Session 5 的 CSS 式蒸馏与 CE。|
|[额外随机种子](../../results/o2_csskd_seeds/)|种子 42–45，检查偶然高峰。|
|[第五场超参](../../results/o2_kdtune/)|学习率、dropout 和蒸馏设置的探索性比较。|
|[MELD P1](../../results/o2_meld_tune/)|配方搜索与种子配对验证。|
|[对话关系蒸馏](../../results/o2_relation/)|先平均概率再算话语 Gram、先算 Gram 再平均、仅 KL。固定轮次。|
|[不确定性加权](../../results/o2_beta/)|Beta-KD 适配，固定混合、全局、教师级、逐句逐教师精度系数。|
|[时间特权信息](../../results/o2_p5/)|教师看未来 0、1、2 句或更长上下文，学生保持因果。与双向学生分开。|

## 分歧、共识与候选情绪（22）

|实验入口|问题、对照或历史结果|
|---|---|
|[拆分监督来源](../../results/o2_kd_parts/)|标签平滑、真类概率加权、仅正确教师、仅目标类项或非目标类项、CE、单教师与三教师。|
|[分歧收益分层](../../results/o2_kd_evidence/)|正确教师数、JS 分位、置信度选教师、模态槽位增量，参照为单教师。|
|[熵与概率来源](../../results/o2_kd_entropy/)|平均熵分解、第二名来源。IEMOCAP 94.40% 的 JS 来自真类与其余类总质量分歧，不等于 94.40% 的性能贡献。|
|[候选共识](../../results/o2_kd_consensus/)|真类置信跨度、第一竞争类、同类置乱期望。IEMOCAP 首选分歧时 85.49% 的首选竞争类相同。|
|[均值之外的信息](../../results/o2_kd_mean/)|探针检验均值以外的教师信息是否有增量预测价值。|
|[唯一正确教师](../../results/o2_kd_minority/)|少数正确者的删模态翻转、真实类对竞争类间隔。|
|[唯一正确者加权](../../results/o2_kd_vote/)|0.6/0.2/0.2，加权后的真类质量匹配对照。|
|[均分非真类](../../results/o2_uniform/)|保留每句真类概率，其余均分。|
|[最强竞争类 K0–K5](../../results/o2_candidate/)|完整、均分、保留真类与最强候选、全部余量给最强或随机类。IEMOCAP 73.35、71.59、73.34、73.11、70.58。|
|[自适应平均与课程 E0–E3](../../results/o2_e/)|每批优化教师权重、逐步增加竞争类、反向课程。未实现跨库稳定提升。|
|[M3ED 候选迁移](../../results/o2_e/M3ED.md)|①④ 同时列出测试峰值与验证选轮后的测试值。|
|[固定 Top-2、Top-3](../../results/o2_e/fixed.md)|全程不变的候选数、候选质量覆盖与共识。IEMOCAP 73.31、73.23。|
|[候选置乱](../../results/o2_e/shuffle.md)|同真类打乱首选候选，保持类别计数、每句真类概率与熵。|
|[置信度匹配置乱](../../results/o2_e/matched.md)|两库均值方向为正。M3ED④ 测试峰值区间不跨零，但按验证集选轮后两库区间均跨零。|
|[学生保留什么](../../results/o2_e/retention.md)|教师与学生的最强竞争类别一致率、非真类 Spearman 排名相关。|
|[置信度与竞争分布解耦](../../results/o2_e/conditional.md)|平均乘积与乘积平均、两票一票门控、匹配随机。全量解耦 IEMOCAP 73.47，④ 51.62，未稳定获益。|
|[竞争类条件 KL](../../results/o2_e/strength.md)|拆分二元真类 KL 与其余类条件 KL，改变 r 的倍数及固定系数。没有统一提升。|
|[教师错误纠正](../../results/o2_e/correction.md)|仅错例软硬混合、完全替换、全局等预算、边界概率转移、释放与重复、成对视图及一致性对照。|
|[纠错分项](../../results/o2_e/correction_summary.csv)|change 跨轮对数赔率、release 解除成对 KL、repeat 双 dropout 一致性、boundary 边界、errors/uniform/replace，mixture、pairmean、twice、agree、stop。|
|[错误排序修正](../../results/o2_rival/)|pool、mass、partial，对齐真类质量后再比较竞争类重分配。|
|[人工投票额外监督](../../results/o2_rival_support/)|只改候选、无额外候选时硬标签、两者联合、直接票分布与标注预算。IEMOCAP 74.00 用了额外标注。|
|[模仿投票](../../results/o2_vote_mimic/)|教师熵百分位、固定质量、真实投票质量、人工分布。教师熵替代没有复现 IEMOCAP 的人工监督提升。|

## 教师阶段、模态与视图（26）

|实验入口|问题、对照或历史结果|
|---|---|
|[固定教师阶段](../../results/o2_kd_stages/)|IEMOCAP 多个固定 epoch 教师，学生预算固定，分析训练进度。|
|[跨特征阶段](../../results/o2_kd_cross_stage/)|MELD 与 M3ED 不同进度，检查泛化和过早拟合。|
|[场次交叉拟合](../../results/o2_kd_folds/)|OOF 与见过学生样本的教师，固定学生训练阶段。|
|[模态轨迹](../../results/o2_kd_axes/)|only、drop、输入与输出槽位、真类 margin 的训练和测试变化。|
|[模型间共错](../../results/o2_kd_views/)|教师与学生错误 Jaccard、共同盲区、表示相似度、移除输入后翻转。|
|[依赖传递](../../results/o2_kd_transfer/)|删模态对教师与学生的影响及训练与测试差距。|
|[模态响应继承](../../results/o2_kd_student/)|匹配完整输入预测再比较删除后的响应、纠错与损失。|
|[音频删除与去饱和](../../results/o2_kd_attenuate/)|修正训练话语的真类质量，保留或替换其余分配。|
|[质量匹配](../../results/o2_kd_mass_controls/)|TA、AV、早期 TV、温度匹配、同类别难度排序。|
|[早晚期排序](../../results/o2_kd_time_rank/)|真类置信轨迹、训练阶段和排名信息。|
|[FinalRank](../../results/o2_kd_final_rank/)|最终教师概率排序变换与打乱控制。FinalRank 是目标构造方式，和学生选轮有区别。|
|[R0–R3](../../results/o2_kd_rank_sensitivity/)|均值、排序、敏感度、两者联合。固定阶段，跨特征结果不一致。|
|[同构教师冗余](../../results/o2_redundancy/)|JS 删除向量余弦、主导模态、逆相似度加权、少数投票、独特教师，未救回原平均也错的三教师全错样本。|
|[共同干扰](../../results/o2_redundancy/interference.csv)|共同删除后真类概率增加 5 或 10 个百分点、同时纠正与类内随机期望。|
|[跨教师干扰选择](../../results/o2_redundancy/transfer.csv)|轮流用一位教师选 JS、Gain 或乘积，检验另两位的纠错与新错。使用标签的诊断。|
|[同类先验和混淆对照](../../results/o2_rival_support/competition.csv)|cehalf、centroid、return、directed、flat，以及投票混合、只换质量、只换候选、分层打乱、同类平均。|
|[跨对话候选判断](../../results/o2_rival_support/heldout.csv)|候选质量的留出检查，另见同目录 cv_runs 与 cv_summary。|
|[多人标注与主标签](../../results/o2_rival_support/co/)|联合选择比例、反转、重分配，训练、回放与配对。|
|[分清晰与有候选话语](../../results/o2_rival_support/clear/)|无候选时采用硬标签、同数量随机硬标签；另比较按主类误差选择、均匀混合、分层置乱。|
|[标注预算](../../results/o2_rival_support/budget/)|固定教师数下对比 onece、onevote、allvotes、halfvote，另列六教师。|
|[标注员集合](../../results/o2_rival_support/panel/)|候选先归一或后归一、句内打乱、投票教师及 panelid、panelcross、panelmix。|
|[同一对话换特征](../../results/o2_view_transfer/replication.csv)|②③ 补测完整+TV，验证替换音频后效应是否相反。|
|[完整与缺失视图](../../results/o2_view_transfer/)|独立 TV、六 TAV、TV-only、原教师二次推理、学生遮音频或文本、教师 LA、mass、rivals、共同盲区恢复、M3ED②③复核。|
|[顺序训练的三位 TAV 教师](../../experiments/o2_gainkd/)|第一位不变，第二位按 Gain，第三位按共同 Gain，阈值 0.05，遮蔽概率 0.30。|
|[等预算模态替换](../../experiments/o2_three_views/)|原 0、1 两位不动，种子 42 分别替换为 TV、AV、TA。只在①④及两个英文数据配置进行。 [补录的 36 次训练](substitution.csv)|
|[零教师对照](../../results/o2_brake/)|训练期模态失活与槽位边际约束，另查输入依赖变化。|

## 模态与时间计算（14）

|实验入口|问题、对照或历史结果|
|---|---|
|[冻结与重训四项](../../results/o2_axes/)|QK 与 V 来源解耦、分头联合混合、FFN 秩 128、跨层共享。|
|[联合时间模态边](../../results/o2_joint_ml/)|直接跨时间跨模态交互与原 M→L 串行分解。|
|[显式时滞](../../results/o2_lag36/)|增加 36 个时滞系数，检验来源模态与滞后关系。|
|[软时滞门控](../../results/o2_softlag/)|保留原更新，调节附加时滞消息。|
|[关系筛选](../../results/o2_filter/)|静态和样本动态选择、关闭内容项的反事实干预。|
|[历史距离](../../results/o2_horizon/)|不同距离的因果历史依赖诊断。|
|[短程与长程头](../../results/o2_heads/)|冻结注意力头干预。|
|[短程头门控](../../results/o2_headgate/)|因果局部信息调制。|
|[跨层信息来源](../../results/o2_source12/)|第一、二层传播路径与来源组合。|
|[分层 M 重训](../../results/o2_stages_20261212/)|区分 M1、M2 的作用。|
|[共享块迭代](../../results/o2_iter/)|共享一块运行 1–4 步，重引入输入，检查输出变化。|
|[多步情绪判别](../../results/o2_refine/)|四步迭代与中间监督、分类反馈变体。|
|[方向性](../../results/o2_direction/)|过去、未来与方向对照。|
|[平行双路与扩宽](../../results/o2_parallel/)|单因果、单双向、正向+反向、等参双正向，扩宽与约 30M 容量。未来可见组只适合离线。|

## M 轴及训练稳定性（22）

|实验入口|问题、对照或历史结果|
|---|---|
|[变换算子](../../results/o2_operators/)|有向边通道旋转、Kronecker 展开、角度学习率。|
|[训练干扰](../../results/o2_training/)|旋转分支与原始优化轨迹。|
|[条件残差化与图滤波](../../results/o2_residual_graph/)|留一槽岭回归、均值与偏差分解、仅首层方案。|
|[双分支与投影](../../results/o2_branch/)|graph、linear、shrink、project，冻结重绑。|
|[独立 Value](../../results/o2_value/)|G1/G2 与 Graph、shrink 比较。|
|[梯度冲突诊断](../../results/o2_ce_groups/)|音视频改对、改错样本的 CE 梯度相似性。|
|[梯度解耦](../../results/o2_mgrad/)|保护互补学习，抑制干扰梯度，检查跨数据集效果。|
|[接近基线的结构复查](../../results/o2_shortlist/)|重审第一层 Kron、双层 Kron、旋转、图及联合混合。|
|[四视角 Mixer](../../results/o2_views/)|四组 64 维，同视角与跨视角。|
|[小规模 Mixer 改写](../../results/o2_hirelocal/)|Hire 和 Local/Global。|
|[扩大 Mixer 变体](../../results/o2_wide/)|Hire、Local/Global、Dense、Shuffle、History。|
|[边的跨场次稳定性](../../results/o2_edgecv/)|有向交互在不同留出场次是否一致。|
|[声学说话人基线](../../results/o2_speakerprobe/)|音频出边去均值诊断。|
|[随机性分解](../../results/o2_seed_split/)|27 个初始化、顺序、GPU 随机数组合。|
|[初始化交换](../../results/o2_init_swap/)|不同随机初始化的影响。|
|[初始化方案](../../results/o2_init_policy/)|0、1、42 的多种策略运行记录。|
|[初始化复核](../../results/o2_init_confirm/)|43、44、45 的追加运行记录。|
|[有符号矩阵谱性质](../../results/o2_spectral/)|正交初始化、训练期维持、配方与额外种子。|
|[谱方法外推](../../results/o2_spectral_meld/)|MELD 对照。|
|[放松正交约束](../../results/o2_relax/)|第五场对照。|
|[损失峰值轨迹](../../results/o2_losses_20261212/trajectory/)|逐种子最高轮、逐轮均值的峰值及选择偏差。|
|[损失与决策距离](../../results/o2_losses_20261212/)|训练期 Logit Adjustment 0.25/0.50/0.75、DARTS 非对称约束。|

## 判别、时序与错误（20）

|实验入口|问题、对照或历史结果|
|---|---|
|[三层尺度诊断](../../results/o2_scale_20261212/)|输入与出口范数、带符号 logit 和 margin 贡献、分类头权重、类别幅度、边界距离、置信度。|
|[匹配类别对](../../results/o2_scale_20261212/PAIRS.md)|近邻错、少数类→Neutral、槽位与偏置。|
|[槽位同质性](../../results/o2_scale_20261212/CLOSURE.md)|输入与出口余弦及独立单模态共错。|
|[六条有向边](../../results/o2_scale_20261212/EDGES.md)|IEMOCAP 冻结删边。|
|[逐层逐边](../../results/o2_scale_20261212/LAYER_EDGES.md)|第一层、第二层分别删除。|
|[有向路径](../../results/o2_scale_20261212/PATHS.md)|传播路径干预、路径拆分与滞后。|
|[传播分量](../../results/o2_scale_20261212/SPLIT_PATHS.md)|拆分路径，核查跨层作用。|
|[T/A 跨层](../../results/o2_scale_20261212/TA_LAYERS.md)|文本和声学路径的层间差异。|
|[历史滞后](../../results/o2_scale_20261212/LAG.md)|滞后干预证据。|
|[梯度视角](../../results/o2_scale_20261212/GRADVIEW.md)|共享梯度与出口可替代性。|
|[架构同质性](../../results/o2_similarity/)|表示相似与错误集合重合。|
|[留场泛化](../../results/o2_general/)|IEMOCAP 分场验证、类别、曲线与误差。|
|[一致错例](../../results/o2_consensus/)|多种配置与原始标注员选择对齐，检查标签歧义。|
|[转折与延续](../../results/o2_shift/)|Shift / Non-Shift ACC、HER、历史方向、置信度、残差探针，含 CSS、SDT、CDCP 对照记录。|
|[历史预测残差](../../results/o2_shift/residual/)|有历史与屏蔽历史的预测差值及识别能力。|
|[说话人历史差分](../../results/o2_contrast/)|历史摘要、当前减同人或异人、仅减异人。|
|[第二层差分](../../results/o2_diff/)|跨模态差分与时间关系。|
|[预测与观测](../../results/o2_state/)|说话人状态递推和情绪判断。|
|[状态替换 L](../../results/o2_state_axes/)|W2、W3，比较 WF1、转折、延续与历史误导。|
|[状态动态门控](../../results/o2_gate/)|W4 动态分配 L 轴状态信息。|

## CSS 输入、训练协议与辅助监督（13）

|实验入口|问题、对照或历史结果|
|---|---|
|[对话级第一版](../../results/dialogue_css_20261209/)|CSS pickle、变长对话、缺失掩码、同异说话人注意力、动态路由、辅助头。|
|[批量与学习率](../../results/dialogue_css_b16_b32_20261209/)|IEMOCAP 的 batch 以对话计。|
|[Run A / B](../../results/dialogue_css_controlled_20261209/)|物理与随机缺失分离、投影后或首层 L 后辅助头、类权重与对角线问题。|
|[Run A 四项消融](../../results/dialogue_css_ablation_20261209/)|无 L、无说话人解耦、静态 M、无辅助与熵。|
|[先验校正熵](../../results/dialogue_css_entropy_audit_20261209/)|训练先验与原始熵比较。|
|[余弦调度](../../results/dialogue_css_run_a_cosine_20261209/)|固定批量后扫 LR。|
|[独立 LR](../../results/dialogue_css_run_a_lr_only_20261209/)|固定宽度 256 补测。|
|[容量与正则](../../results/dialogue_css_staged_capacity_20261209/)|宽度、层数、dropout、辅助权重、模态失活，按实际已跑配置查表。|
|[Run A 输入干预](../../results/dialogue_css_input_removal_20261209/)|推理删掉模态，区别于独立训练。|
|[CSS 输入干预](../../results/css_meld_input_removal_20261209/)|原版 MELD 的删模态对照。|
|[辅助监督 A0–A6](../../results/dialogue_css_aux_entropy_20261210/)|关辅助、只开 CE、熵进入路由或聚合或两处、加性熵偏置。|
|[L/M 升级](../../results/dialogue_css_multiseed_structure_20261210/)|A4、A0、A1、静态 M、模态×关系×头衰减、独立输出、四组路由及模态嵌入。|
|[时间轴归因](../../results/dialogue_css_temporal_modalities_20261210/)|分别关闭 T、A、V 的时间混合。|

## 融合、独立参数、正则与次序（25）

|实验入口|问题、对照或历史结果|
|---|---|
|[C0–C4](../../results/dialogue_css_clean_matrix_20261210/)|去辅助，原始与升级 L、静态有符号 M、去 M、TinyNet、双向。|
|[读出与参数共享](../../results/dialogue_css_extended_axes_20261210/)|F0 加权和、F1 拼接、F2 加权拼接、F1-linear，G=16/256、Z-score、L 模态特定参数。|
|[T3a/T3b 与类别权重](../../results/dialogue_css_power_ffn_20261210/)|独立 FFN、L+FFN、音频标准化、温和幂次权重。|
|[仅出口独立](../../results/dialogue_css_exit_adapter_20261210/)|末层私有 FFN、共享主干加低秩 Adapter。|
|[出口方案诊断](../../results/dialogue_css_exit_adapter_inputs_20261210/)|MELD 输入删除。|
|[仅入口独立](../../results/dialogue_css_early_calibration_20261210/)|早期 FFN 和偏置、模态干预。|
|[偏置原始记录](../../results/dialogue_css_bias_logits_20261210/)|F1-linear、T3a 的 logits 元数据。|
|[类别校准](../../results/dialogue_css_bias_calibration_20261210/)|判别排序、阈值与精确率召回率取舍。|
|[类别 × 模态](../../results/dialogue_css_class_modality_20261210/)|逐类别输入干预、Disgust 等少数类。|
|[N1–N5](../../results/dialogue_css_mechanisms_20261210/)|个体历史差分、情绪转移、分类头音视频收缩、R-Drop、非对称跨说话人联合 K/V。|
|[双支路 M](../../results/dialogue_css_gated_m_20261211/)|有符号 Value × Gate。|
|[正则与第四槽](../../results/dialogue_css_regularization_synergy_20261211/)|模态失活、全局 dropout、学习率、协同槽、类别权重。|
|[MELD LR](../../results/dialogue_css_meld_lr_refine_20261211/)|F1-linear 第一轮学习率细扫。|
|[MELD LR 复核](../../results/dialogue_css_meld_lr_refine2_20261211/)|第二轮细扫。|
|[M0–M4](../../results/dialogue_css_m_axis_controls_20261211/)|无 M、单位矩阵、可学习对角、纯非对角、完整有符号矩阵。|
|[M5](../../results/dialogue_css_m_axis_softmax_20261211/)|等参行 Softmax 与有符号矩阵。|
|[非线性 M](../../results/dialogue_css_m_axis_nonlinear_20261211/)|线性基座加零初始化 GELU、SwiGLU 残差。|
|[非线性分支训练](../../results/dialogue_css_m_axis_up_lr_20261211/)|输出投影学习率 ×10。|
|[双向 F1-linear](../../results/dialogue_css_f1_bidirectional_20261211/)|单因果与开放未来比较。|
|[O0–O3](../../results/dialogue_css_block_order_20261211/)|LMD+MLD、LMD×2、MLD×2、MLD+LMD。O2 采用 MLD×2。|
|[堆叠深度](../../results/dialogue_css_depth_20261211/)|独立参数下比较 O0/O2 的 2、3、4 层，与共享迭代区分。|
|[协同需求](../../results/dialogue_synib_phase1_20261211/)|七种输入、文本充分、双模态及三模态候选、负迁移与未解决样本。|
|[稳定负迁移](../../results/dialogue_synib_negative_followup_20261211/)|跨种子交集、TA/TV/AV/T 桶、独立 T/A/V、熵与间隔。|
|[T/A 冲突](../../results/dialogue_synib_history_20261211/)|同说话人历史一致性、有无对话上下文。|
|[捷径探针](../../results/dialogue_shortcut_probes_20261211/)|近邻错误、Top-2、说话人、音频去基线、温度和 ECE、台词审计与噪声扰动。|

## M3ED 独立评测（5）

|实验入口|问题、对照或历史结果|
|---|---|
|[M3ED 复现](../../results/o2_m3ed/)|四套特征，O2 CE、KD，④ 上 CSS、SDT、CDCP，单列验证选轮。|
|[音频独立对照](../../results/o2_m3ed/audio/)|A、T、TV 与全模态，检查音频信息来源。|
|[M3ED① 调参](../../results/o2_m3ed/tune/)|按验证集选择学习率、dropout 和批量，固定配置训练学生。|
|[M3ED① 蒸馏权重](../../results/o2_m3ed/weight/)|降低 λ，固定温度。|
|[M3ED① 测试峰值](../../results/o2_m3ed/peak/)|λ 从 0 到 1，峰值和验证选轮并列。|

## 分支记录（3）

|实验入口|问题、对照或历史结果|
|---|---|
|[注意力距离](https://github.com/YB123-DT/mm-mixer/tree/experiment/causal-dwconv-k3-20261210/results/dialogue_css_attention_distance_20261210)|详见分支训练或诊断记录|
|[因果深度卷积 k=3](https://github.com/YB123-DT/mm-mixer/tree/experiment/causal-dwconv-k3-20261210/results/dialogue_css_causal_conv_20261210)|详见分支训练或诊断记录|
|[输入 dropout](https://github.com/YB123-DT/mm-mixer/tree/experiment/input-speaker-20261211/results/dialogue_css_input_speaker_20261211)|详见分支训练或诊断记录|

## 四视角与权重估计（7）

|实验入口|问题、对照或历史结果|
|---|---|
|[四视角质量](../../results/o2_view_quality/)|独立训练各视角，比较主类和竞争类诊断。核对各组可用标注和评估集。|
|[主类概率混合](../../results/o2_mass_grid/)|只改变 TAV 与 TV 分给主类的权重，保留 TAV 的竞争类比例。|
|[内部留出估权](../../results/o2_lomo_brier/)|估权独立于学生训练，内部留出和官方开发集对 M3ED④ 的 TV 权重差异大。|
|[十二教师](../../results/o2_lomo_students/)|完整分布与只改主类概率分配，没有统一优胜者。|
|[四教师](../../results/o2_lomo_four/)|每视角取种子 42，直接比较等权和拟合权重。|
|[六教师](../../results/o2_lomo_six/)|只把 TAV 改成三个种子的概率均值，共 15 次学生训练。|
|[单独开发集调参](../../results/o2_meld4_tune/)|四教师学生单独留出 Dev，不能与合并训练的 MELD-B 直接相减。|
