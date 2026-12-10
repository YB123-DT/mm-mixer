# 三种子基线与独立L/M升级

## 修改前计划

先以现有101项测试保护既有行为，再为新结构增加失败测试，按model、CLI、实验队列和独立集成核验四条边界实施。复用现有训练、数据、损失和队列实现；不改其他项目文件，不加依赖。所有可训练新参数必须验证有效梯度和真实更新，缺失、padding、因果mask继续回归。

## 固定协议

原CSS字段10/11，MELD的Train+Dev继续合并，不使用先前建议的Dev划分；按精确test-WF1严格提高选轮、同分保留首次。沿用D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、projection辅助头、physical辅助mask、无类别权重CE、auxiliary coefficient0.3、modality dropout0.1、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP LR5e-4/100轮；MELD LR3e-4/50轮。三种子固定[0,1,42]，不将此前单种子2025混进平均。

阶段B：A4、A0、A1和原有静态M，各2数据集×3种子=24组全部完成并通过核验后，才进入升级阶段。A0保留休眠辅助头，A0/A1具有相同初始主干。静态M使用已有共享无bias Linear(3,3)，保留value映射和残差，允许有符号权重，不使用动态router和路由熵，但辅助CE与最终聚合熵按A4保留。

阶段U：只升级L、只升级M分别2数据集×3种子=12组，各自对照同种子A4，不将两个升级叠加。本批共36组新训练，独立目录，不覆盖旧2025结果。不以基线消融全正作为启动升级的门槛；反例如实保留。

## L升级

增加显式temporal_upgrade开关，默认false，旧self.output与raw_decay(2,)路径逐位兼容。开启后每层raw_decay为[3,2,heads]；softplus保证正值，每个head有效初始衰减按logspace从0.005到0.5，三模态与intra/inter初始化共用此谱但参数独立。注意这是每层48个标量，2层总96个，相比原每层2个增加92个标量。

共享Output改为output_intra和output_inter。前者沿用旧共享Output初始化位置；后者克隆前者初始化，参数与梯度独立，避免仅多随机初始化消耗就改变其他模块起点。QKV、LN、标量gate、距离定义、mask与无inter-key回退保持不变。D256时分离Output每层额外65536参数，两层额外131072；连同decay总计比A4增加131164参数，而非只有decay的48个标量。

## M升级

route_groups默认1，升级4；D切成4个连续64维通道组。Router保留共享D维隐藏层，输出由9变36，每组单独生成target×source 3×3矩阵，沿source softmax，只混合相应通道组的value后拼回D。G1保持旧返回形状，G4返回每组路由。每层输出扩展增加27×(D+1)=6939参数，2层增加13878。

只创建一份全局modality_embed[1,1,3,D]，D256时768参数，跨层复用，零初始化；物理缺失及模态dropout不能因embedding被重新激活。推荐只加到归一化后的Router特征输入，value与辅助头不变。另保留明确的input选项，在H0叠加后影响整个主干，供用户明确选择时使用；不会混报两种位置。目前异步询问位置，未回复时按已说明的router位置执行。

因此M-only升级共增加14646参数；不同group输出宽度会改变随机初始化消耗，不能声称与A4全容量匹配。L-only与M-only不互相启用另一改动。

## 验收与记录

对每个种子分别报告WF1、ACC、最佳轮次和参数量，另给三种子均值及样本标准差(ddof=1)。基线对照用同种子A4减A0/A1/静态M；升级用同种子upgrade减A4。逐一显示正/零/负收益次数，任一反例不能称三种子全正；种子不全时不提供完整三种子结论。

biggpu持久队列，排除GPU4，使用健康UUID，每次启动检查资源；每卡最多3个本队列/4个总进程，至少8GiB余量，小负载时同卡并行，不改batch或预算。代码、配置、源码哈希、环境、特征/划分哈希、日志、PID、GPU与checkpoint均保存。完整训练预算、独立重载预测和Cosine核验通过后才算completed；失败保留，不因负结果重跑或挑seed。

解释边界：本批M_upgrade同时改变G=4与modality embedding，结果不能单独归因于embedding。Router输入固定模态位置上的常量embedding可由已有仿射层的availability输入权重吸收，因此更准确地视作可学习重参数化，不将768参数宣称为额外的模态辨别信息来源。
