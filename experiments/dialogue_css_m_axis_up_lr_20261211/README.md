# 非线性M输出矩阵学习率×10

唯一训练改动：两个Block的非线性支路W2（blocks.0/1.modality.up.weight，共96个标量）使用10倍学习率。GELU与SwiGLU都测试，其余参数包括原W_lin、Value、W1/Wg/Wv保持基础LR。W2继续零初始化，架构和参数量均不变。AdamW weight_decay系数不变，两个参数组使用同一Cosine进度，分别衰减至0。训练记录每轮两组实际LR，重载核对选中checkpoint的优化器分组、base_lrs和每组LR。

IEMOCAP基础LR5e-4，W2为5e-3；MELD基础LR6.25e-5，W2为6.25e-4。D256/2层/8头/BS32段对话，IEMOCAP dropout0.5/modality_dropout0.1/100epochs，MELD dropout0.4/modality_dropout0/50epochs。无类别权重/ρ、Z-score或其他新增项；保留原CSS和MELD Train+Dev合并、既定探索性Test峰值WF1选轮。

两种支路×两数据集×seed0/1/42，共12组900epochs。主要对照是上一批相同非线性架构、W2学习率倍率1的12组（nonlinear_reference.json），另保留M4六组作参照。检查主干/新增支路同种子初始化、参数组覆盖、W2更新、完整预算及精确预测重载。biggpu，禁用宿主机GPU4，冻结源码/配置，独立目录。

验收：既检查分支输出幅度是否增大，也检查单种子WF1/ACC/逐类变化。不能仅凭分支变强就称性能改善；无收益也保留结果，不自行扩展倍率或其它超参搜索。

## 启动核验

368项回归、4组实际特征两轮试跑及精确重载、8项CUDA检查通过。试跑核对W2优化器分组及整个Cosine进度的10倍LR。冻结源码efff399，12组900epochs已在biggpu启动，PID/GPU见launch_state.json；正式结果尚在运行。

## 完成记录

12/12组900epochs完成，所有优化器分组、两组Cosine、更新及精确预测重载检查通过。[结果目录](../../results/dialogue_css_m_axis_up_lr_20261211/README.md)包含对倍率1及M4的逐种子差值；[分析](../../results/dialogue_css_m_axis_up_lr_20261211/ANALYSIS.md)包含24次旧/新checkpoint推理的支路量级及禁用干预。输出LR提高确实增强了支路，但本批未得到稳定的双数据集性能提升。没有追加倍率搜索或更改主模型默认倍率。
