# M轴五组精准消融

30组正式从头训练：M0–M4×IEMOCAP/MELD×seed0/1/42，共2250epochs。M4也重训，另列6条已有同配方M4参考做复现核对，不把旧分数冒充新训练。

| 组别 | W | 中间更新 | 两Block参数变化 |
|---|---|---|---:|
| M0 | 0 | 完全跳过M，不保留Norm/Value参数 | −132114 |
| M1 | 固定I3 | 仅自身LayerNorm+共享ValueProjection残差，无跨模态，无可学习W | −18 |
| M2 | 可学习有符号对角3系数 | 仅自身可学习变换，无跨模态 | −12 |
| M3 | 可学习有符号非对角6系数 | 更新项仅来自其他模态，原自身残差仍保留 | −6 |
| M4 | 完整可学习Signed3×3 | 原模型 | 0 |

M1/M2/M3保持原LayerNorm、ValueProjection、Dropout及残差；所有组保留最终Concat Linear融合。缺失源列/目标行/padding屏蔽，无Softmax。对角/非对角系数从同seed原矩阵对应元素初始化，其他主干/Value权重保持相同；M1固定I而非随机原对角，其幅度变化属于此对照的定义。

为避免删模块改变其他初始化，构造时先消耗原M的初始化随机数，再移除无用参数；训练中M0只对同形状零张量调用Dropout匹配随机流，不做M特征计算、不产生M更新。不能把这个训练随机数占位当作M推理计算。其他组使用原M Dropout，所有组后续主干掩码在匹配seed下保持同一随机流。

固定配方：D256/2层/8头/FFN4D，升级共享L及FFN，静态M、Concat Linear，attndrop0.1、AdamW1e-4、Cosine、BS32段对话。IEMOCAP lr5e-4/dropout0.5/modality_dropout0.1/100轮；MELD最新候选lr6.25e-5/dropout0.4/modality_dropout0/50轮。无S/类别权重/Z-score/Aux/Entropy/R-Drop/Input Dropout/说话人Embedding。原CSS，MELD训练仍合并Train+Dev。

沿用用户指定strict peak Test WF1选轮，首次并列保留；所有单seed、逐类分数及负结果都报告，不把矩阵约束或参数变化预先当作涨分原因。先做10个实际特征两轮probe和mask/梯度/参数/RNG检查，再启动正式训练；probe不是正式分数。

服务器biggpu，GPU4禁止，健康卡按实际资源并发，独立run目录，冻结源码/配置/数据/环境，全部预算及精确预测重载通过才标完成。用户先前记录的1e-4基准不覆盖，本次MELD使用6.25e-5作为明确单独的消融配方。

## 启动记录

357项回归、10组实际特征两轮probe精确重载和20项CUDA检查通过；M4初始输出对原47fa4ce逐位一致，各控制保持默认CPU/CUDA随机流、矩阵约束和有效梯度。正式30组2250epochs已在biggpu tmux `mm_m_axis_controls_20261211` 启动，冻结源码c2f9501；PID/GPU和有效配置见launch_state.json。结果尚在运行，M4也为新训练，后续与历史同配方进行复现核对。

## 完成记录

30/30组、2250个epoch全部完成，30组预测精确重载通过；M4六次复跑的全部记录指标及选轮与历史同配方完全一致。结果、每轮指标和核验见[结果目录](../../results/dialogue_css_m_axis_controls_20261211/README.md)，逐种子解释见[ANALYSIS.md](../../results/dialogue_css_m_axis_controls_20261211/ANALYSIS.md)。IEMOCAP的M4相对M0、M2均三种子提升；MELD的M4相对M0三种子小幅提升，相对M2则方向不一致，M3在两个种子优于M4。保留所有负结果，不据此自动修改主模型。
