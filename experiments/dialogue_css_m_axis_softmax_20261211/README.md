# M5：等参行Softmax对照

只比较M4 Full Static Signed与M5非负行Softmax。M5从相同seed的原3×3参数初始化为logits；Norm、Value、Dropout、残差、L/D轴及Concat Linear均保留，初始化随机流与其余参数不变。缺失源列在Softmax前屏蔽，对有效目标行在剩余源上归一化；缺失目标行和padding置零，全缺失保持有限。

M5与M4的可训练参数量严格相同：IEMOCAP 2608258，MELD 2278271。每个Block均有9个路由参数。Softmax存在行平移不变性，所以相同参数个数不等于相同有效自由度。两者还同时存在正负性、行归一化和更新幅度约束差异，不能将结果单独归因于“负权重”。M0/M1/M2等此前控制并非全部等参。

两个数据集各seed0/1/42，共6组新训练450epochs。M4复用上一批6组经过精确重载及复现核验的同配方结果，参考快照见m4_reference.json；不伪称本次重新训练M4。

配方不变：D256/2层/8头/FFN4D、BS32段对话、Cosine、AdamW weight_decay1e-4、共享升级L/FFN、Concat Linear。IEMOCAP lr5e-4/dropout0.5/modality_dropout0.1/100epochs；MELD lr6.25e-5/dropout0.4/modality_dropout0/50epochs。均无类别权重/ρ、Z-score、Aux/Entropy、S或其他新模块。MELD仍合并Train+Dev；保留既定Test峰值WF1选轮，属探索性实验。

服务器biggpu，禁用宿主机GPU4。使用已有冻结队列，独立目录和配置，每组训练与预测重载核验通过后才记完成。先报告单种子WF1/ACC/Macro及逐类指标，再给配对差值；不预设Signed胜出。

## 启动核验

361项回归测试、2组实际特征两轮试跑（含精确重载）和4项实际特征CUDA初始化/随机流/梯度检查通过。冻结代码ec5b3db；6组正式实验450epochs已在biggpu启动，任务和GPU见launch_state.json。源码、计划及校验证据均保留，正式结果另存results/。

## 完成记录

6/6组450epochs完成，全部预测精确重载核验通过。M4/M5的IEMOCAP平均WF1为71.6804/71.6653，Signed仅1个种子较高；MELD为66.2767/66.1559，Signed三种子较高，其中seed1仅差0.0036pp。完整分数见[结果](../../results/dialogue_css_m_axis_softmax_20261211/README.md)，归因边界与六组总表见[分析](../../results/dialogue_css_m_axis_softmax_20261211/ANALYSIS.md)。
