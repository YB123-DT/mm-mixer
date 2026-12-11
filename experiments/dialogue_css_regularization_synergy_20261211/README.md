# F1-linear 正则、S 槽、类别权重分阶段实验

独立worktree，不改主模型；biggpu执行，禁止GPU4。共63组新训练、4050epochs，全部seeds0/1/42。保留6条旧F1-linear历史参考，全部缺失/负结果记录。

| 阶段 | 对照 | 新运行 |
|---|---|---:|
| 0 | 只将modality_dropout0.1→0，IEM/MELD其他配方不动 | 6 |
| 1 | MELD固定modality_dropout0，dropout{0.2,0.3,0.4}×lr{1e-4,2e-4,3e-4} | 27 |
| 2 | 选中的同配方F1-linear基线；追加S但S不跑L；追加S且S跑L；另外做private S_L满足独立TAV轨道 | 18（基线复用匹配配方3seeds） |
| 3 | 同一个选中S结构，无Audio Z-score，统一幂次CE rho0.10/0.15，两数据集 | 12 |

IEM保持BS32段对话/100轮、LR5e-4、dropout0.5，仅比较MD0与旧MD0.1。MELD BS32段对话/50轮，当前训练仍合并Train+Dev=1152段/11098句。维度256、2层、8头、FFN4D、attndrop0.1、AdamW1e-4、Cosine。全部无Aux/Entropy/R-Drop/Input Dropout/说话人Embedding/门控M，特征仍原CSS。

选择规则在plan固定：两个数据集分别用完整3seed mean WF1、再mean ACC选择底座，候选包含旧原配方，MELD再加九组网格。完全并列保留更早的旧候选，避免静默采用无收益改动。S选择按两个数据集等权平均的配对WF1变化，所有seed参与；同一个结构用于两数据集，完全并列再ACC/参数数/原顺序。即使S全部输也完成用户指定的rho对照，并如实标注底座更差。阶段3不叠加Z-score，不扩rho范围。

沿用用户持续指定的strict peak Test WF1选轮，首次并列保留；配置也按上述完整3seed Test指标选，是探索性结果，不称独立Dev验证，不报告挑选最好seed的所谓收益。

S模式：relay_no_l保留旧TAV3×3及新增S，S不经L；relay_l相同但S经过因果说话人L；两者用于区分额外状态容量与S时间轨道。private_l永久屏蔽TAV非对角和S→TAV，只有S收集联合信息，才对应激活层面的独立TAV轨道；它改变了原TAV交互，因此不是初始等价对照。relay的S读出和反馈零初始化，TAV→S均值初始化，复制原参数；TAV原形状计算与随机流保留，S独立fork随机流。参数增量：noL=14+D*C；L/private=46+D*C。S也不是某个物理传感器，只在原TAV模态Dropout之后、至少一模态可用时有效，绝不随机删除虚拟S。

Dropout残差不是每次都对原表征砍一半；弱模态样本也不能直接叫纯噪声梯度。删除模态导致类别F1下降，不能单独定位为M轴污染。上述欠拟合/污染/联合轨道收益都视为待检验假设，不预设达到66.3或双数据集上涨。

S_noL仍保留原TAV的历史建模，其S可从TAV读到已含历史的信息；删除的是S自身沿L传播，不是删除整个模型的历史。S的随机数隔离使用checkpoint保存的计数buffer，训练时变化、eval不变化；不把增加一条轨道的计算开销称为免费。

## 启动状态

343项检查（342项全量回归加两数据集rho/S CLI重载集成）通过，8组实际特征两轮probe均精确重载，8项CUDA relay初始化输出/CPU+CUDA RNG逐位一致与分支梯度更新通过，2项private跨模态隔离检查通过。正式63组4050epochs已在biggpu持久tmux `mm_reg_synergy_20261211` 启动；冻结源码47fa4ce。四个阶段现均完成，共63/63组4050epochs；完整分数和选中配方见 ../../results/dialogue_css_regularization_synergy_20261211/ANALYSIS.md。启动快照见launch_state.json；正式结果已完成，并全部通过精确重载和独立复算。
