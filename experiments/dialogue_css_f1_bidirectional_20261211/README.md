# 当前M4/F1-linear双向对照

只将当前M4的causal=True改为False。模型保持升级L、Static Signed M、共享FFN、Concat+Linear，参数量不变：IEMOCAP2608258、MELD2278271。不添加方向编码、双分支或其它新结构。本实验测试当前配方能否利用未来上下文，不冒充历史加权求和C4。

IEMOCAP LR5e-4/dropout0.5/modality_dropout0.1/100epochs；MELD LR6.25e-5/dropout0.4/modality_dropout0/50epochs。D256、2层、8头、FFN4D、attention dropout0.1、BS32段对话、AdamW weight_decay1e-4、Cosine。无Aux/Entropy、类别权重/ρ、Z-score、非线性M支路或W2加速。原CSS及MELD Train+Dev合并、既定探索性Test峰值WF1选轮均保留。

两数据集各seed0/1/42，共6组450epochs。因果M4参考为已精确复现的六次同配方训练，见m4_reference.json。完整报告每个seed的WF1/ACC/Macro、逐类、参数和选轮，差值为双向减因果；不预设未来必然有益。双向输入协议单列，不能与因果公平榜混用。

服务器biggpu，禁用宿主GPU4；冻结源码/配置、独立目录。启动前检查已有状态及同配置记录，真实特征试跑通过后启动正式训练。小规模检查不作性能证据。

## 启动核验

370项回归检查、当前F1-linear完整模型的未来敏感性/同种子初始化检查及2组真实特征两轮精确重载通过。试跑记录model/training.causal均为False。冻结代码5622c88，6组450epochs已在biggpu启动，PID/GPU见launch_state.json；正式结果尚在运行。

## 完成记录

6/6组450epochs完成，正式精确重载、仅causal差异、参数、Cosine及混淆矩阵重算指标均通过核验。IEMOCAP为两降一升，平均WF1 71.7058 vs因果71.6804；MELD三seed均降，65.9886 vs66.2767。[完整结果](../../results/dialogue_css_f1_bidirectional_20261211/README.md)和[分析](../../results/dialogue_css_f1_bidirectional_20261211/ANALYSIS.md)保留全部种子、逐类、位置分组和负结果。未改变默认因果设置或追加调参。
