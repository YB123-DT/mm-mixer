# Gated Signed M：18参数独立对照

只测试已讨论的轻量门控，不添加Linearg，不改主分支。模型与对照固定在biggpu，禁止GPU4。

令X=LayerNorm(H)*available，U=(Wval*allowed) @ Value(X)，G=2sigmoid((Wgate*allowed) @ X)，Hout=(H+Dropout(U*G))*available。门控输入与Value分支共享原来的pre-LN表示；保留负路由系数，不用Softmax。门控按话语/目标模态/通道变化，但缩放的是聚合后的更新，不是每条边的独立门控。范围(0,2)，不能直接反转符号。

每block的Wgate[3,3]零初始化，无bias、无新通道投影，两个block新增18参数：IEMOCAP 2608276，MELD 2278289。初始G=1，完整模型输出/共享权重/随机数消耗与F1-linear应一致。缺失源列、目标行及padding屏蔽；不跨时间混合，不新增未来信息。

正式：GatedM×IEMOCAP/MELD×seed0/1/42=6组450epochs。从头训练，不使用旧checkpoint继续训练；冻结源代码并复用6条旧F1-linear参考。只改变本项：D256、2层、共享升级L和FFN、Static Signed M、Concat Linear；dropout0.5/attndrop0.1/moddrop0.1，BS32段对话，AdamW weight_decay1e-4，Cosine；IEM lr5e-4/100轮，MELD lr3e-4/50轮。无类别权重/Z-score/Aux/Entropy/R-Drop/其他N机制。MELD优化仍合并Train+Dev。按用户持续指定strict peak Test WF1选轮，保留首次并列；所有种子和负结果保留，不按结果正负放行。

启动前：本地mask/公式/前后向/参数更新/CLI测试；两数据集实际特征各2epoch、2训练与2测试对话probe，并核验重载；实际特征CUDA train/eval零初始化检查。Probe分数不是正式结果。每run独立日志/配置/环境/数据SHA/源码SHA/checkpoint，健康卡按资源逐步并发。重载和完整训练预算通过后才记录完成。

不预设涨分，不把旧Clean C1约2.90pp当作F1-linear本次消融收益，不把门控乘积本身声称为新发明。

## 启动状态

318项回归检查通过；两数据集真实特征两轮probe通过精确重载；4项实际特征CUDA train/eval初始化输出、共享权重和RNG一致，训练门控有非零梯度且两层均更新。正式6组450epochs队列已在biggpu tmux `mm_gated_m_20261211` 启动；冻结模型commit为f9de391。PID/GPU/输出路径见launch_state.json。启动记录保留为历史快照。现已6/6完成，共450epochs，全部精确重载核验和独立复算通过；完整结果见 ../../results/dialogue_css_gated_m_20261211/README.md。probe分数不作正式结果。
