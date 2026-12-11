# MELD F1-linear 学习率细扫

只改学习率：新增5e-5、7.5e-5、1.25e-4、1.5e-4，各seeds0/1/42，共12组600epochs。保留先前同配方lr1e-4、2e-4、3e-4三种子结果作为历史参考，不重复跑、不换seed。

固定调好后的无S F1-linear：D256/2层/8头，升级共享L、共享FFN、Static Signed M、Concat Linear，dropout0.4、modality_dropout0、attention_dropout0.1、batch32段对话、50epochs、AdamW1e-4、Cosine eta_min0。原CSS、MELD训练仍合并Train+Dev，特征不重提取。无类别权重/S槽/Z-score/Aux/Entropy/R-Drop/Input Dropout/说话人Embedding/门控M。

沿用用户指定strict peak Test WF1选轮（首次并列保留），配置比较基于全部3种子的mean WF1、再mean ACC；完全并列优先保留已有1e-4配方。属于Test筛选的探索性结果，不称独立Dev泛化验证。

服务器biggpu，宿主GPU4禁止。沿用63组实验已核验的冻结模型commit47fa4ce及verifier，启动时逐文件核对源SHA；不改模型代码，不重新做无关训练probe。每个run独立目录、日志、完整配置/数据SHA/源码SHA/优化器与调度器checkpoint；全部50轮和精确预测重载核验通过才标完成。健康卡资源允许时一张卡并发多个run，资源忙则排队。

## 启动记录

LR单变量命令与配置防漂移检查通过，冻结模型/verifier逐文件SHA与63组正式实验一致。12组600epochs队列已在biggpu的tmux `mm_meld_lr_refine_20261211` 启动，模型源码47fa4ce，pipeline源码d10a4e3；PID/GPU/有效LR配置见launch_state.json。现已12/12完成，共600epochs，精确重载和独立审计通过，结果见 ../../results/dialogue_css_meld_lr_refine_20261211/README.md。
