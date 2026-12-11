# MELD 学习率第二轮细扫

第一轮较优候选LR7.5e-5，平均WF1=66.2281；当前观察不支持学习率越大越好。本轮新增2.5e-5、6.25e-5、8.75e-5，各seeds0/1/42，共9组450epochs。保留此前7个LR水平、21条同配方历史运行，不重复训练。

只改LR，固定无S、无类别权重F1-linear：dropout0.4、modality_dropout0、D256、2层、8头、共享升级L和FFN、Static Signed M、Concat Linear、BS32段对话、50轮、Cosine、AdamW1e-4、attention_dropout0.1。原CSS特征，MELD仍合并Train+Dev；不叠加任何其他机制或预处理。

全3seed mean Test WF1优先，其次mean ACC，完全并列保留7.5e-5候选；另行保存的用户指定65.89/66.09/66.28及CURRENT_BASELINE.md原样保留。配对差值相对7.5e-5，不能挑不同seed各自最佳LR后凑平均。仍属Test筛选探索性结果。

biggpu执行，GPU4禁止。复用原47fa4ce模型/verifier，逐文件SHA核对不变，每run独立配置/日志/checkpoint/源码和数据SHA。全部50轮及精确重载核验通过才标完成，资源允许时健康GPU并发。

## 启动记录

精确小数LR命令、冻结配方、21条历史参考及完整3seed选择检查通过。源码/verifier复用SHA一致。9组450epochs已在biggpu tmux `mm_meld_lr_refine2_20261211` 启动；模型源码47fa4ce，pipeline源码aa86781，PID/GPU与有效LR配置见launch_state.json。现已9/9完成，共450epochs；全部重载和独立复算通过，结果见 ../../results/dialogue_css_meld_lr_refine2_20261211/README.md。
