# 输入Dropout与说话人编码审计

当前先做独立InputD20，不加入Embedding。原投影不是裸Linear，而是LayerNorm→Linear→GELU→Dropout0.5。本次新增逐元素输入Dropout0.2，位置在原LayerNorm之前，三模态均使用，训练启用、推理禁用。保留原投影后的0.5 dropout和0.1 modality dropout。

原始特征物理可用性先计算再augmentation；不因随机特征删除把真实模态判成缺失。全零缺失和padding保持零，pre-extracted特征文件及缓存不被改写。新增0参数；无输入dropout时源权重和RNG保持原状，eval时有无inputdropout初始输出应完全一致。

协议：InputD20×IEMOCAP/MELD×seed0/1/42=6组450epochs，直接复用6条冻结F1-linear历史参考。原CSS，D256/2层/8head，升级共享L、共享FFN、Static Signed M、Concat Linear，BS32段对话；IEM lr5e-4/100轮，MELD lr3e-4/50轮；Cosine和AdamW1e-4。无类别权重/Z-score/Aux/Entropy/R-Drop/门控M/Embedding。MELD仍合并Train+Dev，按用户指定strict peak Test WF1选轮、保留首次并列，所有负结果保留。

## qmask的实际含义

本地审计CSS pickle及官方train_sent_emo.csv：IEMOCAP字段1为M/F，对应性别标签，不能当作跨session的唯一演员身份。MELD全部1432段对话首个说话人slot=0，按首次出现顺序编号；9是局部slot维度，不是9个固定全局角色。train官方标注含260个不同Speaker字符串。例如train dialogue0的slot0是Chandler、slot1是The Interviewer；dialogue1的slot0是Joey、slot1是Rachel；dialogue2的slot1是Monica。与CSS相应句子的文本已精确匹配。

直接Linear(qmask,D)的参数为IEM512、MELD2304（无bias），分别只能叫性别编码和局部槽位编码。它不能声称提供MELD角色专属基线。若要真实角色身份，需要从官方标注构造全局ID及训练集词表/未知角色策略，不能把局部qmask静默当作真实ID。已向用户询问编码选择；该项等待回答，独立input dropout照常推进。

服务器biggpu，GPU4禁用；冻结源代码/配置/特征SHA，健康卡资源允许时并发。正式前运行本地mask/前后向/默认兼容测试与两个真实特征2epoch probe，重载精确核验；probe不当作正式成绩。

## 启动状态

326项回归检查、两个真实特征两轮probe精确重载核验、两数据集CUDA eval初始输出等价及train可用性/梯度检查通过。正式6组450epochs队列已在biggpu tmux `mm_input_speaker_20261211` 启动，冻结源码9cf100a。日志和进程见launch_state.json，该文件是启动历史快照；现已6/6完成，共450epochs；全部精确重载与独立复算通过，结果见 ../../results/dialogue_css_input_speaker_20261211/README.md。Embedding未实现/未启动，等待用户对局部槽位与全局身份的选择。
