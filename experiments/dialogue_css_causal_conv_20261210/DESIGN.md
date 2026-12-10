# 升级 L 的历史注意力与唯一 Conv 对照

本轮独立 worktree/branch：experiment/causal-dwconv-k3-20261210。主工作区 /data2/yb/paper/mm-mixer 的main/代码/已有checkpoint不修改。只有下述k3 Conv候选，不新增Adapter、Router、独立FFN、损失或超参搜索；之前未决定的类别bias拟合继续保持未执行。

## 固定比较

L0为已核验原始CSS F1-linear的6个历史运行；L1为升级L加并行causal DWConv k3，两数据集各seeds0/1/42，共6fresh/450epochs。L1使用当前L输入的共享PreLN表示，先屏蔽物理缺失和padding，沿原对话位置卷积，B×模态合成batch；不压缩缺失槽，也不改说话人编号。T/A/V共享同一组depthwise filters，每block独立一套；groups=D，bias=False，stride/dilation1，只在左侧pad2，覆盖当前、t−1、t−2。k3不等于三句历史。

局部更新与原Attention更新相加后，使用原L的同一次Dropout和残差；不替代Attention，不卷积全局Attention结果，不加新LN/激活/门控。实验类可复用原PreLN再算一次；默认开关False完全走旧L路径。权重零初始化并保护RNG，确保公共初始化/初始函数/公共梯度与基准一致；两block新增2×256×3=1536参数。IEM总2,609,794，MELD2,279,807，以实例核对为准。

其余配方严格保持：rawCSS、F1-linear concat768→C、sharedFFN、共享QKV等升级L（含现有模态/关系/head衰减）、StaticSignedM G1、causal、无Aux/Entropy/CW/Z-score。D256/2层/8heads/FFN4D/dropout.5/attn.1/moddrop.1/batch32段对话/AdamWwd1e-4/Cosine eta_min0。IEMlr5e-4/100epochs，MELD3e-4/50epochs，MELD Train+Dev继续合并11098句。沿用用户已有test-WF1严格首峰选轮，不改变预算或seed。

## 先做零训练Attention距离统计

原F1-linear两数据集三种子，固定旧ed4代码和原已选checkpoint。通过不修改返回值的hooks读取eval态实际attention_dropout输入(同/跨说话人轨迹)，并捕获gate做原fallback一致的g*intra+(1−g)*inter系数混合。6个TAV必须逐预测/指标精确重放；统计不修改模型、不重训或重选epoch。

按dataset/seed/block/modality/head/轨迹，记录current、t−1、t−2、t−3、t−4+。分母为有效可用query；raw关系空行单列，mean仅对有key行。报告all-valid与querypos>=4两个cohort、各bin eligible rows/nohistory、排self的history ratio-of-sums、均匀可用key参考mass以及head学习衰减和历史加权距离。历史条件比例与含self原始质量不得混用；远距离bin包含多个key，不能将其总量直接解读为单key偏好。

Gate-mixed只是加权系数分布，真实输出还经过不同关系Output Projection和Value，不能称因果特征贡献。局部head/当前质量高也不能单凭权重证明Conv冗余；对话短/缺失/预提取表示及早期M交互也影响解释。先完成该统计并向用户报告后才放行正式Conv训练；门槛只检查6重放与产物/哈希，不按距离比例或正分数筛选。

## 资源、冻结与交付

均固定biggpu，host GPU4禁止，健康UUID白名单与同卡多任务资源检查不变；Attention纯CPU并控线程，Conv正式使用已有GPU队列。统计/训练使用独立root，代码/最终配置/seed/环境/数据/checkpoint/脚本/结果SHA和PID/命令/UTC保存。先通过旧路径回归、causal/mask/边界/真实梯度与两组真实特征probe。所有预定种子和负结果完整报告；3seed齐全后给sampleSD。不自动把实验并入main。

统计范围补充：Attention质量不包含L的identity residual；后层key/value本身也可能携带之前的上下文。距离分布描述读取位置，不直接等于信息年龄或预测贡献。
