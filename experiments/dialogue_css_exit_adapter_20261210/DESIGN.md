# 出口专门化与零初始化模态 Adapter

## 先核事实

前批 T3b 的 MELD Disgust 平均F1为25.362647，并非整体WF1；整体WF1为65.711155。T3a的Disgust逐种子为34.645669/34.146341/33.766234。指标不可混为一谈。

当前两个block的次序确实为L→M→D、M→L→D。共享L仍包含已有模态/关系/head衰减，并非所有时间参数100%共享。Static Signed M既有3×3有符号路由，也有D×D共享Value Projection、PreLN和残差；不能描述为总共只有9个参数。

按通道相加使“表示是否兼容”成为合理假设，但参数共享不保证语义坐标严格一致，独立模块也可端到端学到可融合的表示。单凭T3a/T3b成绩不能确认失配或梯度污染。

## 纯推理诊断

使用已选定的MELD F1-linear与T3a checkpoints各seeds[0,1,42]，不重新训练或挑选轮次。分别输入TAV、TA、TV、T，共24组。移除一个模态时将整段对话该模态输入置0，有physical_available时同步屏蔽；让模型既有mask屏蔽中间M路由行列和最终concat区块。原TAV必须逐预测复现保存结果。

保存7类precision、recall、F1、support、预测类计数、混淆矩阵、WF1、ACC、macroF1，以及同seed配对和sampleSD。Disgust单独展开P/R/F1。输入删除是固定参数下的敏感性检查，不等于重新训练T/TA/TV模型，不足以证实训练期梯度干扰或某一特征被唤醒。

## 固定12组正式训练

基准为原始CSS输入的F1-linear（前批六个历史运行），不叠加音频Z-score或类别权重。

| 设置 | 修改 | 新运行数 |
|---|---|---:|
| S1 | 仅最后Block的PreLN+FFN分模态，前面FFN共享；L沿用共享QKV等原配置 | 6 |
| S2 | 两个Block均保留共享PreLN+FFN，增加各模态bias-free D→32→D Adapter，上投影零初始化 | 6 |

两个数据集，seeds0/1/42，共12个fresh runs，900epochs。S1增加1,052,160参数，S2增加98,304参数；以实例统计和核验为准。本轮只用r32，不扩大为rank网格。两个方案可并行，不按成绩筛选后续运行。原始F1-linear六组只作为历史参考，不冒充新训。

S2输入为共享PreLN后的表示，支路无新增dropout；down正常初始化、up零初始化，构建时保护主干初始化和后续dropout RNG。初始化前向应与共享基准一致；先验证up首步梯度，再验证down后续步得到真实梯度，不能把零初始化首步down零梯度当Bug。S1仅复制最后层，D256存在之前已记录的浮点核舍入误差，按明确数值容差验证。既有shared/modality路径和state keys保持兼容。

## 协议与资源

所有模型训练与评测均留biggpu，GPU4禁用；纯推理优先CPU并控制线程/并发，若TAV无法数值重放则报告并按健康GPU复核。正式训练沿用健康卡UUID白名单和同卡多任务资源检查。

CSS划分/特征/字段/哈希完全沿用。IEMOCAP Train120/5810，Test31/1623；MELD Train+Dev1152/11098仍合并，Test280/2610。不重新提取或标准化特征。D256、2层、8头、FFN ratio4、dropout0.5、attention dropout0.1、modality dropout0.1、batch32段对话、AdamW wd1e-4、Cosine eta_min0；IEM lr5e-4/100轮，MELD lr3e-4/50轮。L Upgrade、静态Signed M G1、concat768→C、causal、无aux/entropy/类别权重，按用户既定test-WF1严格首峰选轮。

源码/commit/完整生效配置/种子/环境/数据版本/PID/GPU和输出独立冻结记录。先通过代码与真实特征小检查再正式训练；训练退出和独立重载共同确定completed。保留每个预定种子和负结果，不为正结果扩大搜索或额外调参，不提前声称S1保证对齐或S2抗过拟合。不修改论文。
