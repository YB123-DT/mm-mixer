# F1-linear 上的温和类别权重与分模态 FFN

本批基准固定为已完成的 Clean C1 + 直接拼接单层线性头，不沿用加权求和的消融结论。复用前批 F1_linear seeds 0/1/42 指标、配置和重载证明。模型、特征和训练均留在 biggpu；宿主 GPU4 禁止。

## 固定的30组新训练

两个数据集 × seeds [0,1,42] × 五种设置，每组单独从头训练：

| 设置 | 输入 | 权重 | L / D | 主要比较 |
|---|---|---|---|---|
| ZA | 仅音频 Z-score | 无 | 共享 / 共享 | 与历史 F1-linear，只改变音频标准化 |
| W015 | 同 ZA | rho=0.15 | 共享 / 共享 | 与 ZA，只改变 CE 权重 |
| W025 | 同 ZA | rho=0.25 | 共享 / 共享 | 与 ZA，只改变 CE 权重 |
| T3a | 原 CSS 特征 | 无 | 共享 / 独立 | 与历史 F1-linear，只改变 D 分支共享 |
| T3b | 原 CSS 特征 | 无 | 独立 / 独立 | 与 T3a，只改变 L 分支共享 |

先完成 ZA 六组及重载，再运行12组 W，再运行12组 T3；分数下降不影响阶段放行。T3b 对 F1-linear 同时改变 L/D，只作为总结构差值；不得将它解释为单项 L 消融。

## 权重与归约

使用实际优化训练集合中每类有效话语计数 n_c，w_c = n_c^(-rho) / mean_j(n_j^(-rho))。不读取测试标签估计权重；MELD 计数对应合并的 Train+Dev。原始反频率策略继续保留为旧路径，本批不使用。rho=0 作为单元验证应等价于无权重 CE，不额外开正式运行。

训练保留 PyTorch 加权 CE 的 mean 语义：每个 batch 为 sum_i(w_yi*NLL_i) / sum_i(w_yi)，而非除以话语数。均值归一化到1便于记录和解释，不改变这一归约下的损失值。辅助头、辅助损失、熵全部关闭。

## 控制与可否定的假设

温和权重是否改善长尾类别、且不明显损伤 neutral/ACC，需要同时报告所有种子的 WF1、ACC 及逐类 F1；不能只展示 fear 或 disgust 的有利变动。独立参数能否提供更好建模也需要实验，不预先认定共享参数污染文本，或预先认定噪声/错配比例。concat、归一化、容量提升的实际组合效果与前批不同，必须使用本批的正确参考组。

T3 的独立分支从已有共享分支复制初始化，保留原来的 mask、残差与 dropout 分布；不同时改变 M 路由、分类头、学习率或预算。参数量以实例统计为准，不采用预估3.8M。分模态L保留已有模态/关系/head衰减，并独立QKV、关系Output、Gate及Norm。

## 数据和预算

CSS pickle/字段/哈希与前批一致。IEMOCAP Train120/5810、Test31/1623；MELD Train+Dev1152/11098、Test280/2610，继续合并训练。Z-score复用前批统计及完整哈希，IEMOCAP仅Train拟合，MELD仅官方Train1038/9989拟合，不重新估计，也不使用Dev/Test估计均值方差。缺失模态先在原始特征计算physical mask，标准化后缺失向量保持0。

D256、2层、8heads、FFN ratio4、dropout0.5、attention dropout0.1、modality dropout0.1、batch32段对话、AdamW weight decay1e-4、Cosine eta_min0。IEMOCAP lr5e-4/100epochs；MELD lr3e-4/50epochs。causal上下文，静态Signed M的G=1，Projection辅助头配置但无实际辅助分支。按用户持续指定的test-WF1严格首峰选轮，不改变选择规则。

每run冻结commit/源码哈希、完整生效配置、环境、种子、数据哈希、优化Train/Test IDs、计数/权重向量、PID和GPU UUID。训练状态与独立预测重载证明共同决定completed。失败原样保留，不因负结果换seed或扩大搜索。三个种子完整后才汇总mean±sampleSD(ddof1)。最终不自动替换默认CLI，也不修改论文。
