# Clean C0–C4：修改与实验计划

先用现有129项回归保护旧模型行为，再为M轴恒等删除、Signed TinyNet和新实验协议写失败测试，按model、CLI、队列/报告、独立集成验证分别实施。复用现有训练、损失、数据与队列，不加依赖、不改其他项目文件。

## 矩阵与固定项

每组两个数据集，seeds=[0,1,42]，共30组独立新训练；不混入旧seed2025或Aux存在的旧Static M结果。

| 编号 | L轴 | M轴 | Aux/Entropy | 因果性 |
|---|---|---|---|---|
| C0 | 原始L | Static Signed M | 全关闭 | causal |
| C1 | L Upgrade | Static Signed M | 全关闭 | causal |
| C2 | L Upgrade | 无中间M残差更新 | 全关闭 | causal |
| C3 | L Upgrade | Static+TinyNet signed residual | 全关闭 | causal |
| C4 | L Upgrade | Static Signed M | 全关闭 | bidirectional |

Clean均显式auxiliary_entropy=false、auxiliary_supervision=false、router_entropy=none、fusion_entropy=none；无辅助头及其前向，无熵计算，只有主CE。辅助系数虽保留0.3作为既定训练参数，辅助项严格为0。最终mask-aware可学习加权聚合保留，无熵输入。

原CSS字段10/11不变，MELD Train+Dev合并1152段/11098句、Test280段/2610句；IEMOCAP Train120段/5810句、Test31段/1623句。D256、2层、8头、FFN4D、dropout0.5、attention dropout0.1、batch32段对话、modality dropout0.1、AdamW weight decay1e-4、无类别权重CE；IEMOCAP lr5e-4/100轮，MELD lr3e-4/50轮，Cosine T_max=预算/eta_min0。按既定精确test-WF1严格提高选轮，同分保留首次。

L Upgrade沿用此前已验证实现：每层raw_decay[3,2,8]，有效初值8头0.005..0.5 logspace，intra/inter独立Output克隆同一起点，QKV/LN/标量gate保持。C4同时放开两个L block的未来键，不把其额外未来信息视作与causal配置相同的输入条件。

## M模式实现

MixerConfig新增可选modality_mixing，None回退原dynamic_modality；显式模式dynamic/static/none/tiny控制实际模块。默认与旧模型逐位兼容。C2无M模块参数，输出仅保留输入与可用性mask，返回零route用于诊断接口；L、D、最终聚合与单分类头继续存在，因此不是无多模态融合。

C3每个block独立9→32→9 GELU TinyNet，617参数，2层共1234。保留原Static模块的LayerNorm、signed Linear(3,3)、Value Projection、Dropout与残差。描述量从当前M输入的pre-LN表示计算，而非LayerNorm后：

`p=[r_T,r_A,r_V,c_TA,c_TV,c_AV,a_T,a_A,a_V]`。

先按dropped availability屏蔽缺失流；RMS用L2范数/sqrt(D)，避免sqrt(0)的反向不稳定；余弦eps=1e-8，缺失pair置零。W=static_weight+0.1*tanh(TinyNet(p))，source/target缺失行列再置零；不做softmax，允许正负系数。Value仍来自原LN后的向量，最终输出与原Static相同形式。每次TinyNet末层weight/bias零初始化。

TinyNet参数初始化在CPU fork_rng上下文中执行并恢复主RNG，不改变其他模型参数的初始化及训练dropout序列；不调用可能污染CUDA状态的manual_seed。这样C1/C3整个模型在初始化时的共同权重、输出、RNG精确一致。零末层意味着TinyNet首层第一步梯度为0是正常现象，验收其在后续步骤真实更新，不误判为无梯度故障。

## 验收与交付

比较C1−C0（Clean条件下L升级）、C1−C2（中间Static M贡献）、C3−C1（Tiny vs Static）、C4−C1（未来上下文）。每个种子独立给WF1/ACC、最佳轮、参数量；完整三种子才给mean±样本SD(ddof1)，保留全部正/零/负差值和失败项。不给TinyNet预设抗过拟合或性能提升结论。

先完成接口、严格初始化等价、mask/因果性与梯度验证，再以两数据集真实特征小规模检查，最后biggpu持久队列启动30组。使用健康GPU UUID排除GPU4，单卡最多3个本队列/4个总计算进程，至少8000MiB空闲，低利用率时并行，不改batch或预算。每次运行保存冻结源码commit/hash、完整配置、数据/划分hash、环境、命令、PID、设备、history及checkpoint；满预算后独立重载预测与Cosine核验通过才记completed。
