# M轴零输出非线性增量

两个分支分别从原M4构建，均保留原LN、Value、9参数Signed W_lin、Dropout和残差。W_lin继续训练，不冻结。Value输出[B,L,3,D]转置为[B,L,D,3]后，按模态轴做共享无偏置MLP：

- M_GELU：3→16→3，GELU；每层+96、两层总计+192参数。
- M_SwiGLU：两个3→16分别做SiLU门与线性Value，再逐元素乘、16→3；每层+144、两层总计+288参数。

仅输出矩阵W2零初始化；W1/Wg/Wv按原Linear随机初始化。新增初始化使用fork_rng，保持主干同种子参数和后续Dropout随机流不变。默认初始输出严格等价M4；W2第一步先获得梯度，输入投影随后开始学习，不能将首次W1零梯度误判为断梯度。支路与线性更新求和后只使用原来的单次Dropout，没有新门控系数或偏置。

缺失源在LN/Value输入置零；非线性输出在目标模态再次屏蔽，padding和全缺失输出零。无Aux/Entropy、类别权重/ρ、Z-score、S或其他新模块。该支路按样本和通道响应，参数在通道位置共享，不是每个通道一套独立参数；也不保证一定学到反语或自动抑制噪声。

IEMOCAP参数量：M4=2608258，GELU=2608450，SwiGLU=2608546；MELD：2278271、2278463、2278559。原M4配方固定：D256/2层/8头/FFN4D、BS32段对话、Cosine、AdamW weight_decay1e-4。IEMOCAP lr5e-4/dropout0.5/modality_dropout0.1/100epochs；MELD lr6.25e-5/dropout0.4/modality_dropout0/50epochs。仍用原CSS，MELD训练合并Train+Dev，保留既定探索性Test峰值WF1选轮。

每个方案两数据集各seed0/1/42，12组新训练900epochs；M4复用已精确复现的六次同配方训练。biggpu，禁用宿主GPU4，冻结代码/配置、独立目录。真实特征小规模核验后启动，所有种子和负结果保留，不预设SwiGLU胜出。训后保留学习到的W_lin/W1/Wg/Wv/W2及更新核验，后续再决定是否有可解释的模式值得画图。

## 启动核验

365项回归、4组实际特征两轮精确重载及8项CUDA检查通过；新增分支初始logits/hidden精确等价M4，默认CPU/CUDA随机流一致，首步W2及第二步输入矩阵梯度正常。冻结源码c05caac，12组900epochs已在biggpu启动，具体GPU/PID见launch_state.json。

## 完成记录

12/12组900epochs完整完成，全部精确预测重载、参数更新和配置核验通过。[结果目录](../../results/dialogue_css_m_axis_nonlinear_20261211/README.md)保留全部单种子、逐类和每轮指标；[分析](../../results/dialogue_css_m_axis_nonlinear_20261211/ANALYSIS.md)保留无稳定收益的结果。GELU在两个数据集均仅1个seed提高；SwiGLU的MELD三个seed均与M4逐条预测相同。额外推理核验显示SwiGLU支路确实执行/更新，但输出L2仅为原线性M更新的约0.17%～0.48%，改变logits而未改变argmax。没有追加调参或改主模型默认路径。
