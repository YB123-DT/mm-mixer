# FFN 放置、类别偏置与类别×模态干预

本轮只做用户指定三项。不增加Adapter、动态Router或额外FFN结构，不扫网络容量。模型训练及推理继续留biggpu，宿主GPU4禁止。

## 1. FFN放置的完整2×2对照

新增E：第一个Block的PreLN+FFN模态独立，其余FFN共享；L/M、分类头与其他协议不变。IEMOCAP/MELD各seeds0/1/42，6fresh runs共450epochs。历史F1-linear(shared/shared)、S1(shared/private)、T3a(private/private)共18条运行复用已核验结果，不重新训练。

E与S1参数完全相同：IEM3,660,418，MELD3,330,431，均比F1-linear多1,052,160。比较E−F1、E−S1(同容量)、T3a−E、T3a−S1，以及交互T3a−E−S1+F1。不能把指标双差自动等同训练因果机制。

所有组rawCSS、无Z-score/类别权重/aux/entropy、L Upgrade共享QKV等、StaticSignedM G1、concat768→C、causal。D256/2layers/8heads/FFN4D/dropout.5/attn.1/moddrop.1/batch32对话/AdamWwd1e-4/Cosine。IEMlr5e-4/100epochs；MELD3e-4/50epochs。MELD仍Train+Dev合并。沿用用户既定test-WF1严格首峰选轮，完整预算不早停。

## 2. 固定checkpoint的类别偏置诊断

F1-linear与T3a，两个数据集、seeds0/1/42，共12个固定模型。先以eval模式缓存原Train/Test logits、labels及对齐索引，TAV Test必须精确复现原选中预测。Train在MELD仍是合并的11098句，标注seen_by_checkpoint=True；不能把已训练过的官方Dev当独立校准集。

真实偏置拟合的数据来源已向用户询问，答复前不拟合真实模型偏置。可独立完成每类margin z_c−max(z_other)的AP/AUROC，和固定单类偏置delta=[−2,−1.5,−1,−.5,0,.5,1,1.5,2]的完整PR/F1/总体指标曲线。不按Test最优点选偏置或把它当泛化提升。单类常数偏置只改变该类margin工作点，不改变该类margin排序；它不保证其他类排名不变。

可选拟合仅调整6/7个mean-zero类别bias，不训练backbone/head；float64未加权NLL凸优化，无超参搜索。若用现有Train拟合，必须标为insample机制诊断，不能称独立校准结果；若用户选择独立校准集，则另建明确不重叠的训练/校准协议后重训。禁止Test作为拟合来源。排序差异能提示超越单一类offset的判别变化，但不能直接证明纯表示改善，因为模型和分类器共同训练。

## 3. 类别×模态输入干预

两模型×两数据集×三seed×7非空输入(tav,ta,tv,av,t,a,v)，共84条件。复用既有MELD24个条件，新增60个。固定原已选checkpoint，不重新训练或按输入条件重选轮次。删除覆盖整段对话，raw模态向量置零并同步physical mask；检查hidden、M行列和concat区块均屏蔽。

保存各类P/R/F1/support、预测数、混淆矩阵、WF1/ACC/Macro以及加入模态的条件边际效果。逐样本按真实类别记录错→对、对→错和净收益，避免只看总体均值。输入删模态不是独立单模态训练，也不是训练期因果干预；条件间指标变化可以描述互补/干扰模式的证据，不能直接宣称找到根因。

## 记录与交付

源码/配置/数据/已选checkpoint/缓存文件及脚本SHA、服务器/设备/PID/命令/UTC、种子、完整预算和预测重放均留档。冻结代码不受后续编辑影响；使用独立root和持久进程。CPU推理严格控线程，正式训练优先健康GPU同卡并发并检查资源。所有预定种子、失败和负结果完整报告，不为有利分数扩实验。每组完整三种子后才给mean±sampleSD。结果与实现经验证后上传GitHub，不上传权重或原始CSS数据，不修改论文。
