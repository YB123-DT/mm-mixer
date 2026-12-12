# M 轴跨场次实验

服务器 biggpu，父提交 b042efc，环境 /data2/yb/reproduction_envs/s0/bin/python。沿用 [O2 四折协议](../o2_general/README.md) 和 frozen CSS。每折留出 Ses01–04 中的一场，用其余三场训练。每场有两位不同说话人，编号为场次与 qmask 列的组合。仅下游说话人隔离，未验证预提取器是否见过这些说话人。整场留出也改变了对白和场景，无法把差异唯一归因于身份。

## 两组训练

agree 在两层各自的六个非对角有符号权重上计算每个训练场次的 CE 梯度。按整个批次有效话语数归一化，三组梯度之和与原始梯度每步核验。仅当三个训练场次都出现且同一权重同时有正负梯度时，将其本步原始梯度置零。其余原始梯度不变。全局裁剪、AdamW 动量和权重衰减仍生效，参数未被冻结。edge_mask 首列为批次场次数，其后按层和矩阵非对角行优先排列。新参数为零。

audio1 为查看 O2 验证边贡献后提出的探索性对照，仅屏蔽第二层 A→T 和 A→V，保留音频自身、接收边、第一层和最终拼接。此处 A 指当前槽位，已经过第一层多模态传播。该变体未在独立数据上确认。两组均不读取测试预测，不调超参。

## 复现

两个目录位于 /data2/yb/multimodalERC。准备公共文件 ../o2_axes/prepare.py、../o2_wide/stage.py、../o2_general/setup_cv.py。另需原始 O2 以及 MM_Mixer_O2General_20261212 快照。

1. MM_Mixer_O2EdgeCV_20261212 使用本目录 run.py、agreement.py、check.py、setup_edge.py、plan.json、probe.py 和 ../o2_general/launch.py。执行 python setup_edge.py。启动 PID 3754110，宿主机 2、3。
2. 同级后缀 _Audio 的目录使用 audio/ 下的 run.py、check.py、launch.py、setup_audio.py、plan.json。执行 python setup_audio.py。首次空启动文件未产生任务，已修正并核验。实际启动 PID 3756566，宿主机 0、1。
3. 每个目录在准备后执行 CUDA_VISIBLE_DEVICES="" python check.py。核实健康卡 UUID 和余量后运行 nohup python -u launch.py >jobs.txt 2>&1 </dev/null & 。各目录 logs 保存逐轮日志，jobs.txt 记录 PID、UUID、退出码。
4. 在第一目录运行 python probe.py baseline >baseline.csv 和 python probe.py agree >agree.csv，物理卡 2。运行 python probe.py baseline pair >both_audio.csv，物理卡 3。通过 CUDA_VISIBLE_DEVICES 绑定相应 UUID。仓库 probe.py 为远端 pair.py 的兼容版，单边运行使用原 probe.py。所有检查点先重放验证集预测，再逐边干预，每次恢复原权重。pair 模式同时关两条音频出边。探针只作用于主干及 agree。
5. 同步两个目录的轻量结果到 results/o2_edgecv 及其 audio 子目录，基线依赖 results/o2_general。从仓库根运行 python experiments/o2_edgecv/compare.py。

edge gain 为开启减关闭的 WF1 百分点。在每个模型上分别对训练的三个场次及留出场次计算。seen 为同一场次出现在其他三折训练集时的平均，held 为留出时的结果。先按种子再按场次等权。other_train 是同一模型的三个训练场次平均。speaker=all 在整场合并计算，单人则只统计其目标句，仍保留全段历史。反转按三种子均值严格从正到负定义，未设幅度阈值。三个种子与交叠训练折并非独立重复。
