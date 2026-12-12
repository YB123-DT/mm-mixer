# IEMOCAP 留一场次验证

[文献记录](paper_bank.json) · [结果](../../results/o2_general/README.md)

问题是新增分支在训练时是否学得过快，以及固定特征分组是否限制了跨模态交互。复用 CSS 预提取向量。每次留出 Ses01–04 中的一场，其他三场训练，保留 Ses05 不参与筛选。每折三个种子 0、1、42，O2 原学习率 5e-4、batch 32 段对话、100 轮余弦、CE。预先指定按第 20 轮比较，同时记录每折各模型验证峰值。仅当相对 O2 的两种均值都为正且第 20 轮赢至少三折，才进入全量复核。若通过，使用固定第 20 轮和 100 轮余弦时间表，在原 120 段上重训并只评估一次 Ses05。历史测试集曾被多次查看，不能据此称为独立新测试。

- baseline 为不加新分支的 O2。shuffle 为此前每层四组 192→256→192 的 M 轴残差，第二层交错分组。
- drop 对 shuffle 的新增路径按层、按对话以 0.5 概率跳过，同一对话所有话语共享掩码。保留时乘 2。私有随机流不扰动原有 dropout。借鉴 [Stochastic Depth](https://arxiv.org/abs/1603.09382)，训练仍计算新增路径，不节省计算。独立随机流未写入检查点，本轮只支持从头训练与推理重放。
- tokens 采用 [TokenLearner](https://arxiv.org/abs/2106.11297) 启发的输入相关聚合，保留四个槽位。将每个模态投影拆成四个 64 维向量 xⱼ。按来源视角 j 计算 Pᵢⱼ = softmaxⱼ(⟨aᵢⱼ,xⱼ⟩/8 + 2·I[i=j])。P 读取四个视角，四个 MLP 分别混合三个模态，P 的转置写回。a 零初始化，初始 P 有对角偏好但非单位阵。关闭 selection 恢复原分组，不单独隔离固定平滑的作用。
- 验证峰值重载后，all 只关闭新增路径。probe 统计同一模型的依赖。切勿将干预与重训混为一谈。

## 复现

biggpu 的 /data2/yb/multimodalERC/MM_Mixer_O2General_20261212，父提交 dacec24，环境 /data2/yb/reproduction_envs/s0/bin/python。将本目录脚本和 plan.json、../o2_wide/stage.py、../o2_axes/prepare.py 复制到新目录，依赖 prepare.base 的原始快照。运行 python setup_cv.py 和 CUDA_VISIBLE_DEVICES="" python check.py。验证设备后运行 nohup python -u launch.py >jobs.txt 2>&1 </dev/null & 。仅宿主机 GPU 2、3 的核验 UUID，PID 3733710，日志在 logs。各运行保留完整生效配置、输入哈希、代码摘要、环境、逐轮成绩和验证重放。同步轻量记录后在仓库根执行 python experiments/o2_general/report.py。
