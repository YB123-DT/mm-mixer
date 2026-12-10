# 分模态 L 轴快速消融

固定最佳 Run A，仅分别绕过文本、音频、视觉的整个 L 轴残差更新。六组独立从头训练，seed=2025；不删除原始输入、不修改 M/D 轴、辅助头、共享 QKV、距离衰减或门控，不添加参数。

| 数据集 | 去文本 L (`av`) | 去音频 L (`tv`) | 去视觉 L (`ta`) | 复用基线 WF1 | LR | 训练轮数 |
|---|---|---|---|---:|---:|---:|
| IEMOCAP | iemocap_no_l_t | iemocap_no_l_a | iemocap_no_l_v | 70.71 | 5e-4 | 100 |
| MELD | meld_no_l_t | meld_no_l_a | meld_no_l_v | 66.26 | 3e-4 | 50 |

统一 D=256、2层、8头、FFN ratio=4、dropout=0.5、attention dropout=0.1、batch=32段对话、Cosine、无类别权重CE、auxiliary weight=0.3、modality dropout=0.1、weight decay=1e-4。保留physical辅助mask、projection辅助上下文、因果注意力、说话人解耦、动态模态路由及辅助熵。既定选轮口径为test WF1；本批为单种子诊断。

数据直接复用CSS pickle，完整路径见plan.json。基线文件位于`results/dialogue_css_staged_capacity_20261209/runs/{iemocap_dim_0,meld_dim_0}`，不重新训练。预期参数量分别为2,913,848和2,584,120。

`run_grid.py --plan <plan.json>`在biggpu冻结代码快照中运行。启动前拒绝已有state、run目录或日志；保存源码、计划、控制器、核验器SHA256和commit。仅使用计划中的GPU UUID，禁止宿主GPU4；至少8000MiB空闲，每GPU最多3个本队列进程、4个总计算进程；外部任务存在且利用率≥90%的卡不接新任务。每5秒至多启动一组，保存命令、环境、PID、设备及输出路径。输出或源码改变不静默续跑，不自动重试。

训练退出后独立重载核验预测、完整预算与Cosine轨迹，并逐项检查实际生效配置及参数量；通过后才标记completed。全部六组进入终态后，在本地执行`python experiments/dialogue_css_temporal_modalities_20261210/collect_results.py`。收集器保留失败项，归档config/history/metrics/verification，验证特征SHA和划分与基线一致、模型和训练配置仅新增消融字段/输出路径不同，生成WF1、ACC、逐类F1、参数量及对基线百分点变化的完整表格。只收集小型JSON，不下载权重或原始特征。

解释边界：绕过L轴会同时移除当前句自身的残差更新，因此不是仅删除历史的纯消融；M轴仍可能间接传播被选模态历史。结果不能直接证明共享时间参数不合适。本批不加入模态独立距离衰减，待结果支持后再讨论。

已启动：2026-12-10 UTC，biggpu 持久 tmux `mm_temporal_modalities_20261210`；冻结模型 commit `ae6f004a079466472a30ecec67fcb89c5c538e10`。两数据集各两轮真实特征检查通过独立重载预测与 Cosine 核验（probe_verification.json）；不作为正式分数。launch_state.json 是启动快照，远程 state.json 为实时状态。

已完成：6组均跑满预算并通过独立重载预测、Cosine轨迹、实际配置和参数量核验；完整结果、逐类F1和各轮历史见 [结果报告](../../results/dialogue_css_temporal_modalities_20261210/README.md)。
