# IEMOCAP 三种近等容量的 M 轴更新

两层都在 O2 有符号更新旁增加一个无偏置 GELU MLP 路径，输出层权重零初始化。保留原始 dropout、掩码、残差和标准 CE。仅使用各层经过归一化和原 Value 投影的表示，不额外读取原始输入。隐藏层初始化在独立 RNG 环境中进行。初始化测试逐元素复现 O2。均未改 L、D 或分类器。基线 2,608,258 参数。

|模型|每层新增变换|总参数|
|---|---|---:|
|dense|T/A/V 拼接 768→256→768|3,394,690|
|shuffle|四个独立 192→256→192，第一层连续分组、第二层按通道序号模四分组，输出恢复原次序|3,394,690|
|history|当前与各模态可用严格历史均值拼接 1536→171→768|3,396,226|

history 的当前缺失模态对应历史输入也会置零。以每个位置为目标，只累积之前有效的句子，分母至少为一。无历史时仍可使用当前句路径。容量相近，隐藏层形状和计算量不同。

probe.csv 逐一关闭新增分支。all 表示关闭两层，layer1 和 layer2 表示关闭对应层。history 只置零历史输入，shuffle 只把第二层分组换回连续分组，后者改变了训练时通道对应关系。delta 为冻结同一检查点后干预减原始的 WF1，不能代替重新训练。

## 复现

父提交 a3260d5。biggpu 目录 /data2/yb/multimodalERC/MM_Mixer_O2Wide_20261212，环境 /data2/yb/reproduction_envs/s0/bin/python。复制本目录 py 文件、plan.json、../o2_axes/{prepare,run}.py 及 ../o2_residual_graph/launch_ier.py 到新目录。复用 prepare.base 中训练代码和原 CSS 输入。执行 python stage.py 和 CUDA_VISIBLE_DEVICES="" python check.py。验证设备后执行 nohup python -u launch_ier.py >jobs.txt 2>&1 </dev/null & 。PID 2157183，限制到宿主机 2、3 的已核实 UUID，日志目录 logs。

训练后执行 CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 python probe.py >probe.csv。同步轻量结果到 results/o2_wide 后从仓库根目录运行 python experiments/o2_wide/report.py。
