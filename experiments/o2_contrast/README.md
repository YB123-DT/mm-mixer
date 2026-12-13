# 因果 O2 的当前状态与历史摘要

[验证结果](../../results/o2_contrast/README.md)

只改第二层 L 轴。保留 O2 的 M→L→D 顺序和原两条说话人轨道。每条新分支复用该关系的 QK 分数及距离衰减，仅对严格过去且该槽有效的键归一化，平均八头的分布，汇聚 LayerNorm 后的同槽历史向量 c。当前同槽向量记为 x。两种方案均用同人、异人各自的无偏置 256→64→256 GELU 网络，末层零初始化，原输出投影后、残差 dropout 前相加。某关系没有历史键时该分支严格置零。无未来输入，无标签变化监督。

- context 输入 c，检验额外历史摘要是否有效。
- contrast 输入 x−c，检验显式相对变化相对于单纯历史的增益。此对照还改变了当前状态的直接输入，不能单独识别减法本身的效果。

两组均新增 65,536 参数，初始权重逐项一致。复用原始四折验证 O2 的 12 次训练。三种子 0、1、42，100 轮，余弦退火，batch 32 段对话，学习率 5e−4，CE。第 20 轮 WF1 为主，同时考察峰值和 15–25 轮平均。沿用相对 O2 固定轮和峰值平均均提高、固定轮胜至少三折的复核条件。峰值在同一验证集选择与报告。变化与延续分组按相邻保留话语的真实标签定义，可跨说话人，排除首句。旧 O2 缺少第 20 轮逐句预测，故该轮分组只比较两个新增方案。关闭新分支的干预复用权重，不等于重训。

biggpu 路径 /data2/yb/multimodalERC/MM_Mixer_O2Contrast_20261213，父提交 d897eb3，s0 Python，宿主机 GPU 0–3 逐个核验 UUID，调度进程 3846380，日志 logs/。将本目录 Python 脚本和 plan.json 连同 ../o2_general/setup_cv.py、../o2_axes/prepare.py、../o2_wide/stage.py 复制到同级新目录，保留 prepare.base 快照与相邻 O2General 目录。运行 python setup_relation.py、CUDA_VISIBLE_DEVICES="" python check.py，随后 nohup python -u launch.py >jobs.txt 2>&1 </dev/null &。训练结束后用 python groups.py 和 python ablate.py 汇总，在已核验的宿主机 GPU 2 上重放。仅同步汇总记录至 results/o2_contrast，在仓库根运行 python experiments/o2_contrast/report.py。

追加探索只保留其他说话人分支。原差分模型关闭此分支时，四折变化句错误均增加，因此再训练 12 组以检验该效应是否能迁移。路径后缀 _Inter，调度进程 3850928。以 inter/ 下同名文件覆盖初轮脚本，复用初轮 launch.py、run.py 等，groups.py 依赖相邻初轮目录。同步汇总到 results/o2_contrast/inter 后在仓库根运行 python experiments/o2_contrast/inter/report.py。该追加配置由同一验证集的诊断启发，是探索性结果。
