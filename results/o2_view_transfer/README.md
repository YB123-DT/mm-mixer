# 三教师与补充 TV 教师的蒸馏对照

[训练代码](../../experiments/o2_view_transfer) · [预设对照](../../experiments/o2_view_transfer/controls.md) · [人工标注分析](../o2_vote_mimic) · [M3ED ②③ 逐种子](replication.csv)

三位 O2 教师各自对训练话语执行 softmax 后取平均，记为 mean。mix 对这三位 TAV 教师和三位独立训练的 TV 教师的概率各取一半。TV 在训练和推理时都关闭音频。每种配置只需一份音频。所有学生测试时只用一个因果 O2 和原有可用模态。温度与蒸馏权重均为 1，种子 0、1、42。下表为每种子测试峰值 WF1 均值，仅供探索。IEMOCAP 用第五场测试，MELD 合并训练和开发集，二者均沿用测试选轮。M3ED 教师按验证集选择，四个文件共享同一批对话。

|配置|mean|mix|只换主标签概率 mass|只换其余类比例 rivals|验证选轮后测试 mean → mix|
|---|---:|---:|---:|---:|---|
|IEMOCAP|73.35|72.80|73.45|73.15|—|
|MELD|66.66|66.22|66.40|66.54|—|
|M3ED①|53.98|53.28|53.76|53.76|53.48 → 52.77|
|M3ED②|51.57|50.63|—|—|51.41 → 50.42|
|M3ED③|48.78|53.79|—|—|48.57 → 53.61|
|M3ED④|51.62|55.47|54.68|52.18|51.30 → 55.36|

mass 与 rivals 将 mean、mix 各取一部分，需要训练主标签，无需单独标注员记录。两者都用到了 TV 教师。M3ED④ 的主标签概率变化贡献较大，完整混合相对 mass 额外增益的对话重采样区间跨零。IEMOCAP 的 mass 对照只涨 0.096，区间为 [−0.82, 1.00]。不支持四种输入条件统一替换。

③④ 共享相同的微调音频。②③ 的非音频输入与音频宽度相同，遮掉音频后张量逐项相等，所以只需训练同一组 TV 教师。训练集删音频比删文本更容易改变教师预测的两组是③④，均从 mix 获益。该假设来自①④的探索，②③仍属同一数据集的特征对照。不能据此认定教师记忆了说话人身份。

## 文件说明

- *_view_seeds.csv、*_reuse_seeds.csv、*_factor_seeds.csv 分别为主对照、复用同一组三教师再关闭音频预测、主标签与其余类拆分。多张表中的 mean 与 mix 是同一批运行。peak 与 val 分别代表测试峰值与验证选轮后的测试结果。
- mask 和 masktext 仅在学生训练时额外随机遮蔽 30% 的合格话语音频或文本。laonly 仅在教师训练的交叉熵中加入 0.25 log 训练先验。six 是六位全模态教师，tvonly 仅用三位 TV 教师。human 为额外人工监督参照。
- *_paired.csv 对固定三个种子按完整测试对话配对重采样 3000 次。区间没有校正选轮、多重比较或教师重训变异。*_errors.csv 中 total 是三个种子的次数之和。*_specialist.csv 和 *_second_pass.csv 统计教师集成，学生成绩另列。
- biggpu 的 /data2/yb/multimodalERC 下保留 O2_ViewTransfer、O2_ViewCount、O2_CSSViews、O2_ViewReuse、O2_ViewReuseCross、O2_ViewFactor、O2_ViewFeatures、O2_ViewReplicate、O2_ViewAudit 各自带 _20261215 后缀的目录。CUDA 初始化中断的任务在写入首轮前重启，已完成任务沿用。只发布聚合统计和代码。
