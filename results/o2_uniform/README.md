# 保留真类概率，均分其余概率

[峰值汇总](summary.csv) · [逐种子轮次与 ACC](peaks.csv) · [教师分歧分组](groups.csv) · [目标构造与检查](../../experiments/o2_uniform/uniform.py)

对每条训练话语，取三个因果 O2 教师在温度 1 下的平均概率 p。保留 q[y]=p[y]，其余每类 q[c]=(1−p[y])/(C−1)。学生从头训练，损失仅为 KL(q || student)，没有额外硬标签 CE。构造 q 时需要真实训练标签。原始 full 直接使用 p。ce 为硬标签基线。复用原始 ce 与 full，新增两数据集各三个 uniform 学生。

均分同时改变非真类间相对概率、熵及部分样本的首选类别。本对照检验保留 p[y] 是否足以在均分其余概率时复现完整蒸馏收益。它与仅优化真类和其余类别合计概率的二元 KL 不同，因为均分仍要求学生拟合各非真类。不能将两组差值解释为某一机制的独立因果贡献。

训练缓存核查覆盖全部训练样本，真类概率逐条完全相同。IEMOCAP 有 465/5810 句、MELD 有 1987/11098 句的软标签首选类别改变。详见各数据集 JSON 中的缓存哈希和统计。groups.csv 按测试时三教师的最高概率类别是否一致分组。n 为独立话语数，full_fixes 与 full_breaks 为 full 相对 uniform 的三种子累计纠正和新增错误次数。分组 ACC 无法直接分解 WF1。

IEMOCAP Session 1–4 训练、5 测试，100 轮，初始学习率 5e-4。MELD 合并 train 和 dev 训练，50 轮，初始学习率 6.25e-5。沿用冻结 CSS 特征、两层因果 O2、AdamW、余弦退火、每批 32 段对话和种子 0、1、42。逐种子取测试 WF1 峰值和同轮 ACC，sd 为样本标准差。教师和学生按测试选轮，且之前在这些测试集上有过探索，不能作为独立泛化估计。

## 复跑

biggpu 上 O2_KDUniform_20261214，源版本 d964254。将 experiments/o2_uniform 三个脚本和 experiments/o2_seedkd/kd.py 放在同一空目录。每套数据的子目录下创建 runs，链接同级 O2_KDHigh_20261213 下相应数据集的 base、code、source_commit.txt。在 s0 环境下，OMP、MKL、OpenBLAS 线程均为 1。在数据集目录内将 PYTHONPATH 设为本目录下的 code，CPU 运行 python ../uniform.py iemocap prepare 0 或对应的 meld，通过后 touch ready。回到运行根目录执行 python launch.py，完成后执行 python report.py。tmux 会话 o2uniform，queue.log 记录 UUID 与 PID，运行使用宿主 GPU 0、1、2。仅服务器留存权重与逐句预测。

## 结果

| WF1 峰值 | 硬标签 | 完整软标签 | 非真类均分 | 完整减均分 |
|---|---:|---:|---:|---:|
| IEMOCAP | 71.84 ± 0.19 | 73.35 ± 0.05 | 71.59 ± 0.55 | +1.76 |
| MELD | 66.35 ± 0.10 | 66.66 ± 0.11 | 66.02 ± 0.12 | +0.64 |

六次配对中完整软标签均优于均分。IEMOCAP 教师分歧组的 ACC 差为 5.56 个百分点，一致组为 0.71。MELD 分别为 0.72 和 0.22。分组来自测试预测，样本难度没有匹配。
