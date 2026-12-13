# 将 CSS 的软蒸馏接到因果 O2

[结果](../../results/o2_csskd/README.md) · [CSS 原始损失与辅助头](https://github.com/m1iz/CSS/blob/131e72055f7eac16e36f5ec72874b55aa281b97f/model.py) · [IEMOCAP 配方](https://github.com/m1iz/CSS/blob/131e72055f7eac16e36f5ec72874b55aa281b97f/train_IEMOCAP.py)

本地 CSS_official 提交 131e72055f7eac16e36f5ec72874b55aa281b97f。移植损失和分支头，保留 O2 的因果 M→L→D 双层主干、AdamW、32 段对话、5e−4 学习率、100 轮余弦、随机种子 0/1/42。没有加载 CSS 权重。三个训练头接到第二层输出的 T/A/V 槽，每个执行 ReLU、Dropout(0.5)、Linear(256,6)。槽之间已发生信息交换。额外训练参数 4,626。推理只算原拼接线性头。辅助分支沿用 CSS 话语掩码，缺失或被丢弃的零槽也参加损失，未单独过滤。

主损失是融合头 CE。辅助项为三个槽 CE 之和，软目标项为三个 KL(融合概率 || 分支概率) 之和。按有效话语归一化，温度 1，融合头保留梯度。CSS 的 MELD 默认温度为 4，本轮仅实现 IEMOCAP。四个训练设置如下。

- aux 等权平均主损失和辅助项。
- kd 等权平均主损失、辅助项和软目标项。
- pgm 按 CSS 实现，取三项在输入投影和 Mixer blocks 上的梯度，分别归一化，再用 SLSQP 在单纯形上最小化组合梯度平方范数。权重仅用于加权原损失，不对权重反传。
- weighted 在 pgm 基础上对主、辅 CE 都用 CSS IEMOCAP 的六个固定反频率权重，KL 不加权。该组引入全训练集类别比例，包含留出场次的统计信息，仅作配方诊断。

运行配置以 distillation 字段和 distill.py 为准。通用的 class_weight=false 和 auxiliary_weight=0.3 对应未调用的 O2 原损失函数。history.json 中 kd_weights 顺序为融合、三槽 CE 之和、三槽 KL 之和。parity.py 仅提取 CSS 源文件中三个损失类，以相同合成输入检查三项损失、梯度权重、总损失和梯度。该检查不代表完整 CSS 模型复现。

## 复现

biggpu 的 /data2/yb/multimodalERC/MM_Mixer_O2CSSKD_20261213，父提交 e3e488b，环境 /data2/yb/reproduction_envs/s0/bin/python。复制本目录脚本、plan.json、../o2_general/setup_cv.py、../o2_wide/stage.py、../o2_axes/prepare.py 到同级新目录，保留 prepare.base 快照。依次执行 python setup_kd.py、CUDA_VISIBLE_DEVICES="" python check.py、nohup python -u launch.py >jobs.txt 2>&1 </dev/null &。调度进程 3858797，宿主机 0–3 按 UUID 核验，日志在 logs/。在已核验的 GPU 2 上执行 python parity.py css_reference.py，其中 css_reference.py 为 CSS 官方 model.py。

轻量记录同步后在仓库根执行 python experiments/o2_csskd/report.py。Ses01–04 轮流留出，固定第 20 轮和验证峰值平均都高于 O2、固定轮胜至少三折时才复核。将 advance.json 及 confirm.py 复制到训练目录执行 python confirm.py，再到 confirm/ 运行相同的启动命令。固定第 20 轮评估 Ses05，保持原余弦时间表，前 19 轮仅创建评估迭代器以维持随机流。重载核验后用 confirm_report.py 比较原 O2 的第 20 轮。

四折训练完成后在远端执行 python groups.py，从保存的逐条预测核对逐折 WF1，并比较相邻保留话语标签变化和延续，排除对话首句。该分组可以跨说话人，仅用于描述。组别汇总文件 groups.csv 也需同步。Ses05 固定轮复核进程 3866766，日志 confirm/logs/。复核保留每轮 PGM 权重和测试指标摘要，未按测试成绩调参。
