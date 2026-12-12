# O2 共享 M 轴的梯度干预

只对每个 Block 的 modality.value.weight 操作。静态 3×3 矩阵、其余网络和推理保持原样。实现在独立实验快照中生成训练入口。

每个训练批次先在相同随机状态下遮掉全段 A/V 做一次无梯度前向，再恢复 RNG，按原训练方式前向。仅对文本仍可用的有效句分组。R 是遮挡时错、原输入对，H 是遮挡时对、原输入错。两组各自的 CE 总和除以批次有效句总数，求得 r、h。其他样本始终参与总梯度 g。两次预测都有训练期 dropout，原输入也遵循原模态丢弃设置。R/H 是随训练变化的操作性分组，不能直接解释为音频或视觉的因果效应。

- audit 记录分组梯度，保留原始更新。
- project 借鉴 [PCGrad](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)。r·h < 0 时，将 g 改为 g − (r·h)(r/‖r‖² + h/‖h‖²)，恢复原梯度范数，再按原代码裁剪和执行 AdamW。
- step 在 AdamW 后读取 d = 旧权重 − 新权重，求最接近 d 且与 r、h 内积均非负的向量，写回该层。保留 AdamW 的矩估计。只约束当前批次该矩阵的一阶影响，不保证整网两组损失均下降。与按编码器和融合模块区分梯度的 [DGL](https://openaccess.thecvf.com/content/ICCV2025/papers/Wei_Boosting_Multimodal_Learning_via_Disentangled_Gradient_Learning_ICCV_2025_paper.pdf) 分组不同。此实验不主张投影算法首创。

## 复现

biggpu 上两个独立新目录分别复制本目录的 py 和 json 文件及 ../o2_axes 中的 prepare.py、run.py、launch.py。prepare.base 指向原始 O2 快照。使用 /data2/yb/reproduction_envs/s0/bin/python 和原 CSS pickle。启动前核对设备 UUID 和余量。

- 第一轮运行 python stage.py
- 第二轮先 cp step_plan.json plan.json 再运行 python setup_step.py 和 python check_step.py
- 各目录运行 CUDA_VISIBLE_DEVICES=GPU-a8bb25f8-e771-1975-ef10-fdc0679488a4 python check.py，随后 nohup python -u launch.py >jobs.txt 2>&1 </dev/null & 。launch.py 仅使用宿主机 2、3，检查 UUID 和可用显存。
- 合并两目录 runs 下同名结构的轻量结果到 results/o2_mgrad/runs，然后在仓库根目录运行 python experiments/o2_mgrad/report.py。无需复制模型权重。

diagnostics.jsonl 每行一轮。每个批次前四列是有效句数、文本可用数、R 数、H 数。两层各八列依次为 cos(r,h)、r/h 与 g 的余弦、r/h 与候选投影梯度的余弦、投影改变量相对范数、r/h 与实际下降步的余弦。只有 project 使用候选梯度。step 追加两层各五列，即 r/h 与投影前下降步的余弦、与写回后下降步的余弦、相对改变量。

phases.csv 的组间统计限两组均非空的批次。pre/post_either_pct 统计所有批次中任一组余弦小于 −0.0001 的比例，空组按零处理。strict 使用零阈值，severe 使用 −0.01。pre/post 仅 step 有写回干预。through_base_peak 按对应原始 O2 种子的峰值轮次截断，含该轮。scores.csv 的 at_base_epoch 为同轮 WF1 差值。
在 biggpu 上用 python flips.py 第一轮目录 第二轮目录 > flips.csv 比较各自峰值检查点的预测，输出仅含计数。
