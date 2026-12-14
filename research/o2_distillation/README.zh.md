# 情绪识别、情感分析与多教师蒸馏

按公开摘要和论文页面初筛。前六篇为对话情绪识别，随后三篇为多模态情感分析，末两篇为邻近任务。未逐篇复现或核对全部训练协议。

1. [CMPD · Knowledge-Based Systems 2026](https://doi.org/10.1016/j.knosys.2026.117114) — 用 Kendall 秩相关筛选模态代理间双向蒸馏。最接近软标签筛选，比较对象是不同模态。
2. [Multi-stage and Multi-target KD · ICME 2025](https://doi.org/10.1109/ICME59968.2025.11208939) — 跨阶段传软标签和话语表示，再传模态共享及特有知识。可对照同阶段多种子教师。
3. [SDT · IEEE TMM](https://ieeexplore.ieee.org/abstract/document/10109845/) — 用融合模型的软标签与硬标签监督模态分支。适合作为模型内部自蒸馏对照。
4. [DualDistill · ICT Express 2026](https://doi.org/10.1016/j.icte.2026.04.004) — 先用 EMA 自蒸馏增强文本，再从文本迁移至音视频。适合检验固定文本教师的假设。
5. [Emotion Recognition in Multi-Speaker Conversations · Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.212/) — 把文本知识传给音视频，同时改动说话人识别与融合。整模得分不能单独归因于蒸馏。
6. [CoRe-KD · AACL 2026](https://aclanthology.org/2026.aacl-long.76/) — 完整教师提供预测、融合状态和各模态状态，学生面对缺失或冲突输入。可参考冲突构造，评测条件不同。
7. [CorrKD · CVPR 2024](https://arxiv.org/abs/2404.16456) — 缺失模态情感分析。蒸馏样本关系、类别原型与解耦响应，可参考监督拆分。
8. [MUKDF](https://doi.org/10.1007/s40747-025-02135-w) — 随机缺失输入下的特征对比与表示对齐，侧重缺失鲁棒性。
9. [MMSLF · NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/aae27ae30e303bfc93e4251f3ab530ad-Abstract-Conference.html) — 多模态大模型生成上下文提示引导对齐，再迁移预测。教师带入额外知识。
10. [AMRD · arXiv 2026](https://arxiv.org/abs/2607.25289) — 语音情绪识别。按批次估计教师可靠性并迁移样本间相似结构。非对话三模态任务。
11. [Agree to Disagree · NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/91c77393975889bd08f301c9e13a44b7-Abstract.html) — 通用多教师蒸馏。根据梯度冲突动态分配权重，已有容忍分歧的设计。

[O2 逐句分析](../../results/o2_kd_extended/pure/README.md)显示教师分歧组的净纠正较多。三位教师同时充当基线，分组本身限制了原始准确率。一致且全对组没有上升空间。建议匹配原始正确票数、类别和难度后，对比不同教师对删音频或视觉的响应，检验这种差异能否预测学生收益。测试峰值分析仅供探索。本轮未确认完全相同的设计，不能据此主张首创。
