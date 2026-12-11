# 当前记录的 MELD 基准

用户于2026-12-11指定先记录本组，用于后续学习率实验对照。模型：F1-linear，三模态Concat+Linear，无S槽、无类别权重。

| Seed | WF1 (%) | 最佳epoch |
|---:|---:|---:|
| 0 | 65.89 | 3 |
| 1 | 66.09 | 11 |
| 42 | 66.28 | 4 |

WF1 mean±sample SD：**66.09±0.20**；ACC mean：**67.01%**。

配置：基础LR=1e-4；dropout=0.4；modality_dropout=0；batch size=32段对话；D=256；2层；8头；attention_dropout=0.1；AdamW weight_decay=1e-4；50epochs；Cosine调度。原CSS特征，MELD继续合并Train+Dev；无Audio Z-score、Aux/Entropy、R-Drop、Input Dropout或说话人Embedding。

沿用strict peak Test WF1选轮，首次并列保留。记录不因某个新单种子更高就自动替换。

来源：[完整结果](./dialogue_css_regularization_synergy_20261211/ANALYSIS.md)、[配置](./dialogue_css_regularization_synergy_20261211/runs/meld_D40_LR1_seed0/config.json)、[独立审计](./dialogue_css_regularization_synergy_20261211/final_audit.json)。模型源码commit：47fa4ce91e6637684c36c188bbdbecf3d00ae1e3。
