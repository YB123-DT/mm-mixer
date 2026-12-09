# 找回的CSS特征实验

| 数据集 | 实验 | 特征 | Seed | WF1 | ACC |
|---|---|---|---:|---:|---:|
| IEMOCAP | P3_CSS_FULL_TAV_CAUSAL_HISTORY_QUERY | 全CSS T/A/V，1024/1582/342 | 2025 | 68.5602 | 68.4535 |
| IEMOCAP | HO_WO_TAV_CSSAV | 自有文本＋CSS音视频，1024/1582/342 | 2025 | 71.1938 | 71.3494 |

第一组包含三模态因果历史query pooling；第二组不是全CSS文本。
两组均为旧test-peak诊断，保存记录显示严格重载一致；本次仅找回manifest和metrics，没有重新评测checkpoint。
服务器路径、原始manifest、指标与文件哈希见`summary.json`。
此前“没有找到完整CSS实验”的判断不完整：IEMOCAP已找到；MELD对应的MM-Mixer全CSS训练结果仍未定位，不能据此断言从未运行。
