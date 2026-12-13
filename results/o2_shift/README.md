# O2 同说话人情绪转折诊断

在 1a7d10e 上复用 dialogue_css_block_order_20261211 的三个测试集峰值预测和 dialogue_synib_history_20261211 的 all_test 行。选轮有测试集偏差，仅用于探索。没有训练、重新选轮或将标签输入模型。

运行 `python evaluate.py` 可从仓库重算。原环境使用 `python evaluate.py --verify-css` 核对原始可信 pickle 哈希、测试顺序、标签和同对话 qmask，已通过。版本为 Python 3.13.11。MELD 说话人按对话内槽位识别。

全量 WF1 和 ACC 包含首次发言。其余指标只纳入有同一说话人前次发言的句子。标签改变记为 shift，未改变记为 stay。HER 为所有 shift 中预测等于该说话人前次真实标签的百分比。matched_null_her 为在 shift 内固定当前真类、随机打乱前次标签后的精确期望，保留逐类混淆，未控制说话人和对话难度。mean 行按种子直接平均，含计数。

IEMOCAP 的 HER 比随机配对高 16.31 个百分点，MELD 高 3.20 个百分点。不能由此归因给历史注意力。PFR/NFR 需要匹配的独立单句三模态参考。
