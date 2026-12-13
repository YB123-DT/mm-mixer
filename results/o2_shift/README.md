# O2 同说话人情绪转折诊断

在 1a7d10e 上复用 dialogue_css_block_order_20261211 的三个测试集峰值预测和 dialogue_synib_history_20261211 的 all_test 行。选轮有测试集偏差，仅用于探索。没有训练、重新选轮或将标签输入模型。

运行 `python evaluate.py` 可从仓库重算。原环境使用 `python evaluate.py --verify-css` 核对原始可信 pickle 哈希、测试顺序、标签和同对话 qmask，已通过。版本为 Python 3.13.11。MELD 说话人按对话内槽位识别。

全量 WF1 和 ACC 包含首次发言。其余指标只纳入有同一说话人前次发言的句子。标签改变记为 shift，未改变记为 stay。HER 为所有 shift 中预测等于该说话人前次真实标签的百分比。matched_null_her 为在 shift 内固定当前真类、随机打乱前次标签后的精确期望，保留逐类混淆，未控制说话人和对话难度。mean 行按种子直接平均，含计数。

IEMOCAP 的 HER 比随机配对高 16.31 个百分点，MELD 高 3.20 个百分点。不能由此归因给历史注意力。PFR/NFR 需要匹配的独立单句三模态参考。

## CDCP 对照

运行 `python compare_cdcp.py ../../../CDCP` 读取本地复现的七份已去 padding 预测，核对特征哈希与全量测试标签顺序。cdcp.csv 记录预测文件 SHA256。因果峰值和 O2 测试峰值同为探索性选轮。CDCP 每数据集单种子，O2 三种子。因果与非因果的固定末轮另列，原非因果重训峰值缺少预测。作者公开的 MELD 权重独立列示。

同一说话人发生情绪转折时，因果 CDCP 峰值和三个 O2 峰值均预测错误的样本在 IEMOCAP 为 108/410，MELD 为 337/1003。其中四次都预测为上一次情绪的分别为 75 和 121 条。共享特征、类别混淆和上下文建模均可能影响该现象。

## 因果 CSS 和 SDT

在 81c5dec 的 O2/CDCP 诊断上补充 biggpu 的历史单种子记录。两种模型的训练配置和未来注意力掩码均已核对，因果性限定在下游。CSS 使用原始归档预测，SDT 对已保存的 last_gate 输出重放对应 model.pt 的 all_output_layer。未重训。四组均核对输入 pickle 的 SHA256、逐句标签、原记录 ACC 和 WF1。历史峰值只用于探索。css_sdt.csv 含种子、轮次、归档文件摘要和环境版本。仅上传汇总。

在本目录执行以下命令。中间文件只包含本次私有评测数据和运行元数据。

```bash
tmp=$(mktemp -d)
ssh biggpu 'cd /data2/yb/paper/tsne_baselines_20260728 && CUDA_VISIBLE_DEVICES="" /data2/yb/reproduction_envs/s0/bin/python -' < export_causal.py > "$tmp/replays.json"
python compare_causal.py "$tmp/replays.json" ../../../CDCP
```

overlap.csv 统计 CSS、SDT、因果 CDCP 峰值各一次和 O2 三种子共六次预测的交集。IEMOCAP 共错 93 条，其中 61 条均预测为上一情绪，11 条为 Neutral。MELD 共错 322 条，其中 110 条均预测为上一情绪，78 条为 Neutral。相同特征和相同测试集可能带来共同偏差。
