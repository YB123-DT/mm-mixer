# 阶段0核对记录（2026-12-10）

源码基准：033704964fc2219f6add41f1bc5d860c3ecc9a3c。仅核对并记录计划、配置与划分；当前未实现Dev训练入口，未改变模型，未启动新训练。

## 已核实的实现

- Run A明确用projection辅助头：H0经过各模态LayerNorm→Linear→GELU→Dropout后，进入任意L/M/D block前做辅助分类。辅助CE用physical_available，主干用dropped_available。
- 当前代码仍只支持test选轮；data支持dev显式ID只是读取接口，不是Dev checkpoint selection。
- 当前CLI默认first_l、class_weight=true、dropout=0.4、batch=8、scheduler=none，与Run A不同。新计划在fixed_protocol.json逐项明确所有参数，不依赖这些默认值。
- 现有auxiliary_entropy同时控制辅助头、CE与两处熵输入，不能直接表达A1/A2/A3。阶段1需要分别控制监督、Router熵及最终聚合熵。

## MELD官方划分

现有CSS field10为官方Train+Dev：1152对话、11098句；field12=None。官方标注在 `/data2/yb/OpenDataLab___MELD/raw/MELD/MELD.Raw/{train,dev,test}_sent_emo.csv`。

| split | 对话 | 句数 | CSS键映射 |
|---|---:|---:|---|
| train | 1038 | 9989 | 官方Dialogue_ID，0..1038除60 |
| dev | 114 | 1109 | 官方Dialogue_ID+1039 |
| test | 280 | 2610 | 官方Dialogue_ID+1153 |

对全部13708句按固定映射逐句核对：utterance ID及emotion label全部一致，Dev/Test原文全部一致。Train的dialogue556、utterance6在field9有1处原文异常，ID与标签仍匹配；只记录，不改既有特征。完整ID及CSV/特征哈希见splits/meld.json。

## IEMOCAP建议划分

只从原120个训练对话中留出12个完整对话。按SHA256(`mm-mixer-dev-2025:`+dialogue_id)排序取前12个；固定划分，与训练随机种子独立。保留原31个测试对话。此方案尚未启动训练。

| split | 对话 | 句数 |
|---|---:|---:|
| train | 108 | 5176 |
| dev | 12 | 634 |
| test | 31 | 1623 |

每个划分均自然包含全部6类，未按标签筛选。完整ID及计数见splits/iemocap.json。该划分是对话互斥的训练侧留出，不是说话人独立Dev。

## 比较边界

当前读取CSS的文本o[3]、音频o[7]、视觉o[8]；CSS官方dataloader同样使用o[3]，并未平均四份RoBERTa特征。新计划不重提取或改动这些特征。

恢复官方/训练侧Dev只确保下游划分互斥。现有CSS上游特征提取器是否曾使用Dev标签，尚未完成独立性审计，因此不能仅凭这份划分宣称全流程Dev从未被使用。

旧70.71/66.26使用旧训练集合及test选轮；新Dev协议需重训A4后再比较各消融，不能把变化归因到单一模型改动。
