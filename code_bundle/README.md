# 代码按流程阅读

顺序：`01_features` → `02_modules` → `03_loss` → `04_evaluation`。
代码取自原实现；拆出的类方法用于阅读，完整训练仍使用仓库的`run.py`。每个文件标有来源，`SOURCES.json`记录源文件和打包文件哈希。

另已找回[IEMOCAP原生CSS特征实验](../results/native_css_history_20261209/README.md)，与下面的论文发布版特征分开记录。

## 1. 预提取、来源与格式

| 数据集／模态 | 实际来源 | 对应代码 |
|---|---|---|
| MELD文本 | MELD情绪标签微调的RoBERTa-large；历史＋当前话语。微调读取MASK，现有导出读取最后非padding token | `01_features/text/meld/` |
| IEMOCAP文本 | `testpeak_lr1e5_rerun`文本JSON；对应checkpoint快照记录test最佳第4轮、WF1=68.3635。历史＋当前话语，MASK表示 | `01_features/text/iemocap/` |
| MELD音频 | 现有代码使用`audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`，时间平均池化；原JSON缺少checkpoint生成manifest | `01_features/audio/extract_audio.py` |
| IEMOCAP音频 | 继承`Dataset/Data`音频JSON；本地提取代码为同一wav2vec2模型、时间平均池化；原JSON缺少checkpoint生成manifest | `01_features/audio/iemocap_extract.py` |
| 两数据集视觉 | 复用[CSS仓库](https://github.com/m1iz/CSS)发布的DenseFace特征，读取pickle字段8；不是本流程重新运行DenseFace | `01_features/visual/` |

IEMOCAP：7380条旧文本／音频保持不变，缺失53条用训练集拟合的CSS→旧特征空间Ridge映射补齐；随后全部视觉替换为CSS字段8。见`iemocap_fill53.py`、两个manifest和`iemocap_source_verified.json`。本次验证7380条旧文本／音频与NPZ逐条一致，当前NPZ继承一致；文本checkpoint回放每个split各1条，最大误差低于8e-5，未做全量编码器回放。

- MELD：`{split}_features/{text,audio,visual}_features.json`，键为`dia{Dialogue_ID}_utt{Utterance_ID}`，值为长度1024／1024／342的数组。
- IEMOCAP：`iemocap_textpeak_audio_cssv.npz`，键为`{dialogue}__t`、`__a`、`__v`，数组为`[话语数, 1024/1024/342]`。
- 数据读取：`01_features/meld_loader.py`、`iemocap_loader.py`。
- MELD视觉导出脚本是后续正确映射核对脚本；已核对的向量与旧JSON相同，源pickle的重复问题仍存在。

## 2. 模块

- `*_fg_ag.py`：FG、共享上下文与AG。
- `*_init.py`：投影、MCA、query pooling、分类器的原始构造。
- `*_forward.py`：实际特征处理、交互、融合和分类前向。
- `*_amm*.py`、`*_epirc.py`：AMM和低秩乘性交互。
- `*_residual.py`：后续十系数残差实验；原始Full不等于此版本。

实际组装入口：[MELD](../dataset_runners/meld.py)、[IEMOCAP](../dataset_runners/iemocap.py)。原始`full`包含EPIRC；`residual_no_pairwise`去EPIRC并安装十个残差系数。

## 3. Loss

`03_loss/meld.py`和`iemocap.py`保留原始loss类。
原始Full：IEMOCAP为batch级detached focal、带类别权重的PolyLoss，main/T/A/V权重0.45/0.33/0.11/0.11；MELD为sample级可微focal、主损失不加类别权重、辅助PolyLoss加类别权重，四项权重均为1。IEMOCAP的`log_vars`未加入优化器，不能视为实际学习了不确定性权重。

## 4. 评测

- `04_evaluation/{meld,iemocap}.py`：原评测前向与标签对齐。
- `metrics.py`：ACC、WF1、Macro-F1、各类F1。
- `checkpoint.py`：按test WF1保存最佳模型及预测的原实现；这是旧实验的test-peak协议。
