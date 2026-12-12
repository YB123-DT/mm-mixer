# O2 第一层单位置有向边干预

两个数据集均使用原始 Test 峰值检查点 0、1、42。探索性分析，未重训。检查点、数据、模型源文件和原始标签及预测均已核对。每轮每段对话仅在位置 j 关闭第一层 M 的一条边，测量位置 i ≥ j 的预测变化。验证历史输出不变、仅指定路由改变、可用性不变、移除干预后逐值复原。模型仍可沿原有路径传播历史信息。

[逐种子统计](lag.csv) 中 all 只要求源位置两个相关槽可用和目标话语有效。same、other 按两个位置的说话人标记分组。matched 对同一条边取距离 0、1、2、3 共同有效的目标句交集。4+ 按位置对计数，长对话权重更高。net_pp 为 100 × (删边后对转错数 − 错转对数) / 有效位置对数，正值表示保留边有益。margin 为真类 logit 减最高竞争类 logit，mean_margin_loss 为原值减干预值。

|数据集与边|距离|每种子有效数|净误伤 0 / 1 / 42|平均净误伤率（百分点）|至少两个种子共同误伤的目标句 / 误伤并集|
|---|---:|---:|---|---:|---:|
|IEMOCAP A→T|1|1592|1 / 5 / 6|0.251|0 / 15|
|IEMOCAP T→A|2|1561|4 / 6 / 3|0.278|1 / 26|
|MELD V→T|1|2090|3 / 3 / 2|0.128|1 / 9|

三行取 all，均为事后筛选。对应误伤集合按每个种子的 (边、距离、目标索引) 取原预测正确且删除后错误的记录。三种子交集均为空。MELD V→T 距离 1 限于 matched 后净误伤为 1 / 1 / 0。缺乏稳定的样本级证据来支持新增独立滞后模块。该干预只测已有路径的敏感性，不能排除新连接的潜在作用。

## 复核

biggpu 的 /data2/yb/multimodalERC/MM_Mixer_O2Lag_20261212 保存六份原始 npz。GPU 3，PID 445241 已结束。将 experiments/o2_scale_20261212 的 replay.py、lag_probe.py、lag_summary.py 放入独立工作目录，使用原始冻结归档。[运行哈希](lag_audit.json) 含六份结果摘要。npz 的 rows 列依次为 3×源槽+目标槽、目标句索引、距离、同说话人、标签、原预测、干预预测、margin 损失、最大绝对 logit 变化。槽位顺序为 T、A、V。

```bash
CUDA_VISIBLE_DEVICES=GPU-cab071a3-de66-5a82-35d8-9f8b5b731e7a /data2/yb/reproduction_envs/s0/bin/python -u lag_probe.py
/data2/yb/reproduction_envs/s0/bin/python lag_summary.py
```
