# O2 模型图与代码

[精简模型](model.py) · [实验用完整模型](https://github.com/YB123-DT/mm-mixer/blob/d4c2d7314da329a0ea53e988c7dada116fca7195/dialogue_mixer/model.py) · [教师概率缓存与学生训练](../o2_seedkd/kd.py) · [温度与权重入口](../o2_seedkd/grid.py)

## 前向路径

```mermaid
flowchart LR
    T["Text · 1024"] --> PT["Projection T"]
    A["Audio · 1582 / 300"] --> PA["Projection A"]
    V["Vision · 342"] --> PV["Projection V"]
    PT --> H["Mask & Stack<br/>B × L × 3 × 256"]
    PA --> H
    PV --> H
    H --> M
    subgraph block["O2 Block × 2 · independent parameters"]
      M["M · Signed Mixing"] --> L["L · Speaker Attention"] --> D["D · FFN"]
    end
    S["Speaker IDs + causal mask"] -.-> L
    D --> F["Concat T, A, V<br/>768"] --> C["Linear<br/>6 / 7 classes"]
```

输入为 CSS 预提取特征。斜线两侧依次为 IEMOCAP、MELD。三个投影各自执行 LayerNorm、Linear、GELU、Dropout。根据原始特征确定可用性，投影后及每条残差更新后屏蔽缺失位置。两层均按 M → L → D 更新，三轴各自使用 Pre-LN 和残差连接。

- **M** 每句话先做共享的 256 维 Value 投影，再用一个可正可负的 3 × 3 矩阵混合三个槽位。每层各有一张矩阵，跨通道共享，无 Softmax。缺失槽位对应行列置零。
- **L** 每个槽位沿对话轴做 8 头注意力。共享 QKV，按说话人拆分两路，同人允许当前句及过去，异人只允许过去。距离衰减按槽位、关系、头分别学习。两路各有输出投影，标量门控融合。没有有效异人历史时只用同人分支。
- **D** 共享 FFN，256 → 1024 → 256，中间为 GELU 和 Dropout。输出保留三个槽位，每句话单独拼接分类。

## 仅训练时使用的蒸馏路径

```mermaid
flowchart LR
    X["Training dialogues"] --> T["Frozen O2 teachers<br/>seeds 0, 1, 42"]
    X --> S["One trainable O2 student"]
    T --> P["Softmax per teacher"] --> Q["Mean probabilities q<br/>cached offline"]
    S --> R["Student distribution p"]
    Q --> K["KL(q ∥ p)"]
    R --> K
```

教师先各自用真实标签训练。学生从头训练，T=1、λ=1 时只用有效话语上的 KL，梯度仅更新学生。通用训练脚本的默认权重为 0.3，复现此图须选择 T1_A1。推理只保留一个学生。

## 核验范围

精简代码提供模型和损失，原训练入口及数据加载保持原样。用两份 T1_A1 seed 0 学生检查点严格加载，CPU 全测试集核验如下。

| 数据集 | 有效话语 | 参数量 | 最大 logit 绝对误差 |
|---|---:|---:|---:|
| IEMOCAP | 1623 | 2,608,258 | 0 |
| MELD | 2610 | 2,278,271 | 0 |

在各自 KD 实验目录中，使用原始 code、base、kd.py 和 T1_A1 运行 `PYTHONPATH=code:. python /path/to/verify.py meld` 或改为 `iemocap`。另核验最后一批的训练模式前向及模拟软目标反向。未使用精简文件重新训练。实验使用测试集峰值选轮，以上仅验证实现一致性。
