# CSS作者原版MELD：推理输入删除

使用作者公开的MELD checkpoint：seed10068、第81轮，原始双向CSS。完整输入复现WF1 67.3467、ACC 68.3142，混淆矩阵与checkpoint内保存记录逐元素相同。该权重不是此前WF1 66.28的因果复现版；后者seed10073/epoch87的目录当前为空。

固定同一模型权重，不重新训练。未保留模态的原始特征在整段对话置零，读取最终融合分类头out[3]，不使用单模态辅助头。所有组合都保留完整2610条测试话语；仅视觉时原本缺失视觉的258句也纳入分母。

| 推理保留输入 | WF1 (%) | ACC (%) | ΔWF1 vs TAV (百分点) |
|---|---:|---:|---:|
| TAV | 67.35 | 68.31 | +0.00 |
| TA | 67.33 | 68.31 | -0.02 |
| TV | 66.68 | 67.89 | -0.67 |
| AV | 19.70 | 23.26 | -47.64 |
| T | 66.62 | 67.85 | -0.73 |
| A | 17.94 | 21.30 | -49.41 |
| V | 29.23 | 30.80 | -38.12 |

CSS原版在MELD中会把文本投影注入音频和视觉分支，并始终保留所有隐藏分支。这里删除的是原始输入，不是删除隐藏分支；例如仅T时，A/V隐藏分支仍可接收文本信息。没有修改此原始设计或增加MM-Mixer式缺失mask。

当前Run A也采用同一CSS feature pickle，SHA256一致；两者推理输入删除的原始输入口径相同，但CSS作者权重使用双向对话上下文，Run A为因果版本，不能把这张表直接当作同协议模型优劣比较。

## 权重和运行来源

- 官方仓库README链接的作者权重目录：https://drive.google.com/drive/folders/1tn7aR3sUIgSQ3zf7pMIMbcP2PGl3ErXm。MELD文件ID：`1lSRZb2mLOzjugJExvcOxd7_bKB10LbGz`。
- 作者checkpoint配置：hidden_dim1024、n_head8、dropout0.5、rank16、order4、temp4、batch32；参数量53,398,634。
- 服务器biggpu，物理GPU7；remote root：`/data2/yb/multimodalERC/MM_Mixer_CSS_InputRemoval_20261209`；tmux：`css_author_inputs_20261209`。
- 官方`model.py`和`dataloader.py`冻结到remote source目录；源码、权重与feature哈希均保留在meld.json。
- 检查通过：strict load、TAV重复预测一致、TAV混淆矩阵匹配checkpoint、前后参数/buffer哈希一致、七组合样本数均2610、feature哈希与Run A一致。
- 逐类F1和混淆矩阵见meld.json；命令、环境、PID、退出状态见status.json。权重和原始特征未加入Git。
