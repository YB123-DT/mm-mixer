# CSS / SDT核对

- CSS官方版本：`8f98859747446d5a4cde542d49d043037e1f1deb`。
- [CSS dataloader](https://github.com/m1iz/CSS/blob/8f98859747446d5a4cde542d49d043037e1f1deb/dataloader.py)：IEMOCAP和MELD都只返回`videoText=o[3]`；`o[4:7]`未平均。训练和模型前向也没有补做四份平均。当前loader与之相同。
- CPU抽样：官方loader的IEMOCAP `Ses02F_script01_3`和MELD对话`0`与`o[3]`逐元素一致，与四份平均不一致。
- [CSS loss分支](https://github.com/m1iz/CSS/blob/8f98859747446d5a4cde542d49d043037e1f1deb/train_MELD.py)：MELD为无权重`MaskedNLLLoss()`；IEMOCAP传入固定逆频率权重。
- [SDT loss分支](https://github.com/butterfliesss/SDT/blob/60af9218231843939da4ddd82fd5e201adeec63a/train.py)：相同行为。两个仓库的`--class-weight`虽然默认True，实际分支并不依此开关决定权重。
- 本项目新版默认对两个数据集主／辅助CE都使用实际训练集计算的类别权重。这是当前配置选择，不是CSS的MELD原始设置。
