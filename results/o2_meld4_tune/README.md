# MELD 四教师调参

|配置|Dev WF1|Test 0|Test 1|Test 42|Test WF1|Test ACC|
|---|---:|---:|---:|---:|---:|---:|
|original|66.42 ± 0.34|65.73|66.53|65.75|66.01 ± 0.46|66.37 ± 0.45|
|tuned|66.46 ± 0.21|65.45|66.18|65.50|65.71 ± 0.41|66.12 ± 0.33|

原配置学习率 6.25e-5，dropout 0.4。筛选配置学习率 8e-5，dropout 0.3。两者均为 λ=1、T=1。种子 0 的验证增益未在另外两个种子复现，三个种子的测试 WF1 均下降。

## 训练和评估

- 复用只在 MELD 官方 Train 上训练的四个 O2 教师，各取种子 42，按官方 Dev WF1 选轮。四视角按 TAV、TV、TA、AV 的顺序使用 [MELD-B 权重](../o2_lomo_students/weights.json)，约 97.02%、0%、2.13%、0.85%。对每个教师的 logits 先除以温度 T，再做 softmax 和加权平均。学生损失为 (1−λ) CE + λ T² KL，学生和教师使用相同的温度，alpha 字段表示 λ。
- 学生只训练 Train 9,989 句，Dev 1,109 句选轮和筛参数，锁定配置后评估 Test 2,610 句。Dev 还参与教师选轮和 Brier 权重拟合。该项目此前已探索过测试集。旧训练器中 test_ids 和 best_test.pt 指向本次的 Dev，最终测试集指标只在 test.json 的 test_ 字段中。此前 66.35 来自合并 Train 与 Dev、按测试集选轮的不同流程。
- 第一轮用种子 0，以原始 6.25e-5 和 0.4 为对照，网格为学习率 2e-5、4e-5、8e-5、1e-4 与 dropout 0.3、0.4、0.5。第二轮仍用种子 0，固定首轮最高 Dev WF1 的组合，扫描 λ 和 T。两轮共享一个配置。每次 50 轮，按各自 Dev 最高 WF1 选轮。
- [第一轮](grid.json) · [第二轮](kd.json) · [三种子 Dev](confirm.json) · [锁定后测试](test.json) · [脚本](../../experiments/o2_meld4_tune)
- biggpu，GPU 3、5 按 UUID 绑定。工作目录 /data2/yb/multimodalERC/O2_MELD4Tune_20261216。tmux meld4data16、meld4grid16，grid.log 记录设备、命令与 PID。基于 b27f8aa 和服务器的 O2_KDHigh_20261213、O2_LOMOStudents_20261216、O2_ThreeViews_20261215。复现时在同级空目录复制本组脚本执行 bash run.sh。配置、源文件哈希、环境、权重和逐轮日志保留在服务器。
