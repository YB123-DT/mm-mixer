# 表 5 的六教师对照

[三种子均值和差值](summary.csv) · [逐类、选轮和模型哈希](records.json) · [脚本](../../experiments/o2_table5) · [原拟合权重](../o2_lomo_six/)

固定 O2 和学生种子 0、1、42，温度及 KL 系数均为 1。每个设置共用一个教师池，标准差只反映学生训练差异。实验没有重新搜索超参数。差值用未舍入 WF1 计算，正数表示拟合权重更高。

- teacher 表示六位教师的概率各占 1/6，合并后 TAV、TV、TA、AV 权重为 1/2、1/6、1/6、1/6。
- view 表示四个视角各占 1/4，三位 TAV 平分 1/4。两组均先用原权重复算训练目标，逐句核对与旧六教师缓存完全一致。
- six 表示六个 TAV 教师等权。两个英文库各复用 0、1、42、43、44 并补训 45。M3ED④ [复用已有结果](../o2_view_transfer/f4_view_seeds.csv)，取 val 下的 six，教师为 0、1、42、2、3、4。改变视角时也改变了部分教师种子。
- IEMOCAP Session 5、MELD-B（Train + Dev）沿用原来的测试 WF1 选轮，结果可能偏高。M3ED④ 使用官方 Dev 选轮，报告对应 Test。每组训练结束重载验证。未使用额外人工投票。

biggpu 的 /data2/yb/multimodalERC/O2_Table5_20261216。宿主机 3、5 以 UUID 绑定。复用同级归档和 O2_ThreeViews_20261215/env.sh。在独立目录运行 bash start.sh、bash six.sh、python3 report.py。服务器保存环境、源码校验和、逐次参数、缓存与进程日志。tmux 会话 table5_eq、table5_six、table5_sixfix。首轮 IEMOCAP 训练成功后读取元数据时路径类型错误，修复后重新核验检查点并读取已生成的缓存。原始日志见 first_attempt。未重复训练。
