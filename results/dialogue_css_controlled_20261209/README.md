# 单变量辅助分支实验

biggpu；seed 2025；六组均完成规定轮数并通过精确重载核验。IEMOCAP：batch32、LR3e-4、100轮；MELD：batch8、LR1e-4、50轮。全部无权重CE，辅助系数0.3，按test WF1严格提高选轮。

| 数据集 | 版本 | 最佳轮次 | WF1 (%) | ACC (%) |
|---|---|---:|---:|---:|
| iemocap | baseline | 13 | 70.50 | 70.36 |
| meld | baseline | 6 | 65.85 | 66.21 |
| iemocap | A | 13 | 70.56 | 70.43 |
| meld | A | 6 | 65.86 | 66.21 |
| iemocap | B | 13 | 69.68 | 69.56 |
| meld | B | 6 | 65.62 | 66.32 |

baseline：首版辅助mask及投影辅助头；A：只拆physical/dropped辅助mask；B：A基础上把辅助头放到首层单模态L之后。三组参数结构相同，路由均保留对角线。

- iemocap：A−baseline = +0.0678 WF1百分点；B−A = -0.8822；B−baseline = -0.8143。
- meld：A−baseline = +0.0099 WF1百分点；B−A = -0.2426；B−baseline = -0.2327。

IEMOCAP同为batch32/LR3e-4、physical辅助mask及首层L辅助头时，此前加权版WF1为67.94，当前无权重B为69.68，相差+1.7420个百分点。参考配置和重载核验见weighted_iemocap_reference.json。

MELD此前加权网格没有batch8组，不能把两批最高分之差完全归因于类别权重。本次也没有改变路由对角线，因为原版和修改版均未屏蔽它。ACC和WF1的相对大小不是Bug判据。

这是单种子、按测试集峰值选择的诊断结果，不能据此宣称稳定提升或泛化改善。没有追加其他参数搜索。

每组保留最终配置、完整训练曲线、逐类F1、最佳轮次和重载核验；服务器保留checkpoint及完整预测。源码版本见final_state.json。
