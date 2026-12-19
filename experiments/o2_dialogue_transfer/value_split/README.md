# O2 当前与历史 Value 干预

固定 CE 检查点，两层均只改变 L 轴注意力的 Value 来源。第一字母为当前句对角线，第二字母为严格历史。H 为本层 M 前，Z 为 M 后，D 为保留 M 自身对角更新、关闭跨模态项。D 与通道 FFN 无关。Q、K、残差和门控输入主干仍用 Z，门控随新消息重新计算。第二层可继承第一层的改动。当前消息取注意力对角线乘两种 V 之差，加到同说话人输出投影之前。异说话人对角线为零。全程保留缺失掩码和原预提取特征。

biggpu 的 O2_CtxLearn1219，使用上级 records.py 及冻结模型，上传 audit.py 为 value_split.py。执行 CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/code:$PWD" OPENBLAS_NUM_THREADS=1 /data2/yb/reproduction_envs/s0/bin/python -u value_split.py >scores.csv。本地 python check.py 核验全部 HH 和 ZZ 对应历史端点，并输出两种基准下的配对主效应。测试选峰检查点的探索性推理，未重训。IEMOCAP Session 5 共 1623 句，MELD test 共 2610 句。

|平均 WF1|HH|ZH|HZ|ZZ|DD|ZD|DZ|
|---|---:|---:|---:|---:|---:|---:|---:|
|IEMOCAP|70.088|70.488|71.649|71.837|70.719|70.591|71.784|
|MELD|65.910|66.063|66.363|66.355|66.092|66.090|66.294|

以 D 为参照，历史主效应为 ((DZ−DD)+(ZZ−ZD))/2，当前主效应为 ((ZD−DD)+(ZZ−DZ))/2。IEMOCAP 分别为 +1.155、−0.037，MELD 为 +0.234、+0.029。六个配对均有 DZ > ZD。结论限于冻结 O2 对不同消息的依赖，不能推断去掉当前句融合会提高重训成绩。
