# 类别×模态固定checkpoint输入干预

F1-linear/T3a，IEMOCAP/MELD，seeds0/1/42，七种非空输入TAV/TA/TV/AV/T/A/V，共84条件。MELD已有24条件按原结果文件SHA引用，没有重新forward；新计算IEMOCAP42与MELD18，共60条件。保持原始best_test checkpoint，不训练或重新选epoch。

输入删除作用于整段对话，raw vector置零；显式physical mask同步置false，M行列、hidden和concat块置零有运行断言。它描述固定全模态模型的输入删除敏感性，不等于独立单模态训练成绩，不作为训练因果、梯度干扰或互补机制的证明。

## 每个种子的总体分数

| 数据集 | 模型 | seed | 输入 | 来源 | WF1 (%) | ACC (%) | Macro F1 (%) |
|---|---|---:|---|---|---:|---:|---:|
| iemocap | F1_linear | 0 | tav | fresh | 71.2798 | 71.2877 | 69.5984 |
| iemocap | F1_linear | 0 | ta | fresh | 68.2574 | 68.3303 | 66.4996 |
| iemocap | F1_linear | 0 | tv | fresh | 66.2716 | 66.5434 | 64.5092 |
| iemocap | F1_linear | 0 | av | fresh | 48.7590 | 50.0924 | 48.5119 |
| iemocap | F1_linear | 0 | t | fresh | 64.4980 | 64.8182 | 62.3806 |
| iemocap | F1_linear | 0 | a | fresh | 39.4079 | 43.6229 | 37.8337 |
| iemocap | F1_linear | 0 | v | fresh | 21.4222 | 32.5940 | 20.6407 |
| meld | F1_linear | 0 | tav | reused | 65.7749 | 66.2835 | 50.4040 |
| meld | F1_linear | 0 | ta | reused | 65.8256 | 66.6284 | 50.0494 |
| meld | F1_linear | 0 | tv | reused | 65.4111 | 65.6705 | 51.2920 |
| meld | F1_linear | 0 | av | fresh | 34.6193 | 49.2720 | 12.5747 |
| meld | F1_linear | 0 | t | reused | 64.6387 | 64.7893 | 49.5693 |
| meld | F1_linear | 0 | a | fresh | 34.9248 | 49.1571 | 12.7869 |
| meld | F1_linear | 0 | v | fresh | 33.1141 | 44.5977 | 12.1308 |
| iemocap | F1_linear | 1 | tav | fresh | 72.1136 | 72.0271 | 70.3934 |
| iemocap | F1_linear | 1 | ta | fresh | 70.5768 | 70.5484 | 68.7888 |
| iemocap | F1_linear | 1 | tv | fresh | 64.5418 | 65.5576 | 61.5514 |
| iemocap | F1_linear | 1 | av | fresh | 53.1146 | 53.0499 | 52.8184 |
| iemocap | F1_linear | 1 | t | fresh | 64.0461 | 64.8182 | 61.2903 |
| iemocap | F1_linear | 1 | a | fresh | 41.8560 | 43.2532 | 40.0766 |
| iemocap | F1_linear | 1 | v | fresh | 27.1773 | 34.7505 | 22.2176 |
| meld | F1_linear | 1 | tav | reused | 65.8916 | 65.9387 | 50.1085 |
| meld | F1_linear | 1 | ta | reused | 65.5497 | 65.7471 | 49.5406 |
| meld | F1_linear | 1 | tv | reused | 65.2164 | 65.2490 | 49.6552 |
| meld | F1_linear | 1 | av | fresh | 35.9838 | 49.4636 | 13.8057 |
| meld | F1_linear | 1 | t | reused | 64.9206 | 65.0192 | 49.2813 |
| meld | F1_linear | 1 | a | fresh | 35.9912 | 47.8927 | 14.0456 |
| meld | F1_linear | 1 | v | fresh | 31.7470 | 47.8544 | 9.8928 |
| iemocap | F1_linear | 42 | tav | fresh | 71.6477 | 71.4726 | 69.9469 |
| iemocap | F1_linear | 42 | ta | fresh | 68.8464 | 68.8232 | 67.5480 |
| iemocap | F1_linear | 42 | tv | fresh | 63.6603 | 64.3869 | 60.7391 |
| iemocap | F1_linear | 42 | av | fresh | 55.8406 | 55.2680 | 55.2787 |
| iemocap | F1_linear | 42 | t | fresh | 63.5601 | 63.6476 | 61.3270 |
| iemocap | F1_linear | 42 | a | fresh | 44.4506 | 46.5804 | 42.8828 |
| iemocap | F1_linear | 42 | v | fresh | 27.0345 | 32.2243 | 23.1565 |
| meld | F1_linear | 42 | tav | reused | 65.6473 | 66.5517 | 48.6516 |
| meld | F1_linear | 42 | ta | reused | 65.2764 | 66.2452 | 49.2440 |
| meld | F1_linear | 42 | tv | reused | 65.5698 | 65.7471 | 49.4952 |
| meld | F1_linear | 42 | av | fresh | 36.4674 | 49.0038 | 14.3583 |
| meld | F1_linear | 42 | t | reused | 64.7900 | 64.9425 | 49.9917 |
| meld | F1_linear | 42 | a | fresh | 31.2766 | 48.1226 | 9.2848 |
| meld | F1_linear | 42 | v | fresh | 21.4826 | 24.1379 | 11.9869 |
| iemocap | T3a | 0 | tav | fresh | 70.6029 | 70.3635 | 69.3014 |
| iemocap | T3a | 0 | ta | fresh | 68.8398 | 68.7616 | 67.2548 |
| iemocap | T3a | 0 | tv | fresh | 65.1785 | 64.8799 | 63.6724 |
| iemocap | T3a | 0 | av | fresh | 48.8520 | 50.1540 | 49.2880 |
| iemocap | T3a | 0 | t | fresh | 63.6578 | 63.8940 | 61.6775 |
| iemocap | T3a | 0 | a | fresh | 40.0179 | 43.8694 | 38.4500 |
| iemocap | T3a | 0 | v | fresh | 16.9902 | 28.2193 | 16.7117 |
| meld | T3a | 0 | tav | reused | 65.9182 | 66.2835 | 51.3903 |
| meld | T3a | 0 | ta | reused | 65.7158 | 66.2069 | 50.2077 |
| meld | T3a | 0 | tv | reused | 65.0604 | 65.3257 | 50.2272 |
| meld | T3a | 0 | av | fresh | 35.2995 | 49.3870 | 13.1786 |
| meld | T3a | 0 | t | reused | 64.7609 | 64.7893 | 49.8492 |
| meld | T3a | 0 | a | fresh | 35.5724 | 48.9655 | 13.4430 |
| meld | T3a | 0 | v | fresh | 32.3917 | 44.8659 | 11.2444 |
| iemocap | T3a | 1 | tav | fresh | 71.9930 | 71.9655 | 70.6710 |
| iemocap | T3a | 1 | ta | fresh | 68.7230 | 68.8232 | 67.2693 |
| iemocap | T3a | 1 | tv | fresh | 64.2819 | 64.7566 | 61.5080 |
| iemocap | T3a | 1 | av | fresh | 52.8154 | 53.7277 | 52.2660 |
| iemocap | T3a | 1 | t | fresh | 63.4460 | 63.5860 | 61.4841 |
| iemocap | T3a | 1 | a | fresh | 43.8478 | 45.3481 | 42.5639 |
| iemocap | T3a | 1 | v | fresh | 28.4514 | 35.7363 | 23.0097 |
| meld | T3a | 1 | tav | reused | 65.8256 | 66.3218 | 50.6460 |
| meld | T3a | 1 | ta | reused | 65.5652 | 66.1686 | 50.1409 |
| meld | T3a | 1 | tv | reused | 65.2231 | 65.9004 | 50.0683 |
| meld | T3a | 1 | av | fresh | 36.4038 | 49.5402 | 14.4170 |
| meld | T3a | 1 | t | reused | 64.8062 | 65.4789 | 49.3135 |
| meld | T3a | 1 | a | fresh | 36.3943 | 49.1571 | 14.4794 |
| meld | T3a | 1 | v | fresh | 33.7214 | 47.7778 | 12.3950 |
| iemocap | T3a | 42 | tav | fresh | 70.9439 | 71.2261 | 69.1640 |
| iemocap | T3a | 42 | ta | fresh | 68.7526 | 69.0080 | 66.9453 |
| iemocap | T3a | 42 | tv | fresh | 63.8527 | 65.2495 | 60.7356 |
| iemocap | T3a | 42 | av | fresh | 55.9954 | 55.8226 | 55.7513 |
| iemocap | T3a | 42 | t | fresh | 62.9516 | 63.4627 | 60.3063 |
| iemocap | T3a | 42 | a | fresh | 44.1422 | 46.0259 | 42.8210 |
| iemocap | T3a | 42 | v | fresh | 29.2380 | 34.6888 | 24.4526 |
| meld | T3a | 42 | tav | reused | 65.3757 | 65.5556 | 50.5037 |
| meld | T3a | 42 | ta | reused | 65.2771 | 65.7088 | 50.0062 |
| meld | T3a | 42 | tv | reused | 64.9647 | 64.9808 | 50.6596 |
| meld | T3a | 42 | av | fresh | 36.6623 | 48.7356 | 14.4008 |
| meld | T3a | 42 | t | reused | 64.2602 | 63.8314 | 49.7404 |
| meld | T3a | 42 | a | fresh | 33.3622 | 48.7739 | 11.2988 |
| meld | T3a | 42 | v | fresh | 27.9936 | 33.1418 | 12.8206 |

## 每类的模态加入边际效应

summary.json包含每个checkpoint的10组配对：9种单模态加入，另有TAV−T作为A/V联合加入（joint）。同一真实类别内，corrected=删模态时错误→加入后正确，harmed=原正确→加入后错误，net_correct=corrected−harmed。完整utterance indices与同一job内utterances列表对齐；不按平均分掩盖类级取舍。

overall_metrics.csv为84个总体条件；per_class_metrics.csv给全部6/7类precision/recall/F1/support、预测计数和TP/FP/FN；class_marginal_effects.csv给每类P/R/F1变化及corrected/harmed/net。混淆矩阵和逐句预测保存在runs；summary同时保留未四舍五入配对值、三种子均值与样本SD(ddof1)。

## TAV−T：A/V联合加入的类级取舍

| 数据集 | 模型 | seed | 真实类别 | corrected | harmed | net_correct | ΔP (pp) | ΔR (pp) | ΔF1 (pp) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| iemocap | F1_linear | 0 | happiness | 35 | 4 | 31 | +6.2868 | +21.5278 | +14.1359 |
| iemocap | F1_linear | 0 | sadness | 31 | 8 | 23 | +4.9117 | +9.3878 | +6.9050 |
| iemocap | F1_linear | 0 | neutral | 34 | 18 | 16 | +9.7515 | +4.1667 | +7.1874 |
| iemocap | F1_linear | 0 | anger | 5 | 12 | -7 | +9.9251 | -4.1176 | +3.5278 |
| iemocap | F1_linear | 0 | excited | 38 | 30 | 8 | +10.2032 | +2.6756 | +5.8626 |
| iemocap | F1_linear | 0 | frustration | 53 | 19 | 34 | +1.8157 | +8.9239 | +5.6878 |
| meld | F1_linear | 0 | neutral | 49 | 11 | 38 | -1.5207 | +3.0255 | +0.6535 |
| meld | F1_linear | 0 | surprise | 1 | 26 | -25 | +7.8277 | -8.8968 | +0.0893 |
| meld | F1_linear | 0 | fear | 2 | 2 | 0 | -1.4215 | +0.0000 | -0.9076 |
| meld | F1_linear | 0 | sadness | 8 | 8 | 0 | +5.9852 | +0.0000 | +1.8988 |
| meld | F1_linear | 0 | joy | 4 | 18 | -14 | +4.8452 | -3.4826 | +0.3335 |
| meld | F1_linear | 0 | disgust | 0 | 9 | -9 | +9.5321 | -13.2353 | -1.2033 |
| meld | F1_linear | 0 | anger | 50 | 1 | 49 | -4.6429 | +14.2029 | +4.9786 |
| iemocap | F1_linear | 1 | happiness | 43 | 3 | 40 | +6.0747 | +27.7778 | +19.8813 |
| iemocap | F1_linear | 1 | sadness | 27 | 17 | 10 | +10.7906 | +4.0816 | +7.1588 |
| iemocap | F1_linear | 1 | neutral | 36 | 18 | 18 | +10.2694 | +4.6875 | +7.6923 |
| iemocap | F1_linear | 1 | anger | 18 | 15 | 3 | +10.3782 | +1.7647 | +6.5502 |
| iemocap | F1_linear | 1 | excited | 35 | 26 | 9 | +12.5726 | +3.0100 | +8.1891 |
| iemocap | F1_linear | 1 | frustration | 67 | 30 | 37 | -0.1405 | +9.7113 | +5.1467 |
| meld | F1_linear | 1 | neutral | 24 | 37 | -13 | +1.2271 | -1.0350 | +0.0932 |
| meld | F1_linear | 1 | surprise | 6 | 6 | 0 | +3.4752 | +0.0000 | +1.8279 |
| meld | F1_linear | 1 | fear | 1 | 0 | 1 | +2.1277 | +2.0000 | +2.0619 |
| meld | F1_linear | 1 | sadness | 6 | 8 | -2 | +7.9502 | -0.9615 | +2.3441 |
| meld | F1_linear | 1 | joy | 6 | 6 | 0 | +2.3399 | +0.0000 | +1.0762 |
| meld | F1_linear | 1 | disgust | 0 | 8 | -8 | +2.6426 | -11.7647 | -5.1867 |
| meld | F1_linear | 1 | anger | 47 | 1 | 46 | -3.1488 | +13.3333 | +3.5739 |
| iemocap | F1_linear | 42 | happiness | 32 | 6 | 26 | +10.3393 | +18.0556 | +14.2538 |
| iemocap | F1_linear | 42 | sadness | 43 | 8 | 35 | +5.6189 | +14.2857 | +10.9170 |
| iemocap | F1_linear | 42 | neutral | 33 | 24 | 9 | +12.0630 | +2.3438 | +7.4196 |
| iemocap | F1_linear | 42 | anger | 20 | 6 | 14 | -1.4582 | +8.2353 | +3.1227 |
| iemocap | F1_linear | 42 | excited | 58 | 22 | 36 | +14.2596 | +12.0401 | +13.1641 |
| iemocap | F1_linear | 42 | frustration | 47 | 40 | 7 | +3.7765 | +1.8373 | +2.8425 |
| meld | F1_linear | 42 | neutral | 40 | 10 | 30 | -0.8495 | +2.3885 | +0.7379 |
| meld | F1_linear | 42 | surprise | 1 | 18 | -17 | +8.7030 | -6.0498 | +2.7011 |
| meld | F1_linear | 42 | fear | 0 | 7 | -7 | +4.1775 | -14.0000 | -2.9522 |
| meld | F1_linear | 42 | sadness | 3 | 14 | -11 | +7.6350 | -5.2885 | -2.3377 |
| meld | F1_linear | 42 | joy | 13 | 8 | 5 | +1.9290 | +1.2438 | +1.5772 |
| meld | F1_linear | 42 | disgust | 0 | 13 | -13 | +5.0204 | -19.1176 | -13.3333 |
| meld | F1_linear | 42 | anger | 56 | 1 | 55 | -6.4047 | +15.9420 | +4.2262 |
| iemocap | T3a | 0 | happiness | 45 | 3 | 42 | +2.7877 | +29.1667 | +14.4635 |
| iemocap | T3a | 0 | sadness | 33 | 6 | 27 | +6.2542 | +11.0204 | +8.5846 |
| iemocap | T3a | 0 | neutral | 31 | 17 | 14 | +9.0967 | +3.6458 | +6.6686 |
| iemocap | T3a | 0 | anger | 8 | 8 | 0 | +8.7135 | +0.0000 | +5.5793 |
| iemocap | T3a | 0 | excited | 36 | 41 | -5 | +14.6972 | -1.6722 | +4.9221 |
| iemocap | T3a | 0 | frustration | 56 | 29 | 27 | +3.0820 | +7.0866 | +5.5253 |
| meld | T3a | 0 | neutral | 50 | 13 | 37 | -1.7008 | +2.9459 | +0.5507 |
| meld | T3a | 0 | surprise | 1 | 26 | -25 | +8.0881 | -8.8968 | +0.4813 |
| meld | T3a | 0 | fear | 4 | 0 | 4 | +3.1191 | +8.0000 | +4.9205 |
| meld | T3a | 0 | sadness | 8 | 9 | -1 | +8.8235 | -0.4808 | +2.2420 |
| meld | T3a | 0 | joy | 3 | 20 | -17 | +6.2650 | -4.2289 | +0.4672 |
| meld | T3a | 0 | disgust | 0 | 11 | -11 | +7.8238 | -16.1765 | -2.0210 |
| meld | T3a | 0 | anger | 53 | 1 | 52 | -6.8192 | +15.0725 | +4.1470 |
| iemocap | T3a | 1 | happiness | 40 | 10 | 30 | +8.7672 | +20.8333 | +15.2189 |
| iemocap | T3a | 1 | sadness | 28 | 9 | 19 | +9.5676 | +7.7551 | +8.5963 |
| iemocap | T3a | 1 | neutral | 46 | 11 | 35 | +11.7516 | +9.1146 | +10.6461 |
| iemocap | T3a | 1 | anger | 23 | 10 | 13 | +6.7903 | +7.6471 | +7.2069 |
| iemocap | T3a | 1 | excited | 54 | 24 | 30 | +11.0810 | +10.0334 | +10.5442 |
| iemocap | T3a | 1 | frustration | 54 | 45 | 9 | +3.6085 | +2.3622 | +2.9088 |
| meld | T3a | 1 | neutral | 12 | 25 | -13 | +1.1649 | -1.0350 | +0.1274 |
| meld | T3a | 1 | surprise | 11 | 7 | 4 | +0.9363 | +1.4235 | +1.1594 |
| meld | T3a | 1 | fear | 1 | 1 | 0 | -0.4902 | +0.0000 | -0.2524 |
| meld | T3a | 1 | sadness | 12 | 4 | 8 | +0.2320 | +3.8462 | +3.0420 |
| meld | T3a | 1 | joy | 9 | 4 | 5 | -0.1996 | +1.2438 | +0.5622 |
| meld | T3a | 1 | disgust | 0 | 3 | -3 | +7.0130 | -4.4118 | +1.0429 |
| meld | T3a | 1 | anger | 28 | 7 | 21 | +1.2309 | +6.0870 | +3.6456 |
| iemocap | T3a | 42 | happiness | 31 | 6 | 25 | +17.1900 | +17.3611 | +17.8504 |
| iemocap | T3a | 42 | sadness | 40 | 9 | 31 | +6.4128 | +12.6531 | +10.1807 |
| iemocap | T3a | 42 | neutral | 38 | 28 | 10 | +11.8985 | +2.6042 | +7.4178 |
| iemocap | T3a | 42 | anger | 20 | 4 | 16 | -1.4364 | +9.4118 | +3.1322 |
| iemocap | T3a | 42 | excited | 57 | 13 | 44 | +10.7057 | +14.7157 | +12.4824 |
| iemocap | T3a | 42 | frustration | 50 | 50 | 0 | +4.2708 | +0.0000 | +2.0830 |
| meld | T3a | 42 | neutral | 48 | 10 | 38 | -0.9478 | +3.0255 | +1.0283 |
| meld | T3a | 42 | surprise | 7 | 11 | -4 | +3.5669 | -1.4235 | +1.0242 |
| meld | T3a | 42 | fear | 1 | 1 | 0 | +1.1544 | +0.0000 | +0.8655 |
| meld | T3a | 42 | sadness | 0 | 12 | -12 | +10.4507 | -5.7692 | -0.6889 |
| meld | T3a | 42 | joy | 17 | 4 | 13 | -2.1128 | +3.2338 | +0.8478 |
| meld | T3a | 42 | disgust | 1 | 5 | -4 | +1.3864 | -5.8824 | -1.1175 |
| meld | T3a | 42 | anger | 20 | 6 | 14 | +2.8375 | +4.0580 | +3.3839 |

全部新旧来源文件、checkpoint和.py源码SHA、时间、CPU线程/设备、模型权重未变化证明均在各job JSON及controller_state.json中。TAV对IEMOCAP6个新forward与MELD6个引用的既有证明均要求精确重放。

## 类别取舍与输入敏感性解读

IEMOCAP：F1-linear/T3a 的TAV平均WF1分别为71.6804/71.1800，固定模型只保留T时为64.0347/63.3518。A/V联合加入后，两模型全部6个真实类别的平均F1差值均为正，但仍需查看各个种子的corrected/harmed，而非据均值宣称每个样本或每个类别都受益。

MELD：全TAV相对仅T的总体WF1均提高，但Anger与Disgust表现出不同取舍。下表是TAV−T的三种子均值；corrected/harmed只在该真实类别的同一批utterances上计数。

| 模型 | 真实类别 | 平均corrected | 平均harmed | 平均net_correct | ΔPrecision (pp) | ΔRecall (pp) | ΔF1 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| F1_linear | anger | 51.00 | 1.00 | +50.00 | -4.732 | +14.493 | +4.260 |
| F1_linear | disgust | 0.00 | 10.00 | -10.00 | +5.732 | -14.706 | -6.574 |
| F1_linear | surprise | 2.67 | 16.67 | -14.00 | +6.669 | -4.982 | +1.539 |
| T3a | anger | 33.67 | 4.67 | +29.00 | -0.917 | +8.406 | +3.725 |
| T3a | disgust | 0.33 | 6.33 | -6.00 | +5.408 | -8.824 | -0.699 |
| T3a | surprise | 6.33 | 14.67 | -8.33 | +4.197 | -2.966 | +0.888 |

例如F1-linear的MELD Disgust：三个种子在A/V联合加入后corrected均为0，harmed分别9/8/13，即净正确减少9/8/13。与此同时Precision上升、Recall下降。T3a的损害减小但仍存在：平均corrected0.33、harmed6.33、net−6。这个观察描述固定checkpoint的输入敏感性及分类边界取舍，不足以证明独立FFN排除了某种训练梯度污染。

某类F1改善也不一定表示该类更多真实样本被识别正确：MELD Surprise在两个模型上TAV−T平均F1为正，但net_correct为负，反映precision/recall的取舍。因此完整P/R、预测数量、混淆矩阵和逐句corrected/harmed必须一起查看。

纯A、V、AV的分数仅是同一全模态checkpoint被删除其他输入后的敏感性结果。IEMOCAP AV的WF1均值约52.55–52.57，MELD约35.69–36.12；不可将其与单独训练、独立调参的A/V/AV模型成绩混同。

acceptance_checks.json已从保存预测手工复算全部84条件的6/7类指标、120个配对的逐句corrected/harmed/net、28个三种子组和40个边际组的mean/sampleSD。最大指标差2.22e-16；12模型权重前后hash相同、无参数梯度，6个新TAV和6个引用TAV证明均精确。所有新旧.py、结果和checkpoint来源SHA均已保留，CSV使用LF。
