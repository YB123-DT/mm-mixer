# F1-linear：正则、S槽、幂次权重分阶段结果

状态：completed。计划63组新训练、4050epochs；历史F1-linear参考6条。全部seed0/1/42，保留所有反转与失败。

## 单独种子

| 数据集 | 阶段 | 设置 | Seed | 状态 | Dropout | LR | 模态Dropout | S模式 | ρ | 最佳轮 | WF1 | ACC | Macro F1 |
|---|---:|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| iemocap | 0 | F1_linear | 0 | completed | 0.5000 | 0.0005 | 0.1000 | none | — | 15 | 71.2798 | 71.2877 | 69.5984 |
| meld | 0 | F1_linear | 0 | completed | 0.5000 | 0.0003 | 0.1000 | none | — | 10 | 65.7749 | 66.2835 | 50.4040 |
| iemocap | 0 | F1_linear | 1 | completed | 0.5000 | 0.0005 | 0.1000 | none | — | 17 | 72.1136 | 72.0271 | 70.3934 |
| meld | 0 | F1_linear | 1 | completed | 0.5000 | 0.0003 | 0.1000 | none | — | 6 | 65.8916 | 65.9387 | 50.1085 |
| iemocap | 0 | F1_linear | 42 | completed | 0.5000 | 0.0005 | 0.1000 | none | — | 14 | 71.6477 | 71.4726 | 69.9469 |
| meld | 0 | F1_linear | 42 | completed | 0.5000 | 0.0003 | 0.1000 | none | — | 2 | 65.6473 | 66.5517 | 48.6516 |
| iemocap | 0 | MD0 | 0 | completed | 0.5000 | 0.0005 | 0.0000 | none | — | 22 | 70.6800 | 70.7948 | 69.0331 |
| meld | 0 | MD0 | 0 | completed | 0.5000 | 0.0003 | 0.0000 | none | — | 7 | 65.6805 | 66.7050 | 49.7993 |
| iemocap | 0 | MD0 | 1 | completed | 0.5000 | 0.0005 | 0.0000 | none | — | 18 | 70.5954 | 70.9181 | 68.9273 |
| meld | 0 | MD0 | 1 | completed | 0.5000 | 0.0003 | 0.0000 | none | — | 6 | 65.4363 | 65.7471 | 49.9782 |
| iemocap | 0 | MD0 | 42 | completed | 0.5000 | 0.0005 | 0.0000 | none | — | 14 | 70.9354 | 70.6100 | 69.4911 |
| meld | 0 | MD0 | 42 | completed | 0.5000 | 0.0003 | 0.0000 | none | — | 7 | 65.8863 | 66.2452 | 50.4074 |
| meld | 1 | D20_LR1 | 0 | completed | 0.2000 | 0.0001 | 0.0000 | none | — | 4 | 65.8017 | 66.1686 | 49.8838 |
| meld | 1 | D20_LR1 | 1 | completed | 0.2000 | 0.0001 | 0.0000 | none | — | 8 | 65.8471 | 66.3602 | 49.6156 |
| meld | 1 | D20_LR1 | 42 | completed | 0.2000 | 0.0001 | 0.0000 | none | — | 7 | 66.0373 | 66.2835 | 51.2677 |
| meld | 1 | D20_LR2 | 0 | completed | 0.2000 | 0.0002 | 0.0000 | none | — | 6 | 65.0833 | 66.9732 | 47.3761 |
| meld | 1 | D20_LR2 | 1 | completed | 0.2000 | 0.0002 | 0.0000 | none | — | 4 | 65.6638 | 67.0881 | 48.2216 |
| meld | 1 | D20_LR2 | 42 | completed | 0.2000 | 0.0002 | 0.0000 | none | — | 2 | 65.4197 | 66.3218 | 48.8104 |
| meld | 1 | D20_LR3 | 0 | completed | 0.2000 | 0.0003 | 0.0000 | none | — | 1 | 65.3126 | 66.3602 | 48.3153 |
| meld | 1 | D20_LR3 | 1 | completed | 0.2000 | 0.0003 | 0.0000 | none | — | 4 | 65.0893 | 66.0536 | 49.0743 |
| meld | 1 | D20_LR3 | 42 | completed | 0.2000 | 0.0003 | 0.0000 | none | — | 3 | 64.9598 | 64.9808 | 49.2267 |
| meld | 1 | D30_LR1 | 0 | completed | 0.3000 | 0.0001 | 0.0000 | none | — | 4 | 65.8511 | 66.1303 | 50.0930 |
| meld | 1 | D30_LR1 | 1 | completed | 0.3000 | 0.0001 | 0.0000 | none | — | 8 | 65.7411 | 66.5134 | 48.7074 |
| meld | 1 | D30_LR1 | 42 | completed | 0.3000 | 0.0001 | 0.0000 | none | — | 7 | 65.8001 | 65.7088 | 51.0914 |
| meld | 1 | D30_LR2 | 0 | completed | 0.3000 | 0.0002 | 0.0000 | none | — | 1 | 65.6318 | 67.0498 | 48.4618 |
| meld | 1 | D30_LR2 | 1 | completed | 0.3000 | 0.0002 | 0.0000 | none | — | 4 | 65.7648 | 67.0115 | 48.8394 |
| meld | 1 | D30_LR2 | 42 | completed | 0.3000 | 0.0002 | 0.0000 | none | — | 2 | 65.8134 | 66.5900 | 49.1598 |
| meld | 1 | D30_LR3 | 0 | completed | 0.3000 | 0.0003 | 0.0000 | none | — | 3 | 65.1944 | 66.3602 | 49.3117 |
| meld | 1 | D30_LR3 | 1 | completed | 0.3000 | 0.0003 | 0.0000 | none | — | 4 | 65.1243 | 66.3218 | 48.6930 |
| meld | 1 | D30_LR3 | 42 | completed | 0.3000 | 0.0003 | 0.0000 | none | — | 3 | 65.4164 | 65.1724 | 50.6918 |
| meld | 1 | D40_LR1 | 0 | completed | 0.4000 | 0.0001 | 0.0000 | none | — | 3 | 65.8910 | 67.0498 | 47.9391 |
| meld | 1 | D40_LR1 | 1 | completed | 0.4000 | 0.0001 | 0.0000 | none | — | 11 | 66.0905 | 66.6667 | 50.3478 |
| meld | 1 | D40_LR1 | 42 | completed | 0.4000 | 0.0001 | 0.0000 | none | — | 4 | 66.2850 | 67.3180 | 49.1843 |
| meld | 1 | D40_LR2 | 0 | completed | 0.4000 | 0.0002 | 0.0000 | none | — | 7 | 65.7812 | 66.6284 | 50.1710 |
| meld | 1 | D40_LR2 | 1 | completed | 0.4000 | 0.0002 | 0.0000 | none | — | 6 | 65.7475 | 66.2452 | 50.1983 |
| meld | 1 | D40_LR2 | 42 | completed | 0.4000 | 0.0002 | 0.0000 | none | — | 2 | 65.9230 | 66.9732 | 49.4158 |
| meld | 1 | D40_LR3 | 0 | completed | 0.4000 | 0.0003 | 0.0000 | none | — | 2 | 65.6798 | 66.3218 | 49.6173 |
| meld | 1 | D40_LR3 | 1 | completed | 0.4000 | 0.0003 | 0.0000 | none | — | 4 | 65.9842 | 67.1648 | 49.1712 |
| meld | 1 | D40_LR3 | 42 | completed | 0.4000 | 0.0003 | 0.0000 | none | — | 2 | 65.9613 | 66.6284 | 49.7522 |
| iemocap | 2 | S_noL | 0 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | — | 19 | 71.4279 | 71.6574 | 69.4626 |
| meld | 2 | S_noL | 0 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | — | 9 | 65.9621 | 66.3985 | 50.2581 |
| iemocap | 2 | S_noL | 1 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | — | 17 | 72.4160 | 72.3968 | 70.7244 |
| meld | 2 | S_noL | 1 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | — | 11 | 65.9992 | 66.5517 | 50.4668 |
| iemocap | 2 | S_noL | 42 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | — | 14 | 70.9757 | 70.9181 | 69.1085 |
| meld | 2 | S_noL | 42 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | — | 4 | 66.2925 | 67.3180 | 49.1955 |
| iemocap | 2 | S_L | 0 | completed | 0.5000 | 0.0005 | 0.1000 | relay_l | — | 15 | 71.4511 | 71.4726 | 69.7547 |
| meld | 2 | S_L | 0 | completed | 0.4000 | 0.0001 | 0.0000 | relay_l | — | 3 | 65.8948 | 67.0498 | 47.9289 |
| iemocap | 2 | S_L | 1 | completed | 0.5000 | 0.0005 | 0.1000 | relay_l | — | 17 | 72.0941 | 72.0887 | 70.3984 |
| meld | 2 | S_L | 1 | completed | 0.4000 | 0.0001 | 0.0000 | relay_l | — | 11 | 65.9857 | 66.5134 | 50.5932 |
| iemocap | 2 | S_L | 42 | completed | 0.5000 | 0.0005 | 0.1000 | relay_l | — | 14 | 71.3183 | 71.2877 | 69.4196 |
| meld | 2 | S_L | 42 | completed | 0.4000 | 0.0001 | 0.0000 | relay_l | — | 4 | 66.2908 | 67.3180 | 49.2131 |
| iemocap | 2 | S_private | 0 | completed | 0.5000 | 0.0005 | 0.1000 | private_l | — | 11 | 70.1821 | 70.1787 | 68.3434 |
| meld | 2 | S_private | 0 | completed | 0.4000 | 0.0001 | 0.0000 | private_l | — | 5 | 65.9377 | 67.2031 | 48.3379 |
| iemocap | 2 | S_private | 1 | completed | 0.5000 | 0.0005 | 0.1000 | private_l | — | 17 | 71.3575 | 71.2261 | 69.6647 |
| meld | 2 | S_private | 1 | completed | 0.4000 | 0.0001 | 0.0000 | private_l | — | 4 | 66.0091 | 66.2835 | 49.7883 |
| iemocap | 2 | S_private | 42 | completed | 0.5000 | 0.0005 | 0.1000 | private_l | — | 14 | 71.9973 | 72.0887 | 70.3110 |
| meld | 2 | S_private | 42 | completed | 0.4000 | 0.0001 | 0.0000 | private_l | — | 4 | 65.9742 | 67.0498 | 48.2804 |
| iemocap | 3 | R010 | 0 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | 0.1000 | 19 | 71.8391 | 71.9655 | 70.0242 |
| meld | 3 | R010 | 0 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | 0.1000 | 7 | 65.8502 | 66.2069 | 50.1485 |
| iemocap | 3 | R010 | 1 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | 0.1000 | 22 | 71.8301 | 71.6574 | 70.8188 |
| meld | 3 | R010 | 1 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | 0.1000 | 8 | 66.3972 | 67.1648 | 50.4263 |
| iemocap | 3 | R010 | 42 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | 0.1000 | 14 | 71.2755 | 71.1645 | 69.6248 |
| meld | 3 | R010 | 42 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | 0.1000 | 4 | 65.9747 | 66.6667 | 49.6314 |
| iemocap | 3 | R015 | 0 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | 0.1500 | 19 | 71.8185 | 71.9039 | 70.0574 |
| meld | 3 | R015 | 0 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | 0.1500 | 7 | 66.0111 | 66.2452 | 50.6069 |
| iemocap | 3 | R015 | 1 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | 0.1500 | 20 | 71.9913 | 71.7807 | 70.4283 |
| meld | 3 | R015 | 1 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | 0.1500 | 12 | 66.2908 | 66.6284 | 51.5268 |
| iemocap | 3 | R015 | 42 | completed | 0.5000 | 0.0005 | 0.1000 | relay_no_l | 0.1500 | 14 | 71.2060 | 71.1029 | 69.5866 |
| meld | 3 | R015 | 42 | completed | 0.4000 | 0.0001 | 0.0000 | relay_no_l | 0.1500 | 3 | 66.0506 | 66.5517 | 50.2849 |

## 完整三种子 mean±sample SD

| 数据集 | 设置 | 完成数 | WF1 | ACC | Macro F1 |
|---|---|---:|---:|---:|---:|
| iemocap | F1_linear | 3/3 | 71.6804±0.4179 | 71.5958±0.3848 | 69.9796±0.3985 |
| meld | F1_linear | 3/3 | 65.7712±0.1222 | 66.2580±0.3073 | 49.7214±0.9381 |
| iemocap | MD0 | 3/3 | 70.7369±0.1770 | 70.7743±0.1551 | 69.1505±0.2997 |
| meld | MD0 | 3/3 | 65.6677±0.2252 | 66.2324±0.4791 | 50.0617±0.3125 |
| meld | D20_LR1 | 3/3 | 65.8954±0.1250 | 66.2708±0.0964 | 50.2557±0.8866 |
| meld | D20_LR2 | 3/3 | 65.3889±0.2915 | 66.7944±0.4132 | 48.1360±0.7210 |
| meld | D20_LR3 | 3/3 | 65.1206±0.1785 | 65.7982±0.7243 | 48.8721±0.4882 |
| meld | D30_LR1 | 3/3 | 65.7974±0.0551 | 66.1175±0.4025 | 49.9639±1.1972 |
| meld | D30_LR2 | 3/3 | 65.7367±0.0940 | 66.8838±0.2551 | 48.8203±0.3494 |
| meld | D30_LR3 | 3/3 | 65.2450±0.1525 | 65.9515±0.6750 | 49.5655±1.0233 |
| meld | D40_LR1 | 3/3 | 66.0888±0.1970 | 67.0115±0.3274 | 49.1571±1.2046 |
| meld | D40_LR2 | 3/3 | 65.8172±0.0931 | 66.6156±0.3642 | 49.9284±0.4441 |
| meld | D40_LR3 | 3/3 | 65.8751±0.1695 | 66.7050±0.4266 | 49.5135±0.3041 |
| iemocap | S_noL | 3/3 | 71.6065±0.7366 | 71.6574±0.7394 | 69.7652±0.8494 |
| meld | S_noL | 3/3 | 66.0846±0.1810 | 66.7561±0.4927 | 49.9734±0.6818 |
| iemocap | S_L | 3/3 | 71.6212±0.4149 | 71.6163±0.4194 | 69.8576±0.4975 |
| meld | S_L | 3/3 | 66.0571±0.2075 | 66.9604±0.4097 | 49.2451±1.3324 |
| iemocap | S_private | 3/3 | 71.1789±0.9207 | 71.1645±0.9565 | 69.4397±1.0029 |
| meld | S_private | 3/3 | 65.9736±0.0357 | 66.8455±0.4927 | 48.8022±0.8545 |
| iemocap | R010 | 3/3 | 71.6482±0.3228 | 71.5958±0.4040 | 70.1559±0.6078 |
| meld | R010 | 3/3 | 66.0740±0.2867 | 66.6794±0.4791 | 50.0687±0.4035 |
| iemocap | R015 | 3/3 | 71.6720±0.4127 | 71.5958±0.4313 | 70.0241±0.4218 |
| meld | R015 | 3/3 | 66.1175±0.1514 | 66.4751±0.2027 | 50.8062±0.6445 |

## base_selection

```json
{
  "state": "selected",
  "criterion": "Require all stages0/1 complete. Per dataset maximize mean WF1 over seeds0/1/42, tie mean ACC, then earlier candidate. Include old F1-linear, MD0; MELD also nine MD0 dropout/LR points. IEM no new LR search.",
  "selected": {
    "iemocap": {
      "dataset": "iemocap",
      "variant": "F1_linear",
      "recipe": {
        "lr": 0.0005,
        "dropout": 0.5,
        "modality_dropout": 0.1
      },
      "weighted_f1": 0.716803769087668,
      "accuracy": 0.7159581022797289,
      "runs": [
        {
          "seed": 0,
          "id": "iemocap_F1_linear_seed0",
          "weighted_f1": 0.7127980713519622,
          "accuracy": 0.7128773875539125
        },
        {
          "seed": 1,
          "id": "iemocap_F1_linear_seed1",
          "weighted_f1": 0.7211362877170894,
          "accuracy": 0.7202711028958718
        },
        {
          "seed": 42,
          "id": "iemocap_F1_linear_seed42",
          "weighted_f1": 0.7164769481939525,
          "accuracy": 0.7147258163894024
        }
      ]
    },
    "meld": {
      "dataset": "meld",
      "variant": "D40_LR1",
      "recipe": {
        "lr": 0.0001,
        "dropout": 0.4,
        "modality_dropout": 0.0
      },
      "weighted_f1": 0.6608881697671661,
      "accuracy": 0.6701149425287356,
      "runs": [
        {
          "seed": 0,
          "id": "meld_D40_LR1_seed0",
          "weighted_f1": 0.6589097065438366,
          "accuracy": 0.6704980842911877
        },
        {
          "seed": 1,
          "id": "meld_D40_LR1_seed1",
          "weighted_f1": 0.6609049566010476,
          "accuracy": 0.6666666666666666
        },
        {
          "seed": 42,
          "id": "meld_D40_LR1_seed42",
          "weighted_f1": 0.6628498461566142,
          "accuracy": 0.6731800766283524
        }
      ]
    }
  },
  "candidates": {
    "iemocap": [
      {
        "dataset": "iemocap",
        "variant": "F1_linear",
        "recipe": {
          "lr": 0.0005,
          "dropout": 0.5,
          "modality_dropout": 0.1
        },
        "weighted_f1": 0.716803769087668,
        "accuracy": 0.7159581022797289,
        "runs": [
          {
            "seed": 0,
            "id": "iemocap_F1_linear_seed0",
            "weighted_f1": 0.7127980713519622,
            "accuracy": 0.7128773875539125
          },
          {
            "seed": 1,
            "id": "iemocap_F1_linear_seed1",
            "weighted_f1": 0.7211362877170894,
            "accuracy": 0.7202711028958718
          },
          {
            "seed": 42,
            "id": "iemocap_F1_linear_seed42",
            "weighted_f1": 0.7164769481939525,
            "accuracy": 0.7147258163894024
          }
        ]
      },
      {
        "dataset": "iemocap",
        "variant": "MD0",
        "recipe": {
          "lr": 0.0005,
          "dropout": 0.5,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.7073691278873463,
        "accuracy": 0.7077428630108852,
        "runs": [
          {
            "seed": 0,
            "id": "iemocap_MD0_seed0",
            "weighted_f1": 0.7067997931523856,
            "accuracy": 0.7079482439926063
          },
          {
            "seed": 1,
            "id": "iemocap_MD0_seed1",
            "weighted_f1": 0.7059538588115355,
            "accuracy": 0.7091805298829328
          },
          {
            "seed": 42,
            "id": "iemocap_MD0_seed42",
            "weighted_f1": 0.7093537316981178,
            "accuracy": 0.7060998151571165
          }
        ]
      }
    ],
    "meld": [
      {
        "dataset": "meld",
        "variant": "F1_linear",
        "recipe": {
          "lr": 0.0003,
          "dropout": 0.5,
          "modality_dropout": 0.1
        },
        "weighted_f1": 0.6577123933562666,
        "accuracy": 0.6625798212005108,
        "runs": [
          {
            "seed": 0,
            "id": "meld_F1_linear_seed0",
            "weighted_f1": 0.6577486111961718,
            "accuracy": 0.6628352490421456
          },
          {
            "seed": 1,
            "id": "meld_F1_linear_seed1",
            "weighted_f1": 0.6589155096472312,
            "accuracy": 0.6593869731800767
          },
          {
            "seed": 42,
            "id": "meld_F1_linear_seed42",
            "weighted_f1": 0.656473059225397,
            "accuracy": 0.6655172413793103
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "MD0",
        "recipe": {
          "lr": 0.0003,
          "dropout": 0.5,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6566770370797508,
        "accuracy": 0.6623243933588762,
        "runs": [
          {
            "seed": 0,
            "id": "meld_MD0_seed0",
            "weighted_f1": 0.6568050846229684,
            "accuracy": 0.6670498084291188
          },
          {
            "seed": 1,
            "id": "meld_MD0_seed1",
            "weighted_f1": 0.6543634187533879,
            "accuracy": 0.6574712643678161
          },
          {
            "seed": 42,
            "id": "meld_MD0_seed42",
            "weighted_f1": 0.6588626078628961,
            "accuracy": 0.6624521072796935
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D20_LR1",
        "recipe": {
          "lr": 0.0001,
          "dropout": 0.2,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6589535378760686,
        "accuracy": 0.6627075351213282,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D20_LR1_seed0",
            "weighted_f1": 0.6580165245838713,
            "accuracy": 0.6616858237547892
          },
          {
            "seed": 1,
            "id": "meld_D20_LR1_seed1",
            "weighted_f1": 0.6584712062009918,
            "accuracy": 0.6636015325670498
          },
          {
            "seed": 42,
            "id": "meld_D20_LR1_seed42",
            "weighted_f1": 0.6603728828433427,
            "accuracy": 0.6628352490421456
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D20_LR2",
        "recipe": {
          "lr": 0.0002,
          "dropout": 0.2,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.653889320897151,
        "accuracy": 0.6679438058748404,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D20_LR2_seed0",
            "weighted_f1": 0.6508331236566789,
            "accuracy": 0.6697318007662836
          },
          {
            "seed": 1,
            "id": "meld_D20_LR2_seed1",
            "weighted_f1": 0.6566381218319256,
            "accuracy": 0.6708812260536399
          },
          {
            "seed": 42,
            "id": "meld_D20_LR2_seed42",
            "weighted_f1": 0.6541967172028484,
            "accuracy": 0.6632183908045977
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D20_LR3",
        "recipe": {
          "lr": 0.0003,
          "dropout": 0.2,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6512056542609287,
        "accuracy": 0.6579821200510856,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D20_LR3_seed0",
            "weighted_f1": 0.6531259439744028,
            "accuracy": 0.6636015325670498
          },
          {
            "seed": 1,
            "id": "meld_D20_LR3_seed1",
            "weighted_f1": 0.6508929195446513,
            "accuracy": 0.660536398467433
          },
          {
            "seed": 42,
            "id": "meld_D20_LR3_seed42",
            "weighted_f1": 0.6495980992637318,
            "accuracy": 0.6498084291187739
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D30_LR1",
        "recipe": {
          "lr": 0.0001,
          "dropout": 0.3,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6579743610128483,
        "accuracy": 0.6611749680715198,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D30_LR1_seed0",
            "weighted_f1": 0.6585113258974933,
            "accuracy": 0.6613026819923372
          },
          {
            "seed": 1,
            "id": "meld_D30_LR1_seed1",
            "weighted_f1": 0.657410731743992,
            "accuracy": 0.6651340996168582
          },
          {
            "seed": 42,
            "id": "meld_D30_LR1_seed42",
            "weighted_f1": 0.6580010253970596,
            "accuracy": 0.657088122605364
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D30_LR2",
        "recipe": {
          "lr": 0.0002,
          "dropout": 0.3,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6573666534786651,
        "accuracy": 0.668837803320562,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D30_LR2_seed0",
            "weighted_f1": 0.6563178235488581,
            "accuracy": 0.6704980842911877
          },
          {
            "seed": 1,
            "id": "meld_D30_LR2_seed1",
            "weighted_f1": 0.6576479607401116,
            "accuracy": 0.6701149425287356
          },
          {
            "seed": 42,
            "id": "meld_D30_LR2_seed42",
            "weighted_f1": 0.6581341761470255,
            "accuracy": 0.6659003831417625
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D30_LR3",
        "recipe": {
          "lr": 0.0003,
          "dropout": 0.3,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.652450371550439,
        "accuracy": 0.659514687100894,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D30_LR3_seed0",
            "weighted_f1": 0.6519437154805718,
            "accuracy": 0.6636015325670498
          },
          {
            "seed": 1,
            "id": "meld_D30_LR3_seed1",
            "weighted_f1": 0.6512429582138625,
            "accuracy": 0.6632183908045977
          },
          {
            "seed": 42,
            "id": "meld_D30_LR3_seed42",
            "weighted_f1": 0.6541644409568826,
            "accuracy": 0.6517241379310345
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D40_LR1",
        "recipe": {
          "lr": 0.0001,
          "dropout": 0.4,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6608881697671661,
        "accuracy": 0.6701149425287356,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D40_LR1_seed0",
            "weighted_f1": 0.6589097065438366,
            "accuracy": 0.6704980842911877
          },
          {
            "seed": 1,
            "id": "meld_D40_LR1_seed1",
            "weighted_f1": 0.6609049566010476,
            "accuracy": 0.6666666666666666
          },
          {
            "seed": 42,
            "id": "meld_D40_LR1_seed42",
            "weighted_f1": 0.6628498461566142,
            "accuracy": 0.6731800766283524
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D40_LR2",
        "recipe": {
          "lr": 0.0002,
          "dropout": 0.4,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6581722337452689,
        "accuracy": 0.6661558109833973,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D40_LR2_seed0",
            "weighted_f1": 0.657812129430479,
            "accuracy": 0.6662835249042146
          },
          {
            "seed": 1,
            "id": "meld_D40_LR2_seed1",
            "weighted_f1": 0.657474797720357,
            "accuracy": 0.6624521072796935
          },
          {
            "seed": 42,
            "id": "meld_D40_LR2_seed42",
            "weighted_f1": 0.6592297740849706,
            "accuracy": 0.6697318007662836
          }
        ]
      },
      {
        "dataset": "meld",
        "variant": "D40_LR3",
        "recipe": {
          "lr": 0.0003,
          "dropout": 0.4,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6587511378865221,
        "accuracy": 0.6670498084291188,
        "runs": [
          {
            "seed": 0,
            "id": "meld_D40_LR3_seed0",
            "weighted_f1": 0.6567980522208572,
            "accuracy": 0.6632183908045977
          },
          {
            "seed": 1,
            "id": "meld_D40_LR3_seed1",
            "weighted_f1": 0.6598423301667121,
            "accuracy": 0.671647509578544
          },
          {
            "seed": 42,
            "id": "meld_D40_LR3_seed42",
            "weighted_f1": 0.6596130312719969,
            "accuracy": 0.6662835249042146
          }
        ]
      }
    ]
  }
}
```

## synergy_selection

```json
{
  "state": "selected",
  "criterion": "Require all18 S runs complete. Choose one shared mode across datasets by equal-dataset mean delta WF1 versus selected bases; tie mean delta ACC, fewer parameters, mode order. Keep results even if every S mode loses.",
  "selected": {
    "variant": "S_noL",
    "mode": "relay_no_l",
    "mean_delta_wf1": -0.00039049901595883396,
    "mean_delta_acc": -0.0009690677355920219,
    "added_parameter_rank": 0,
    "datasets": {
      "iemocap": {
        "dataset": "iemocap",
        "variant": "S_noL",
        "recipe": {
          "lr": 0.0005,
          "dropout": 0.5,
          "modality_dropout": 0.1
        },
        "weighted_f1": 0.7160652734576427,
        "accuracy": 0.7165742452248922,
        "runs": [
          {
            "seed": 0,
            "id": "iemocap_S_noL_seed0",
            "weighted_f1": 0.7142785236566119,
            "accuracy": 0.7165742452248922
          },
          {
            "seed": 1,
            "id": "iemocap_S_noL_seed1",
            "weighted_f1": 0.7241599306813635,
            "accuracy": 0.7239679605668515
          },
          {
            "seed": 42,
            "id": "iemocap_S_noL_seed42",
            "weighted_f1": 0.7097573660349527,
            "accuracy": 0.7091805298829328
          }
        ]
      },
      "meld": {
        "dataset": "meld",
        "variant": "S_noL",
        "recipe": {
          "lr": 0.0001,
          "dropout": 0.4,
          "modality_dropout": 0.0
        },
        "weighted_f1": 0.6608456673652737,
        "accuracy": 0.6675606641123882,
        "runs": [
          {
            "seed": 0,
            "id": "meld_S_noL_seed0",
            "weighted_f1": 0.6596205409988188,
            "accuracy": 0.6639846743295019
          },
          {
            "seed": 1,
            "id": "meld_S_noL_seed1",
            "weighted_f1": 0.6599919384625662,
            "accuracy": 0.6655172413793103
          },
          {
            "seed": 42,
            "id": "meld_S_noL_seed42",
            "weighted_f1": 0.6629245226344361,
            "accuracy": 0.6731800766283524
          }
        ]
      }
    }
  },
  "candidates": [
    {
      "variant": "S_noL",
      "mode": "relay_no_l",
      "mean_delta_wf1": -0.00039049901595883396,
      "mean_delta_acc": -0.0009690677355920219,
      "added_parameter_rank": 0,
      "datasets": {
        "iemocap": {
          "dataset": "iemocap",
          "variant": "S_noL",
          "recipe": {
            "lr": 0.0005,
            "dropout": 0.5,
            "modality_dropout": 0.1
          },
          "weighted_f1": 0.7160652734576427,
          "accuracy": 0.7165742452248922,
          "runs": [
            {
              "seed": 0,
              "id": "iemocap_S_noL_seed0",
              "weighted_f1": 0.7142785236566119,
              "accuracy": 0.7165742452248922
            },
            {
              "seed": 1,
              "id": "iemocap_S_noL_seed1",
              "weighted_f1": 0.7241599306813635,
              "accuracy": 0.7239679605668515
            },
            {
              "seed": 42,
              "id": "iemocap_S_noL_seed42",
              "weighted_f1": 0.7097573660349527,
              "accuracy": 0.7091805298829328
            }
          ]
        },
        "meld": {
          "dataset": "meld",
          "variant": "S_noL",
          "recipe": {
            "lr": 0.0001,
            "dropout": 0.4,
            "modality_dropout": 0.0
          },
          "weighted_f1": 0.6608456673652737,
          "accuracy": 0.6675606641123882,
          "runs": [
            {
              "seed": 0,
              "id": "meld_S_noL_seed0",
              "weighted_f1": 0.6596205409988188,
              "accuracy": 0.6639846743295019
            },
            {
              "seed": 1,
              "id": "meld_S_noL_seed1",
              "weighted_f1": 0.6599919384625662,
              "accuracy": 0.6655172413793103
            },
            {
              "seed": 42,
              "id": "meld_S_noL_seed42",
              "weighted_f1": 0.6629245226344361,
              "accuracy": 0.6731800766283524
            }
          ]
        }
      }
    },
    {
      "variant": "S_L",
      "mode": "relay_l",
      "mean_delta_wf1": -0.0004546611315550675,
      "mean_delta_acc": -0.00015273735077420136,
      "added_parameter_rank": 1,
      "datasets": {
        "iemocap": {
          "dataset": "iemocap",
          "variant": "S_L",
          "recipe": {
            "lr": 0.0005,
            "dropout": 0.5,
            "modality_dropout": 0.1
          },
          "weighted_f1": 0.7162115774441687,
          "accuracy": 0.71616348326145,
          "runs": [
            {
              "seed": 0,
              "id": "iemocap_S_L_seed0",
              "weighted_f1": 0.7145106589533546,
              "accuracy": 0.7147258163894024
            },
            {
              "seed": 1,
              "id": "iemocap_S_L_seed1",
              "weighted_f1": 0.720941111324158,
              "accuracy": 0.7208872458410351
            },
            {
              "seed": 42,
              "id": "iemocap_S_L_seed42",
              "weighted_f1": 0.7131829620549938,
              "accuracy": 0.7128773875539125
            }
          ]
        },
        "meld": {
          "dataset": "meld",
          "variant": "S_L",
          "recipe": {
            "lr": 0.0001,
            "dropout": 0.4,
            "modality_dropout": 0.0
          },
          "weighted_f1": 0.6605710391475552,
          "accuracy": 0.6696040868454661,
          "runs": [
            {
              "seed": 0,
              "id": "meld_S_L_seed0",
              "weighted_f1": 0.6589478824657162,
              "accuracy": 0.6704980842911877
            },
            {
              "seed": 1,
              "id": "meld_S_L_seed1",
              "weighted_f1": 0.6598567834783815,
              "accuracy": 0.6651340996168582
            },
            {
              "seed": 42,
              "id": "meld_S_L_seed42",
              "weighted_f1": 0.662908451498568,
              "accuracy": 0.6731800766283524
            }
          ]
        }
      }
    },
    {
      "variant": "S_private",
      "mode": "private_l",
      "mean_delta_wf1": -0.0030830517254675227,
      "mean_delta_acc": -0.002986640793384343,
      "added_parameter_rank": 1,
      "datasets": {
        "iemocap": {
          "dataset": "iemocap",
          "variant": "S_private",
          "recipe": {
            "lr": 0.0005,
            "dropout": 0.5,
            "modality_dropout": 0.1
          },
          "weighted_f1": 0.7117894805216356,
          "accuracy": 0.711645101663586,
          "runs": [
            {
              "seed": 0,
              "id": "iemocap_S_private_seed0",
              "weighted_f1": 0.7018206291810923,
              "accuracy": 0.7017868145409735
            },
            {
              "seed": 1,
              "id": "iemocap_S_private_seed1",
              "weighted_f1": 0.7135749612494485,
              "accuracy": 0.7122612446087492
            },
            {
              "seed": 42,
              "id": "iemocap_S_private_seed42",
              "weighted_f1": 0.7199728511343658,
              "accuracy": 0.7208872458410351
            }
          ]
        },
        "meld": {
          "dataset": "meld",
          "variant": "S_private",
          "recipe": {
            "lr": 0.0001,
            "dropout": 0.4,
            "modality_dropout": 0.0
          },
          "weighted_f1": 0.6597363548822635,
          "accuracy": 0.6684546615581098,
          "runs": [
            {
              "seed": 0,
              "id": "meld_S_private_seed0",
              "weighted_f1": 0.6593765824512468,
              "accuracy": 0.6720306513409962
            },
            {
              "seed": 1,
              "id": "meld_S_private_seed1",
              "weighted_f1": 0.6600909677006803,
              "accuracy": 0.6628352490421456
            },
            {
              "seed": 42,
              "id": "meld_S_private_seed42",
              "weighted_f1": 0.6597415144948633,
              "accuracy": 0.6704980842911877
            }
          ]
        }
      }
    }
  ]
}
```

## 同种子匹配配方差值

| 数据集 | 设置 | Seed | 参考run | ΔWF1(pp) | ΔACC(pp) | ΔMacro F1(pp) |
|---|---|---:|---|---:|---:|---:|
| iemocap | MD0 | 0 | iemocap_F1_linear_seed0 | -0.5998 | -0.4929 | -0.5653 |
| meld | MD0 | 0 | meld_F1_linear_seed0 | -0.0944 | +0.4215 | -0.6047 |
| iemocap | MD0 | 1 | iemocap_F1_linear_seed1 | -1.5182 | -1.1091 | -1.4661 |
| meld | MD0 | 1 | meld_F1_linear_seed1 | -0.4552 | -0.1916 | -0.1303 |
| iemocap | MD0 | 42 | iemocap_F1_linear_seed42 | -0.7123 | -0.8626 | -0.4557 |
| meld | MD0 | 42 | meld_F1_linear_seed42 | +0.2390 | -0.3065 | +1.7558 |
| meld | D20_LR1 | 0 | meld_F1_linear_seed0 | +0.0268 | -0.1149 | -0.5203 |
| meld | D20_LR1 | 1 | meld_F1_linear_seed1 | -0.0444 | +0.4215 | -0.4929 |
| meld | D20_LR1 | 42 | meld_F1_linear_seed42 | +0.3900 | -0.2682 | +2.6160 |
| meld | D20_LR2 | 0 | meld_F1_linear_seed0 | -0.6915 | +0.6897 | -3.0279 |
| meld | D20_LR2 | 1 | meld_F1_linear_seed1 | -0.2277 | +1.1494 | -1.8869 |
| meld | D20_LR2 | 42 | meld_F1_linear_seed42 | -0.2276 | -0.2299 | +0.1588 |
| meld | D20_LR3 | 0 | meld_F1_linear_seed0 | -0.4623 | +0.0766 | -2.0887 |
| meld | D20_LR3 | 1 | meld_F1_linear_seed1 | -0.8023 | +0.1149 | -1.0342 |
| meld | D20_LR3 | 42 | meld_F1_linear_seed42 | -0.6875 | -1.5709 | +0.5751 |
| meld | D30_LR1 | 0 | meld_F1_linear_seed0 | +0.0763 | -0.1533 | -0.3110 |
| meld | D30_LR1 | 1 | meld_F1_linear_seed1 | -0.1505 | +0.5747 | -1.4011 |
| meld | D30_LR1 | 42 | meld_F1_linear_seed42 | +0.1528 | -0.8429 | +2.4397 |
| meld | D30_LR2 | 0 | meld_F1_linear_seed0 | -0.1431 | +0.7663 | -1.9423 |
| meld | D30_LR2 | 1 | meld_F1_linear_seed1 | -0.1268 | +1.0728 | -1.2691 |
| meld | D30_LR2 | 42 | meld_F1_linear_seed42 | +0.1661 | +0.0383 | +0.5082 |
| meld | D30_LR3 | 0 | meld_F1_linear_seed0 | -0.5805 | +0.0766 | -1.0923 |
| meld | D30_LR3 | 1 | meld_F1_linear_seed1 | -0.7673 | +0.3831 | -1.4155 |
| meld | D30_LR3 | 42 | meld_F1_linear_seed42 | -0.2309 | -1.3793 | +2.0401 |
| meld | D40_LR1 | 0 | meld_F1_linear_seed0 | +0.1161 | +0.7663 | -2.4649 |
| meld | D40_LR1 | 1 | meld_F1_linear_seed1 | +0.1989 | +0.7280 | +0.2393 |
| meld | D40_LR1 | 42 | meld_F1_linear_seed42 | +0.6377 | +0.7663 | +0.5327 |
| meld | D40_LR2 | 0 | meld_F1_linear_seed0 | +0.0064 | +0.3448 | -0.2330 |
| meld | D40_LR2 | 1 | meld_F1_linear_seed1 | -0.1441 | +0.3065 | +0.0898 |
| meld | D40_LR2 | 42 | meld_F1_linear_seed42 | +0.2757 | +0.4215 | +0.7642 |
| meld | D40_LR3 | 0 | meld_F1_linear_seed0 | -0.0951 | +0.0383 | -0.7868 |
| meld | D40_LR3 | 1 | meld_F1_linear_seed1 | +0.0927 | +1.2261 | -0.9373 |
| meld | D40_LR3 | 42 | meld_F1_linear_seed42 | +0.3140 | +0.0766 | +1.1005 |
| iemocap | S_noL | 0 | iemocap_F1_linear_seed0 | +0.1480 | +0.3697 | -0.1358 |
| meld | S_noL | 0 | meld_D40_LR1_seed0 | +0.0711 | -0.6513 | +2.3190 |
| iemocap | S_noL | 1 | iemocap_F1_linear_seed1 | +0.3024 | +0.3697 | +0.3310 |
| meld | S_noL | 1 | meld_D40_LR1_seed1 | -0.0913 | -0.1149 | +0.1190 |
| iemocap | S_noL | 42 | iemocap_F1_linear_seed42 | -0.6720 | -0.5545 | -0.8384 |
| meld | S_noL | 42 | meld_D40_LR1_seed42 | +0.0075 | +0.0000 | +0.0111 |
| iemocap | S_L | 0 | iemocap_F1_linear_seed0 | +0.1713 | +0.1848 | +0.1563 |
| meld | S_L | 0 | meld_D40_LR1_seed0 | +0.0038 | +0.0000 | -0.0102 |
| iemocap | S_L | 1 | iemocap_F1_linear_seed1 | -0.0195 | +0.0616 | +0.0050 |
| meld | S_L | 1 | meld_D40_LR1_seed1 | -0.1048 | -0.1533 | +0.2454 |
| iemocap | S_L | 42 | iemocap_F1_linear_seed42 | -0.3294 | -0.1848 | -0.5273 |
| meld | S_L | 42 | meld_D40_LR1_seed42 | +0.0059 | +0.0000 | +0.0288 |
| iemocap | S_private | 0 | iemocap_F1_linear_seed0 | -1.0977 | -1.1091 | -1.2549 |
| meld | S_private | 0 | meld_D40_LR1_seed0 | +0.0467 | +0.1533 | +0.3988 |
| iemocap | S_private | 1 | iemocap_F1_linear_seed1 | -0.7561 | -0.8010 | -0.7287 |
| meld | S_private | 1 | meld_D40_LR1_seed1 | -0.0814 | -0.3831 | -0.5595 |
| iemocap | S_private | 42 | iemocap_F1_linear_seed42 | +0.3496 | +0.6161 | +0.3641 |
| meld | S_private | 42 | meld_D40_LR1_seed42 | -0.3108 | -0.2682 | -0.9039 |
| iemocap | R010 | 0 | iemocap_S_noL_seed0 | +0.4113 | +0.3081 | +0.5616 |
| meld | R010 | 0 | meld_S_noL_seed0 | -0.1119 | -0.1916 | -0.1096 |
| iemocap | R010 | 1 | iemocap_S_noL_seed1 | -0.5859 | -0.7394 | +0.0944 |
| meld | R010 | 1 | meld_S_noL_seed1 | +0.3980 | +0.6130 | -0.0405 |
| iemocap | R010 | 42 | iemocap_S_noL_seed42 | +0.2998 | +0.2465 | +0.5163 |
| meld | R010 | 42 | meld_S_noL_seed42 | -0.3178 | -0.6513 | +0.4359 |
| iemocap | R015 | 0 | iemocap_S_noL_seed0 | +0.3907 | +0.2465 | +0.5948 |
| meld | R015 | 0 | meld_S_noL_seed0 | +0.0490 | -0.1533 | +0.3488 |
| iemocap | R015 | 1 | iemocap_S_noL_seed1 | -0.4246 | -0.6161 | -0.2962 |
| meld | R015 | 1 | meld_S_noL_seed1 | +0.2916 | +0.0766 | +1.0600 |
| iemocap | R015 | 42 | iemocap_S_noL_seed42 | +0.2302 | +0.1848 | +0.4781 |
| meld | R015 | 42 | meld_S_noL_seed42 | -0.2418 | -0.7663 | +1.0895 |

## iemocap 每类F1

| 设置 | Seed | happiness | sadness | neutral | anger | excited | frustration |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 52.5974 | 80.3030 | 74.4246 | 68.2493 | 71.3494 | 70.6667 |
| F1_linear | 1 | 50.5119 | 79.3926 | 74.3590 | 70.8934 | 77.7409 | 69.4626 |
| F1_linear | 42 | 52.3490 | 79.1304 | 73.3509 | 67.2176 | 79.0620 | 68.5714 |
| MD0 | 0 | 50.8834 | 79.0419 | 74.7847 | 68.6327 | 73.5346 | 67.3212 |
| MD0 | 1 | 48.5294 | 80.4469 | 73.4641 | 68.7500 | 76.3819 | 65.9913 |
| MD0 | 42 | 55.5911 | 77.2321 | 73.3420 | 66.4835 | 76.1221 | 68.1761 |
| S_noL | 0 | 48.0315 | 79.9172 | 75.0000 | 69.1689 | 76.1246 | 68.5333 |
| S_noL | 1 | 51.7483 | 78.3370 | 74.4949 | 71.0059 | 78.8779 | 69.8827 |
| S_noL | 42 | 49.8246 | 78.6957 | 73.1324 | 66.4835 | 78.8871 | 67.6278 |
| S_L | 0 | 52.8053 | 80.5293 | 74.1688 | 67.6558 | 72.8597 | 70.5094 |
| S_L | 1 | 50.8834 | 78.5088 | 74.1117 | 71.0059 | 78.3607 | 69.5201 |
| S_L | 42 | 49.6454 | 79.2208 | 73.4478 | 67.0330 | 79.0244 | 68.1462 |
| S_private | 0 | 49.8316 | 80.4000 | 72.0812 | 65.3595 | 73.2743 | 69.1139 |
| S_private | 1 | 51.8771 | 78.0488 | 74.1401 | 68.4524 | 76.9492 | 68.5209 |
| S_private | 42 | 52.4715 | 78.7746 | 73.5065 | 68.5552 | 79.0924 | 69.4656 |
| R010 | 0 | 50.5576 | 80.8943 | 75.5051 | 68.6486 | 76.0757 | 68.4636 |
| R010 | 1 | 58.2822 | 80.2521 | 74.5387 | 69.0808 | 76.0000 | 66.7590 |
| R010 | 42 | 51.9031 | 79.3926 | 72.6287 | 67.0300 | 78.7582 | 68.0359 |
| R015 | 0 | 51.2635 | 80.7302 | 75.6620 | 68.6486 | 75.6477 | 68.3924 |
| R015 | 1 | 54.0373 | 79.1753 | 74.7804 | 69.9140 | 73.8404 | 70.8223 |
| R015 | 42 | 52.0833 | 78.8671 | 72.4559 | 67.2087 | 78.9560 | 67.9487 |

## meld 每类F1

| 设置 | Seed | neutral | surprise | fear | sadness | joy | disgust | anger |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F1_linear | 0 | 79.2786 | 57.4586 | 25.6410 | 42.0118 | 62.5668 | 31.9328 | 53.9386 |
| F1_linear | 1 | 78.7635 | 59.5070 | 22.6804 | 43.1818 | 64.4909 | 29.0598 | 53.0760 |
| F1_linear | 42 | 79.7503 | 59.7582 | 28.8660 | 37.6623 | 63.4640 | 17.7778 | 53.2828 |
| MD0 | 0 | 79.7579 | 58.2456 | 25.0000 | 37.8049 | 61.9423 | 31.5789 | 54.2657 |
| MD0 | 1 | 78.9206 | 58.4392 | 26.9663 | 42.5876 | 62.7451 | 28.3465 | 51.8421 |
| MD0 | 42 | 78.7593 | 57.6687 | 22.9167 | 41.5954 | 64.1646 | 32.5926 | 55.1546 |
| D20_LR1 | 0 | 79.1634 | 56.8254 | 23.0769 | 41.5430 | 64.4025 | 30.2521 | 53.9230 |
| D20_LR1 | 1 | 79.0551 | 59.0832 | 16.2162 | 42.7027 | 63.0273 | 33.0579 | 54.1667 |
| D20_LR1 | 42 | 78.9329 | 58.2375 | 25.9259 | 42.1918 | 63.5561 | 35.4839 | 54.5455 |
| D20_LR2 | 0 | 79.8249 | 57.0962 | 11.5942 | 36.4865 | 61.8799 | 31.4815 | 53.2695 |
| D20_LR2 | 1 | 79.3602 | 59.1497 | 17.3913 | 37.0130 | 64.5235 | 25.4902 | 54.6230 |
| D20_LR2 | 42 | 79.4343 | 58.1633 | 27.3504 | 38.4615 | 62.9012 | 21.7391 | 53.6232 |
| D20_LR3 | 0 | 78.6898 | 56.3601 | 24.0000 | 38.6905 | 65.8169 | 20.4545 | 54.1953 |
| D20_LR3 | 1 | 78.8710 | 58.8435 | 18.4211 | 35.3698 | 62.3348 | 36.0656 | 53.6145 |
| D20_LR3 | 42 | 78.0975 | 57.6577 | 21.9512 | 42.1978 | 63.5468 | 29.4574 | 51.6788 |
| D30_LR1 | 0 | 78.9284 | 57.0481 | 24.1758 | 44.0771 | 64.1089 | 28.3019 | 54.0107 |
| D30_LR1 | 1 | 79.1764 | 58.5366 | 14.2857 | 42.3913 | 63.9303 | 29.0598 | 53.5714 |
| D30_LR1 | 42 | 78.5886 | 58.5278 | 26.9231 | 42.8928 | 63.6248 | 33.5878 | 53.4946 |
| D30_LR2 | 0 | 79.7868 | 58.2143 | 23.2558 | 37.0130 | 65.2273 | 23.4043 | 52.3308 |
| D30_LR2 | 1 | 79.5126 | 59.1150 | 18.6667 | 38.5757 | 64.5161 | 28.3019 | 53.1882 |
| D30_LR2 | 42 | 79.6101 | 59.0444 | 27.4510 | 38.9937 | 63.8570 | 21.2766 | 53.8860 |
| D30_LR3 | 0 | 79.5683 | 56.3574 | 25.4902 | 36.6972 | 62.4833 | 31.8584 | 52.7273 |
| D30_LR3 | 1 | 78.7995 | 58.5635 | 20.0000 | 37.1336 | 63.0045 | 29.8246 | 53.5252 |
| D30_LR3 | 42 | 77.6461 | 57.7778 | 26.0870 | 44.0000 | 64.1827 | 31.2500 | 53.8988 |
| D40_LR1 | 0 | 79.6917 | 57.1429 | 17.7215 | 40.3670 | 65.7831 | 20.6897 | 54.1779 |
| D40_LR1 | 1 | 79.5190 | 58.3942 | 24.4444 | 42.6136 | 62.9012 | 30.0885 | 54.4737 |
| D40_LR1 | 42 | 79.6318 | 59.5194 | 14.9254 | 39.5062 | 65.1341 | 30.3571 | 55.2163 |
| D40_LR2 | 0 | 79.7425 | 57.1918 | 24.1758 | 39.5349 | 60.7764 | 33.8462 | 55.9297 |
| D40_LR2 | 1 | 79.0443 | 58.1481 | 28.8889 | 42.4069 | 63.1179 | 25.9259 | 53.8559 |
| D40_LR2 | 42 | 79.7848 | 59.4690 | 26.8041 | 36.5449 | 64.5729 | 25.0000 | 53.7353 |
| D40_LR3 | 0 | 78.8788 | 56.9892 | 14.7059 | 44.7368 | 64.9724 | 35.5556 | 51.4821 |
| D40_LR3 | 1 | 79.5576 | 58.9928 | 19.7183 | 38.9222 | 64.8019 | 28.0702 | 54.1353 |
| D40_LR3 | 42 | 79.7203 | 59.5318 | 28.8136 | 40.1163 | 63.2111 | 23.1579 | 53.7143 |
| S_noL | 0 | 78.8408 | 56.9444 | 23.2558 | 44.2529 | 64.5320 | 29.4118 | 54.5689 |
| S_noL | 1 | 79.4723 | 58.3942 | 26.3736 | 42.3729 | 62.5483 | 29.8246 | 54.2819 |
| S_noL | 42 | 79.6318 | 59.6296 | 14.9254 | 39.5062 | 65.1282 | 30.3571 | 55.1899 |
| S_L | 0 | 79.7224 | 57.0410 | 17.7215 | 40.3670 | 65.7831 | 20.6897 | 54.1779 |
| S_L | 1 | 79.4255 | 58.3942 | 26.3736 | 42.1348 | 62.6289 | 31.0345 | 54.1612 |
| S_L | 42 | 79.5856 | 59.6296 | 14.9254 | 39.5062 | 65.0448 | 30.3571 | 55.4430 |
| S_private | 0 | 79.7430 | 57.7281 | 16.4384 | 40.5634 | 65.6398 | 25.0000 | 53.2526 |
| S_private | 1 | 78.7097 | 59.5601 | 21.1765 | 43.8356 | 65.2963 | 26.4151 | 53.5248 |
| S_private | 42 | 79.5699 | 59.0826 | 12.3077 | 39.3846 | 64.7428 | 28.0702 | 54.8052 |
| R010 | 0 | 79.4049 | 55.5133 | 25.0000 | 41.5205 | 64.6075 | 31.2057 | 53.7879 |
| R010 | 1 | 79.9538 | 58.7219 | 21.3333 | 41.6901 | 64.4836 | 33.3333 | 53.4682 |
| R010 | 42 | 79.1602 | 58.8235 | 18.9189 | 39.5137 | 64.9616 | 31.4961 | 54.5455 |
| R015 | 0 | 79.4488 | 55.8317 | 26.0870 | 41.8605 | 64.6154 | 32.4324 | 53.9723 |
| R015 | 1 | 79.0016 | 59.0985 | 26.3158 | 42.0118 | 63.7126 | 35.0877 | 55.4598 |
| R015 | 42 | 79.7022 | 58.7849 | 25.5814 | 41.5512 | 64.1509 | 30.0000 | 52.2238 |

按用户指定Test选轮及完整3seed选配置，属于探索性对照。Private S改变原TAV交互，不称为初始等价增量。S_noL/S_L用于容量与时间轨道对照；不把跨模态输入删除差值解释为已证明的M污染。全部选中配方、源代码、失败/缺失及逐类差值保存在JSON。


精简结果与解释见 [ANALYSIS.md](ANALYSIS.md)。63/63、4050epochs已完成，全部精确重载与独立审计通过，见final_audit.json。
