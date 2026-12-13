# Ses05 种子 42–45 复核

[逐类分数](scores.csv) · [汇总](summary.csv) · [脚本](../../experiments/o2_csskd_seeds) · [原始实验](../o2_csskd_ses05/README.md)

固定原因果 O2 和 CSS 蒸馏训练方案。42 复用，43–45 新训练，九次运行各 100 轮且均重载验证。括号为达到最高测试 WF1 的首个 epoch，仅用于复查历史口径。平均值及样本标准差由未舍入值计算。该测试集反复使用，逐轮取峰值偏乐观。

|种子|O2|Soft KD|Soft KD + PGM|
|---|---:|---:|---:|
|42|71.69 (14)|72.29 (18)|72.39 (23)|
|43|71.76 (27)|70.64 (21)|70.81 (12)|
|44|70.89 (20)|70.95 (22)|71.34 (33)|
|45|71.49 (20)|72.20 (26)|71.27 (16)|
|四种子均值 ± SD|71.46 ± 0.40|71.52 ± 0.85|71.45 ± 0.67|
|仅新增三种子均值|71.38|71.26|71.14|
|四种子固定第20轮均值|70.59|70.14|70.18|

软蒸馏相对 O2 的峰值均值高 0.061 个百分点，PGM 低 0.007。新增三种子上两者都没有提高均值。仅凭这四个种子无法确认稳定提升。

biggpu 路径 /data2/yb/multimodalERC/MM_Mixer_O2CSSKD_Ses05_20261213_434445，父提交 ea5b411。用 s0 Python 在空目录运行仓库中 experiments/o2_csskd_seeds/prepare_seeds.py 生成运行脚本，保留原实验同级依赖。依次运行 python setup.py、CUDA_VISIBLE_DEVICES="" python check.py、nohup python -u launch.py >jobs.txt 2>&1 </dev/null &。宿主机 GPU 0–3 按 UUID 核验，进程 3880366，日志 logs/。同步轻量记录后在仓库根运行 python experiments/o2_csskd_seeds/report.py，核验各配置与同方案种子 42 的模型、数据、代码摘要和超参一致。
