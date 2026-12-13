# Do direct cross-time cross-modal edges help?

[Protocol](../../experiments/o2_joint_ml/README.md) · [Prior work](../../experiments/o2_joint_ml/literature.md) · [IEMOCAP](iemocap.csv) · [MELD](meld.csv) · [Inference interventions](interventions.csv)

|Dataset|Mode|Test peak WF1 mean ± sample SD|Final ten epochs mean|
|---|---|---:|---:|
|IEMOCAP|J0 O2|71.837 ± 0.195|68.561|
|IEMOCAP|J1 joint|71.354 ± 0.468|68.891|
|IEMOCAP|J2 restricted|70.929 ± 0.286|66.986|
|MELD|J0 O2|66.355 ± 0.105|65.322|
|MELD|J1 joint|66.297 ± 0.176|65.039|
|MELD|J2 restricted|66.250 ± 0.042|65.098|

J1 beat J2 in 3/3 IEMOCAP and 2/3 MELD peaks. J0 had the highest mean peaks. The IEMOCAP J1 vs J0 ordering reverses for the final ten epochs. Removing first-layer direct edges from frozen J1 lowered scores in all six runs. This supports reliance within J1, without establishing that serial factorization limits O2 performance. J1/J2 have 132,114 fewer parameters than J0. Treat peak numbers as exploratory.

Runs on biggpu /data2/yb/multimodalERC/MM_Mixer_O2JointML_20261213, s0 environment, python -u launch.py PID 110147. See jobs.txt for GPU UUIDs and PIDs, logs/<tag>.log on the server. 12 new runs replayed exactly, 6 original O2 references in ../dialogue_css_block_order_20261211. Inference interventions used python intervene.py on CPU.
