# Ses05 Test Peak comparison

Exploratory only. All hyperparameters and epochs were selected by Ses05 test WF1. No internal dev split. The downstream O2 model is causal. See [protocol](../../experiments/o2_kdtune/README.md), [paired results](summary.csv), [all 66 runs](scores.csv) and [search](steps.json).

On biggpu in /data2/yb/multimodalERC/MM_Mixer_O2KDTune_20261213 the command was python -u launch.py with the s0 environment. See jobs.txt for GPU identifiers and PIDs. Each new run used logs/<tag>.log. Six original runs were imported from MM_Mixer_O2CSSKD_Ses05_20261213. All 60 new and six original runs have strict reload checks.

At LR 0.0003, dropout 0.5 and modality dropout 0.1, CE peaked at 71.953 over 100 epochs and full KD at 71.946 over 50 epochs. At 50 epochs, available-only KL scored 71.988 compared with CE at 71.877. Its paired differences were -0.42, -0.55 and +1.31 percentage points. The gain is inconsistent across seeds.
