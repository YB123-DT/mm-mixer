# M3ED independent audio controls

Run on biggpu in /data2/yb/multimodalERC/O2_M3ED_Audio_20261214, tmux m3audio, launch.log. Link original to O2_M3ED_20261213 and run bash experiments/o2_m3ed/audio.sh in a fresh working directory. Per-run configurations, environment versions, source hashes, logs and validation checkpoints remain on the server.

All 990 dialogues matched exactly in loaded text, visual features, speakers and labels across files 1 and 4. Neither file contained missing audio by the model threshold. T1 uses the first file. TV1 and TV4 retain the respective unused audio projection widths to match initialization with their TAV controls. Inactive inputs are zeroed before training and evaluation. All runs use CE, seeds 0/1/42 and 50 epochs.

In audio.json wf1 is test WF1 at the validation optimum. Peak is exploratory only. For TAV compare weight 0 in ../peak/peaks.json and ../peak/f4.json using val_selected and wf1 respectively.
