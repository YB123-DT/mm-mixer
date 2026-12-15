# Fixed-budget teacher substitution

Each student learns the arithmetic mean of three train-only probability vectors with equal weights, T = 1 and KD weight 1. Keep TAV seeds 0 and 1 from O2_Redundancy_20261215, verify both checkpoint hashes and replace seed 42 with a TV, AV or TA teacher. Reuse TV from O2_CSSViews_20261215 or O2_M3ED_Audio_20261214. Each specialist omits the same stream throughout training and prediction. Students use all available streams with the original causal O2 recipe. Student seeds 0, 1 and 42 share a teacher set. The replacement seed is fixed, so specialist training variance is not measured.

See results/o2_view_transfer/*_view_seeds.csv (peak, mean) for all-TAV controls. IEMOCAP Session 5 and MELD train+dev use exploratory test selection. M3ED f1/f4 use validation-selected teachers and record both validation-selected student results and exploratory test peaks. The two M3ED feature sets share dialogues. Extra labels and test predictions never enter soft target construction.

Run on biggpu from /data2/yb/multimodalERC/O2_ThreeViews_20261215 with run_gain.py from ../o2_gainkd, the archived experiments package and env.sh from O2_GainKD_20261215. Run three.py DATA VIEW check on CPU for every combination, then three.py DATA tv teacher on CPU for cached TV teachers. The following tmux lanes log PIDs, timestamps and device UUIDs in A.queue to D.queue. Check snapshot.sha, JOB.log, JOB/job.json and JOB/verified before reporting results.

    bash lane.sh 6 iemocap_av f4_av f1_av
    bash lane.sh 6 meld_av iemocap_ta f1_ta
    bash lane.sh 7 f4_tv f1_tv meld_ta
    bash lane.sh 6 iemocap_tv meld_tv f4_ta
