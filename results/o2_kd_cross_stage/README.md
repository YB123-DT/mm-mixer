# Fixed O2 teacher stages across datasets

Run on biggpu under /data2/yb/multimodalERC/O2_KDStageCross_20261214. Use archived code and base from O2_KDHigh_20261213/meld and the sibling O2_M3ED_20261213 configs. The s0 Python environment, host GPUs 0,1,3 by UUID, tmux stageCT and stageCS, logs teachers.log and students.log, source hashes, raw logits, checkpoints and configs are recorded on the server.

    bash experiments/o2_seedkd/cross_jobs.sh "meld 0" "f1 0" "f4 0" > teachers.log 2>&1
    echo $? > teacher_exit
    bash experiments/o2_seedkd/cross_students.sh > students.log 2>&1

Each seed (0, 1, 42) yields one CE teacher trajectory. Each student starts afresh, receives the mean of three softmax distributions from one fixed teacher epoch and uses pure KL at temperature 1. All endpoints use 50 epochs with cosine decay, AdamW at 6.25e-5, 32 dialogues per batch, gradient clipping at 1. MELD retains the merged 11,098 training utterances. M3ED uses 17,427 training utterances with two different audio features. Each student and the CE reference are scored at epoch 50. The M3ED validation set is not used to select epochs here. Compare with ../o2_kd_stages at matched fractions of its 100 epochs. The fractions do not equalize optimizer steps across datasets.

Mean WF1, sample SD, ACC and training disagreement are percentages. Individual evaluation metrics and true probability are fractions. Entropy and JS use natural logarithms. The logit gap averages individual top-two differences. JS equals the entropy of the ensemble minus mean individual entropy. Report all five stages. Observed maxima on test data are exploratory.

## Related work

- [Cho and Hariharan, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/papers/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.pdf) studied stopping teacher training early.
- [Jin et al., ICCV 2019](https://arxiv.org/abs/1904.09149) taught students through a sequence of teacher checkpoints. Each student here uses one fixed stage.
- [Du et al., NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/91c77393975889bd08f301c9e13a44b7-Abstract.html) used gradient diversity to resolve teacher disagreements. This analysis measures predictive JS only.
- [Wang et al., NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/03e0712bf85ebe7cec4f1a7fc53216c9-Abstract.html) compared intermediate and converged teachers and developed checkpoint selection using mutual information. These ideas have prior art.
