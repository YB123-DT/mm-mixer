# Emotion recognition, sentiment analysis and ensemble distillation

Screened from abstracts and paper pages. Six conversational emotion studies, three sentiment studies and two adjacent studies. Training protocols have not been fully audited.

1. [CMPD · Knowledge-Based Systems 2026](https://doi.org/10.1016/j.knosys.2026.117114) — Kendall rank agreement selects bidirectional transfer between modality proxies. Closest filtering comparison.
2. [Multi-stage and Multi-target KD · ICME 2025](https://doi.org/10.1109/ICME59968.2025.11208939) — Transfers soft labels and utterance representations across stages plus shared and private features. Compare with same-stage seed diversity.
3. [SDT · IEEE TMM](https://ieeexplore.ieee.org/abstract/document/10109845/) — Supervises modality branches with hard labels and fused predictions. Internal self-distillation control.
4. [DualDistill · ICT Express 2026](https://doi.org/10.1016/j.icte.2026.04.004) — EMA self-distillation strengthens text before transfer to audio and vision. Assumes a text-led direction.
5. [Emotion Recognition in Multi-Speaker Conversations · Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.212/) — Transfers text knowledge to audio and vision alongside speaker identification and fusion changes. Overall gains cannot isolate KD.
6. [CoRe-KD · AACL 2026](https://aclanthology.org/2026.aacl-long.76/) — Full-view teacher provides predictions, fused and modality states under missing or conflicting observations. Useful intervention design.
7. [CorrKD · CVPR 2024](https://arxiv.org/abs/2404.16456) — Missing-modality sentiment analysis transfers sample relations, class prototypes and disentangled responses.
8. [MUKDF](https://doi.org/10.1007/s40747-025-02135-w) — Contrastive feature transfer and representation alignment under random modality loss.
9. [MMSLF · NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/aae27ae30e303bfc93e4251f3ab530ad-Abstract-Conference.html) — An MLLM supplies contextual prompts for alignment and prediction supervision, introducing external knowledge.
10. [AMRD · arXiv 2026](https://arxiv.org/abs/2607.25289) — Speech emotion recognition uses batch-level teacher reliability and relational targets. Different input setting.
11. [Agree to Disagree · NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/91c77393975889bd08f301c9e13a44b7-Abstract.html) — General ensemble KD already accounts for disagreement through gradient-based multi-objective weighting.

[O2 audit](../../results/o2_kd_extended/pure/README.md) shows more net corrections on disputed examples. The teachers also supply the baseline, so unanimous correct cases have no room to improve. Within matched vote counts, classes and difficulty, test whether differences in responses to audio or visual removal predict student gains. Test peaks are exploratory. This screen cannot establish novelty.
