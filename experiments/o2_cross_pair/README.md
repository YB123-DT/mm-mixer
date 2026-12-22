# Cross-model paired exchange, v112 follow-up

No training. On biggpu the 14 baseline checkpoints in weights.txt were evaluated in CrossPair1221 with bash run.sh (GPU 2, PID 3565200; GPU 6 failed initialization before inference). The columns record dataset, model, seed, full WF1, max first-turn probability discrepancy, source and SHA256. M3ED uses official feature set 4 and the validation-selected checkpoints. For IEMOCAP, SDT and text-only DialogueRNN use one available archived checkpoint each. No initialized CSS surrogate. Comparisons describe the specific checkpoints, not paper-wide baseline averages.

Run OPENBLAS_NUM_THREADS=1 python experiments/o2_cross_pair/score.py from the repository root with the private baseline exports in ../mm_cross1221 and the existing O2 caches used by o2_rival_pairing/human_student.py. Each full/single probability pair preserves upstream features. Single means length-one downstream input. Align dialogues and verify label sequences, lengths and first-turn probabilities. Only aggregate results are shared.

All pairs are ordered, cross-dialogue, same primary annotation, matched on the single-turn top alternative and TV <= .05. Use noninitial turns with a human alternative. Full and single scores are original minus swapped support, in pp. Gain is the paired difference before rounding. WF1 uses all test turns. direct_hit is full rival human hit rate on all annotated noninitial eligible turns before pairing.
- own uses the evaluated model for matching, requires correct primary prediction in both conditions and uses human votes. Single is algebraically zero. Never rank these rows across models.
- shared_42 uses CDCP seed 42 for matching only. There is no model-dependent correctness filter. The evaluated model supplies rivals and human votes judge. Other reference suffixes use CDCP seeds 0/1 or SDT (archive or seed 42). Exclude the reference checkpoint from scoring. CDCP rows can retain same-family bias.
- judge_42 and related rows fix the reference full rivals and evaluate model support using its own top alternative, following Eq. 14. These measure reference fidelity. They cannot establish human agreement.
- own_seed and shared_seed give individual runs (shared_seed uses reference 42). Each pooled estimate averages checkpoint scores. Use 3000 paired dialogue bootstrap samples with product multiplicities, RNG seed 42. Intervals condition on the checkpoints, unadjusted. interaction.csv reports shared human gain KD minus CE. All eight intervals include zero.

Human advantage is detectable without distillation, but gain depends on reference choice. Large gains need not imply high absolute accuracy. No test of prospective checkpoint selection or non-ERC generality.

## Frozen language models and history retrieval

- [Proxy judges](proxy.txt) compare model-based scores with human judgments. See [rank comparisons](proxy_rank.csv) and [all-turn comparisons](proxy_rank_all.csv).
- [Label scoring](names.txt) and [decoding](decode.txt) compare text-only zero-shot predictions. [Pair scores](decode_pair.csv) include G2, the summed log probability of the complete emotion name.
- [Retrieval protocol](retrieval.txt), [scores](retrieval.csv), [paired differences](retrieval_deltas.csv) and [post hoc controls](retrieval_fixed.csv) compare recent, random, semantic and emotion-based retrieval with a five-turn budget. Full history and reply alone provide additional controls.

On the shared Table 4 pairs, full history improved Qwen's IEMOCAP human pairing advantage by 5.47 points over recent history (95% interval 1.48 to 10.36). On M3ED f4, emotion-based retrieval reduced this advantage by 6.49 points relative to recent history (interval −10.07 to −3.44). The corresponding overall WF1 differences were −1.25 and +0.32 points, both with intervals spanning zero. These comparisons measure inference behavior. They do not establish effects on student training.

The scoring scripts require private predictions and annotation files. Only aggregate results are included.

### Counterfactual student gradients

Run `OPENBLAS_NUM_THREADS=1 python experiments/o2_cross_pair/retrieve_gradient.py` with the same private exports. [Results](retrieval_gradient.csv) use test turns with more than five prior turns. Fix the annotated class probability to the three CE models' mean and allocate the remaining mass by softmax over Qwen G2 non-target scores. At T=1, changing the retrieval policy changes the student logit gradient by q_recent minus q_policy at any fixed student prediction. Report mean half L1 change times 100 and leading rival flips on all eligible turns. On turns with secondary votes, report the change in target mass assigned to any human alternative, with 3,000 dialogue bootstrap draws (seed 42). This is a direct mass comparison without pair matching. No test labels enter training. Parameter updates and student WF1 are unmeasured.

### Retrieval selection on held-out dialogues

Run `python -m experiments.o2_cross_pair.retrieval_choice` from the repo root with the above retrieval caches and the private inputs of o2_method_choice. [Results](retrieval_choice.csv) average 100 random dialogue halves scored in both directions (seed 42). Each side forms its own pairs using CDCP 42. No pair crosses halves. Choose one of four five-turn policies on one side, evaluate it on the other. The final four columns count choices. Ties follow column order. Random retrieval uses one fixed draw. The overlapping splits are descriptive, not 200 independent trials.

WF1 covers all turns in scope. Matched WF1 counts each paired turn once. Human hit counts eligible noninitial turns with at least one secondary vote supporting the predicted rival among all eligible noninitial turns with a secondary vote. PA uses ordered pairs. The choice scope requires over five preceding turns. The exploratory within_0.5_PA rule maximizes PA within 0.5 points of the highest WF1. All full-sample metrics except human hit are checked against retrieval.csv.

On M3ED f4, PA selection improves matched WF1 over WF1 selection but rarely differs from always taking recent turns. On IEMOCAP it often selects random retrieval and reduces both WF1 measures. Neither result establishes a universal selection rule.

### Random-history negative control on IEMOCAP

Run null_history.sh in a fresh sibling of PairRetrieve1222 on biggpu. Archived runs in PairNull1222 used GPU 2 (42,0) and 7 (1). Seed 0 was retried on 2 after GPU 6 initialization failed. Base b7088fc, original frozen Qwen and prompt. Copy each seed's private null.npz into ../mm_null1222/{seed}/ and run python -m experiments.o2_cross_pair.null_score from the repository root.

[Results](null_scores.csv) average scores across retrieval draws, not model seeds. Seed 42 reuses verified random indices. Cross reassigns the identical multiset of five-turn histories across dialogues within target speaker marker. Other dialogues can share topics. Choice restricts both pair endpoints and WF1 to turns with more than five predecessors. All retains the common short prefixes. Own and swapped are pair-weighted human hits. Turn-balanced PA weights each source turn equally. Intervals apply only to ordinary PA, conditional on the realized histories and fixed pairs, with 3000 paired target-dialogue bootstrap draws. Same-dialogue random beats transplanted context, but its lead over recent changes sign with turn weighting.

### Weighting sensitivity

Run `OPENBLAS_NUM_THREADS=1 python -m experiments.o2_cross_pair.weight_audit` from repository root with the above caches and mm_probe_1218. [Audit](weight_audit.csv) compares unit pair weights, inverse recipient degree and the average inverse degree of both endpoints. Only the first and last preserve reverse-edge equality. The last does not give every turn equal total weight. For a deliberately adversarial class-only judge, choose the class with largest weighted original-minus-swapped frequency per primary label. On all recent-history pairs its PA is 1.885 on IEMOCAP and 0.614 on M3ED f4 with recipient weighting, zero under either symmetric rule.

Interaction means full minus reply. Intervals use 3000 paired dialogue bootstrap draws with fixed degrees. Teacher_KD-CE uses pooled three-rotation teacher fidelity contrasts, other model rows use human votes and CDCP 42 matching. For random3_vs rows the two columns instead compare three-draw within-dialogue random retrieval against the named comparator on long prefixes. In retrieval_choice.csv the extra selectors change only selection weights, recomputed on each half. Evaluation PA keeps the original pair weights. Random retrieval there uses seed 42 throughout.
