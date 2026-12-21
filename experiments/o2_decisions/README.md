# Decisions from exchange diagnostics

Retrospective, frozen checkpoints from ../o2_cross_pair. No retraining. Private caches required to run run.py from the repository root. summarize.py regenerates results.txt from aggregate CSVs. All percentages average checkpoints equally where applicable, not independent replications. No raw predictions or annotations in Git.

## Practical use

Run python experiments/o2_decisions/queue_pairs.py input.npz queue.csv --budget 50. Supply full and single probabilities p,s [N,C], primary y [N], lengths [D] and optional dialogue ids [D]. Rows follow concatenated dialogue order. Output uses one-based turn offsets within the processed dialogue and zero-based class IDs. Queue generation uses no secondary annotations. To avoid anchoring reviewers, show the two source exchanges without predicted rivals first, record independent alternatives, then compare to the predictions.

Given primary annotations, match noninitial turns across dialogues on label, isolated rival and isolated TV <= .05. Require distinct full rivals. Rank by mean original minus exchanged rival probability across the two turns, greedily forbid reused turns. This prediction-only proxy differs from the human exchange statistic. For 50 pairs per checkpoint, strict success requires both original rivals receive votes and neither exchanged rival does. Compare against the same candidate pool sorted by summed entropy, summed original rival probabilities or random order (10 draws). No preselection on secondary votes. audit.csv also gives both original hits and mean human exchange advantage. This exploratory queue tests retrieval of contrasting cases, not whether history caused human judgments. Stronger evidence than simple confidence remains limited.

## Alternatives tested

The pools include 8 IEMOCAP and 12 M3ED feature-4 checkpoints, excluding CDCP for independent matching. Use 100 repeated disjoint dialogue half-splits (seed 1221). Splits overlap across repetitions. Archived test selection, especially on IEMOCAP, precludes prospective claims. These are retrospective checks, not fresh evaluation sets.

* selection.csv selects among checkpoints within 0.5 WF1 points of the best calibration score. Compare WF1, direct secondary hit, minimum JS to normalized in-vocabulary vote counts, full exchange or full minus single exchange using each of three CDCP single-view references. Score the other half on WF1, direct hit among turns with alternatives, JS in nats times 100, and disputed-turn accuracy.
* annotation.csv uses a positive own-model exchange advantage on correctly classified calibration pairs to enable full history for secondary suggestion. Compare always single, always full and choosing on direct calibration hit. The primary label is supplied. Only turns with secondary votes count towards hit.
* review.csv ranks individual noninitial turns for a second opinion at 10/20 percent budgets on the first 20 held halves. Pair gap averages model exchange margins against predicted-label peers in the unlabelled batch (including calibration inputs, no labels); zero if unmatched. Other policies use per-turn predictions. Base and precision count any in-vocabulary alternative vote. This is a proxy for disagreement, particularly under multi-label annotation. No human time savings measured.
