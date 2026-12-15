# Training-only annotation and rival supervision

We compare ordinary KD with five fixed student targets in IEMOCAP sessions 1–4. Hold one session out at a time. Each three-seed teacher ensemble is frozen at the archived validation peak for that split. The student never trains on the held-out session. The same split is used for selecting teacher and student checkpoints, so this is internal method screening. Do not use Session 5 to select the recipe. First run seed 0 across all folds, then check promising treatments and their controls with 1 and 42. Report all screened results. Use the mean WF1 across four development peaks and paired fold differences. Seek a positive mean and at least three favorable folds before full confirmation. M3ED④ uses movie-disjoint train/validation/test and no dev/test votes in its training targets.

Each training utterance has a single official class y, a three-teacher probability mean q and, when available, h (fraction of raters who selected each class). Raters can select multiple classes. h is not a categorical distribution. In-vocabulary votes are used and the 52 IEMOCAP training utterances coded xxx are kept at q. The first four folds only use annotation information for their three training sessions. The initial audit compares actual endorsement against the expectation from random assignment in each true-label and confidence stratum.

- mean uses q.
- votes averages q with normalized in-vocabulary annotation counts.
- veto moves the minimum mass from the top teacher error to y for the pair to tie, only when no rater selected that error.
- lift reweights q by exp(3 log(2) times the deviation of h from the class mean), then normalizes.
- balance changes only the competing classes, preserving per-utterance true probability and aggregate probability for every ordered class pair. Within the group with the same label use iterative proportional fitting on the non-target entries of q multiplied by exp(3 log(2) h).
- shuffled repeats balance with annotation rows permuted within true label and 0.05 teacher confidence bins.

Training annotations supply extra information. Improvements under access to individual raters must be compared to a direct multi-annotation baseline and disclosed separately. Store only aggregate results and scripts in version control.
