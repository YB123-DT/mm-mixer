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

## Decomposition

To test whether any gain from votes is driven by transfer of full annotation vectors, human is normalized votes alone, amount copies the mixture's true-class mass and uses the teacher's relative rivals, identity does the converse, and permute reassigns normalized votes within class and confidence bins. Pair only changes the teacher's leading rival against the annotated label, smooth transfers the class-average mixture ambiguity to teacher alternatives, bounded caps amount to keep the annotated label at least tied for first, and overlap interpolates the competing distributions using their Hellinger affinity. The student input is unchanged. Use the same folds, all controls at seed 0, with paired multi-seed confirmation of direct mechanisms and promising candidates. Do not label normalized votes or simple mixtures as novel.

## Reciprocal confusion without votes

The permutation control motivates separating an instance-specific teacher target from a cross-dialogue reference. For a training example labeled y, let u be its teacher distribution after removing y and renormalizing. For each class a, compute B[a,:] as mean u for label a in the training dialogs excluding the entire current dialog. Set s[k]=B[y,k] B[k,y] (return) or s[k]=u[k] B[k,y] (local). This is the probability of a two-step walk y to k to y via k. The reference places half of each returning walk's weight on k, and all remaining weight on y. The training target is half the reference plus half the original teacher q. No human annotations beyond the main label, dev or test statistics, or new inference parameters.

Directed and flat preserve the total reference uncertainty of return but distribute it to the outgoing row or uniformly. Centroid uses mean q from other dialogues of the same class. Peer replaces its conditional rivals by B[y]. Cehalf averages q with one-hot. Crowd replaces the reference by the same-label mean normalized votes from other training dialogues and requires extra annotations. The main comparisons are return and local versus ordinary KD, cehalf and the corresponding controls. Screen all four held-out training sessions and confirm both main comparisons and controls across all seeds. Positive gains on three or more fold averages motivate checking the frozen full recipe. This is exploratory development.

## Full confirmation of annotation treatments

Freeze the main extra-annotation comparison as identity (change only rival shares). Include ordinary KD, amount, votes, human, permute and crowd to distinguish label supervision, utterance pairing and class-level regularization. In the plain-label family retain centroid and cehalf as direct controls, with return, directed and flat separating the roles of class-dependent uncertainty and specific rivals. These roles were chosen on internal development results, before obtaining full scores. Compare within settings, without retuning on test peaks. Keep the original three seeds.

## Which training signal does the student need?

The primary control for identity holds q[y] fixed and permutes annotation rows only within (y, floor(20 q[y])) bins (unaligned). Classonly supplies a leave-dialogue-out estimate of typical rival votes for y. Equal normalizes model and human candidate distributions separately before averaging. Randomize permutes non-target coordinates within each individual vote vector. All preserve q[y]. Test whether utterance-specific rival evidence is necessary and whether normalization matters.

Panel uses three O2 models trained on normalized votes as teachers. Panelfull averages these teachers with votes. Panelmix averages them with the original teachers. Panelid preserves the vote-trained teacher mean on y and combines rival masses with votes. Panelcross preserves the original teachers on y and combines rival masses with vote-trained teachers. The latter two need the panel caches. Panelmix and panelcross require six networks at target creation. All get one fresh student at inference. Ineligible rows use the archived CE-teacher mean. These controls test the source of supervision and do not isolate a new architecture.

Compare on the four internal IEMOCAP development sessions and M3ED④ validation split using all three seeds. Use development evidence for any later recipe. Keep the ordinary peak report separately from validation. The training-only panel cache for the full historical IEMOCAP comparison inherits its test-selected teacher checkpoints.

## Fixed three-teacher budget

The original human targets retain the teacher mean on 52 IEMOCAP examples with no reliable annotation mapping. Replace this fallback with the CSS training class only, even in the four internal folds. Refit the vote-trained models without reading CE predictions into any target. Check that changing CE predictions leaves every such target bitwise identical. The M3ED④ training set has complete annotations, so reuse its already verified vote-trained models after checking equality on every target.

Compare the mean of three CE teachers with the mean of three vote-trained teachers. For the mixed experiments choose one CE model and two vote-trained models, or two CE models and one vote-trained model. Give each family half of the probability mass. Include all three choices for the singleton seed in each direction. Each family shares the same three training seeds (0, 1, 42) and each three-teacher composition includes each seed exactly once. Each composition is held fixed across student seeds. The primary comparisons are the average over all six compositions and the two family allocations averaged over singleton seeds. Do not select the best composition. Six teachers with no fallback provide the full reference. Also test simple training on half hard label and half normalized vote counts without any teacher. All held-out scoring stays separate from training labels. There is no test vote access. This is exploratory work that follows earlier results.
