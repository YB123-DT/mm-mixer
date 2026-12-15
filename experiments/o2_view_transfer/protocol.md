# Does a second teacher input view change the errors a single causal O2 student makes?

Start with frozen validation-selected M3ED CE teachers. Feature sets 1 and 4 share utterances, text, visual, speaker and label arrays. They differ in audio features and audio projection width. Use the three original TAV seeds and the three independently trained TV seeds of the corresponding width. Checkpoint choices come from the original runs. Inference for the student always uses all available inputs. No human vote targets, additional encoders, future turns or test-time teacher.

First replay the reference and audit the fixed equal average of the TAV and TV ensembles on validation and test. The ensemble is a diagnostic, not the student's score. Report flips from full-view to mixture, including changes on samples where all TAV teachers are right or all are wrong. A switch between two incorrect classes contributes neither a correction nor a loss.

Then fit fresh students (0, 1, 42) for 50 epochs under the existing pure KL protocol at temperature 1. Fix these two comparisons before student training.

- mix: half the three TAV probabilities and half the three TV probabilities averaged within each group. The main comparison is to a single student of three TAV teachers. Use both f4 and f1, including the less favorable f1 teacher comparison.
- mask: identical three full teachers as the reference, subject the student to an additional 30% chance per eligible training utterance to lose audio. Retain at least one valid input. Use a separate random stream. Both feature sets use the same rule. No combination with mix.

Use validation-selected test WF1 for checkpoint comparability and also give the archived convention of per-seed test peaks for exploration. A peak is not an independent evaluation. No sweeps of the mixing weights, masks, thresholds, temperatures, or seeds. Analyze all runs. Test-set flips are used for interpretation only. These experiments were motivated by exploratory observations on these same datasets.
