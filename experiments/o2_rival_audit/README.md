# Student rival audit

biggpu CPU, /data2/yb/multimodalERC/O2_RivalAudit_1217. Run audit.py separately for iemocap, meld, f1, f4 with PYTHONPATH=../O2_KDViews_20261214 and the s0 Python environment. Uses experiments/o2_seedkd/views.py. English models selected at test WF1 peak, M3ED at validation peak. Descriptive diagnostics only, no training trajectories. The three students share the same three teachers.

Each rival maximizes non-label probability, using the mean probability for teachers. conf_error requires student confidence >= 0.75. slot_agree requires the same largest positive slot contribution to y versus the student rival across all teachers. Slots are post-mixing and cannot identify raw modality effects. agree_correct also requires teacher mean top-1 correct. Counts pool utterance-seed pairs, not unique utterances.

summarize.py prints split, mismatch % for all/errors/confident errors, confident error count, mismatched error count, then teacher accuracy, preference for y over student rival, slot agreement and correct agreement (%) on mismatched errors, teacher accuracy on matched errors, and mismatched errors with correct agreement as % of all errors.

## Slot and input audit

CPU job 1397029 on biggpu in /data2/yb/multimodalERC/O2_Evidence_1217. Run bash evidence.sh there with the archived O2_KDViews_20261214 source in the sibling directory. Then run evidence_report.py and matched_slots.py with /data2/yb/reproduction_envs/s0/bin/python. Copy the three output CSVs here and run python tables.py > evidence.md. No raw predictions or hidden features are published. The tables script verifies prior mismatch and positive consensus counts.

English train/test and M3ED train/official val/test. English test checkpoints use exploratory test selection. M3ED Dev also selected checkpoints. The original frozen inputs are unchanged. For all interventions fix the student rival from the intact run. Remove one input throughout the dialogue or run each turn alone (history), preserving current-turn processing and any context already in the frozen inputs. Positive drop means that removing this input reduced the teacher margin. This is an input intervention, not proof of a causal shortcut. Logit scales may vary across models.

by_seed.csv includes separate groups for all turns, student errors, mismatches, mismatched errors, both correct, teacher mean correct/student wrong (rescue), both wrong, student only correct, rescue with same rival and rescue with unanimous positive top slot. agree compares all three argmax slots even when all contributions are negative. positive_agree requires each winner to be positive. top denotes the largest mean contribution, individual_top averages individual teacher indicators. Teacher decisions use arithmetic mean probabilities, whereas margins use mean logits. Bias is excluded from slot vectors and included in full margins. Matched controls are descriptive and reused, so counts are not independent trials.
