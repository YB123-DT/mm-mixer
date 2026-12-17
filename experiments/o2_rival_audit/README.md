# Student rival audit

biggpu CPU, /data2/yb/multimodalERC/O2_RivalAudit_1217. Run audit.py separately for iemocap, meld, f1, f4 with PYTHONPATH=../O2_KDViews_20261214 and the s0 Python environment. Uses experiments/o2_seedkd/views.py. English models selected at test WF1 peak, M3ED at validation peak. Descriptive diagnostics only, no training trajectories. The three students share the same three teachers.

Each rival maximizes non-label probability, using the mean probability for teachers. conf_error requires student confidence >= 0.75. slot_agree requires the same largest positive slot contribution to y versus the student rival across all teachers. Slots are post-mixing and cannot identify raw modality effects. agree_correct also requires teacher mean top-1 correct. Counts pool utterance-seed pairs, not unique utterances.

summarize.py prints split, mismatch % for all/errors/confident errors, confident error count, mismatched error count, then teacher accuracy, preference for y over student rival, slot agreement and correct agreement (%) on mismatched errors, teacher accuracy on matched errors, and mismatched errors with correct agreement as % of all errors.
