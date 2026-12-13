# M3ED main-emotion comparison

Use the seven main emotions and dialogue-local A/B speakers. The [official annotation and split files](https://github.com/AIM3-RUC/RUCM3ED) give 685/126/179 dialogues and 17,427/2,821/4,201 utterances. Keep the split order in the uploaded files. All four match the official dialogue sets, utterance IDs, speaker sequences and main labels exactly. The SHA-256 values in features.json identify the uploaded copies and matched on both machines. Keep trusted pickle files beside annotation.json and movie_list_{train,val,test}.txt.

| Set | Text | Audio | Visual |
|---|---|---|---|
| f1 | Fine-tuned RoBERTa | Normalized IS10 | AffectDenseFace |
| f2 | Mean RoBERTa | Mean wav2vec | AffectDenseFace |
| f3 | Mean RoBERTa | Fine-tuned wav2vec | AffectDenseFace |
| f4 | Fine-tuned RoBERTa | Fine-tuned wav2vec | AffectDenseFace |

Select each checkpoint by validation WF1, then reload it and score test. No test-peak selection. Upstream fine-tuning was not reproduced or independently audited. Causality applies to the downstream model.

## O2

From the repository root, run the following once per feature file in the table with a healthy GPU UUID. Use a fresh output folder f1, f2, f3 or f4. Exclude physical GPU 4 on biggpu.

```bash
python -m experiments.o2_m3ed.run "$FEATURE_PICKLE" "$NEW_OUTPUT_DIR"
python -m experiments.o2_m3ed.summary --o2-only
```

Run the summary after all four have finished. O2 uses the MELD settings with adapted input dimensions, 50 epochs, batch size 32 dialogues, AdamW at 6.25e-5 with cosine decay and dropout 0.4. Three CE teachers (0/1/42) provide mean probabilities on training utterances to fresh students (0/1/42) with T=1 and λ=1.

## Causal baseline adaptations

Use f4 for all models. In the biggpu workspace O2_M3ED_20261213, native/{css,sdt,cdcp}/model.py and native/cdcp/MOE.py are archived causal copies from O2_Hetero_20261213. The MELD architecture flag retains CSS text bias and SDT/CDCP frozen unimodal gates. Inputs are M3ED vectors (768/1024/342), two speakers, seven classes. Each uses Adam at 5e-6, weight decay 1e-5, dropout 0.5, width 1024, eight heads, and its own loss. CSS uses PGM, SDT uses the sum of four NLLs and three KL terms, CDCP includes the native auxiliary and orthogonality losses. Epochs and batch sizes are CSS 100/32, SDT 50/8, CDCP 30/16.

```bash
python -m experiments.o2_m3ed.baseline sdt 0 "$F4_PICKLE" sdt_0
python -m experiments.o2_m3ed.summary
```

Repeat for each architecture and seed before the final summary. The queue script is specific to the biggpu layout and fresh runs. Per-run configs include SHA-256 hashes for external model sources.

SDT's original masked KL multiplies target probabilities by zero at padding positions. On PyTorch 2.2.2, target gradients there became nonfinite. The runner selects valid rows before KL and keeps gradients through the fused target. Two initial SDT runs failed before the first epoch finished. Their queue exited early and interrupted three CSS seeds and CDCP seed 1. Only completed runs are reported. Incomplete jobs had weight-only checkpoints and were restarted from scratch in separate sessions.
