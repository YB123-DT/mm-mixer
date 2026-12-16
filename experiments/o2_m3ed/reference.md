# M3ED f4 full-dialogue references

These runs are separate from the history-restricted group. Both use the verified f4 input file, splits and main labels in run.py. The validation WF1 selects the checkpoint. Test evaluation follows reloading. All six runs use seeds 0, 1 and 42, batch size 16 and learning rate 0.0001.

- MAGTKD uses the released MELD fusion network and logit loss from commit 95d0760c26ad2a6ad2181daf372abfd5be348b2d. The supplied M3ED features replace its original first stage. Two trainable projections map audio and video to 768. The text representation is already 768 wide. The original Transformer can attend to future turns. AdamW runs for 30 epochs with the released dialogue-count schedule. The reference code uses the effective loss returned by the original CE_Loss function.
- ConFilMER uses the MELD graph recipe from our existing adaptation of 4ac4c27a4355ab2e5a9003e0359eebc3e6cda6a1. It reads the same f4 text vector four times, with 768-wide normalization and the native linear projection enabled. Audio and video have widths 1024 and 342. The original entropy function uses the characters of the transcript from the official annotation file. It also uses a bidirectional GRU. Adam runs for 15 epochs. Seeds 1 and 42 use vectorize_confilmer.py in a private copy of the source. This replaces the quadratic Python cosine loop with a matrix product and verifies forward and gradient agreement on a small tensor. Floating point order may differ.

## Reproduction

The frozen workspace on biggpu is /data2/yb/multimodalERC/M3ED_ref_1216. Use the current experiments/o2_m3ed/run.py for the batch-size argument. The native directory combines the released MELD model.py and multimodel_fusion.py from MM_Mixer_MAGTKD_20261007/code/MAGTKD/MELD with the Python modules from MM_Mixer_Baselines_20261006/source/confilmer. The two previously recorded source audits describe those archives. Set CUDA_VISIBLE_DEVICES to an available GPU UUID, excluding host GPUs 4 and 6. Run the commands for each seed in the corresponding workspace.

```bash
python -u reference.py magtkd "$seed" "magtkd_$seed" >"magtkd_$seed.log"
python -u reference.py confilmer "$seed" "confilmer_$seed" >"confilmer_$seed.log"
```

The remote file adapt.py is the final reference.py. The MAGTKD runs used a snapshot that differs only in the unused ConFilMER constructor. Initial attempts with a loader lacking the batch-size keyword and a ConFilMER GRU dimension mismatch produced no scores. The collector checks the epoch count and validates selection against logged WF1.
