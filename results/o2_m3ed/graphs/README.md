# M3ED f4 causal graph adaptations

The run root on biggpu is `/data2/yb/multimodalERC/M3ED_graphs_1216`. The three graph models use the same verified f4 pickle, official splits, main labels, A/B speakers and validation-selected WF1 as the other M3ED baselines. Independent seeds are 0, 1 and 42. We preserve the MELD recipe of the prior causal graph adaptations with the input widths changed to 768/1024/342 and the speaker count changed to two. Validation is evaluated after each epoch. Test runs only after reloading the validation-selected state.

| Model | Epochs | Batch | Adam LR | Weight decay | Graph depth | GPU | Run directory |
|---|---:|---:|---:|---:|---|---|---|
| MMGCN | 60 | 16 | 0.001 | 0 | 4 | 2 | full |
| MM-DFN | 30 | 32 | 0.0005 | 0.0001 | 64 | 7 | batch |
| M3Net | 15 | 16 | 0.0001 | 0.00003 | L=3, K=3 | 2 | main |

Native source files are from `/data2/yb/paper/tsne_baselines_20260728/{MMGCN,MM-DFN/code,M3NET}` on biggpu. Copy those Python files into identically named directories at the run root. Use the archived s0 environment and the repository's `experiments/o2_m3ed/run.py` with its feature manifest. Place `graphs*.py` at the run root. Select a healthy GPU UUID explicitly via CUDA_VISIBLE_DEVICES before each command. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1.

```sh
python -u graphs.py MMGCN 0 1 42 --output full > MMGCN.full.log 2>&1
python -u graphs.py MM-DFN 0 1 42 --output batch > MM-DFN.batch.log 2>&1
python -u graphs.py M3Net 0 1 42 --output main > M3Net.main.log 2>&1
python graphs_summary.py . > summary.json
```

M3Net's original four text inputs receive the same single f4 text vector and each text normalization has width 768. We enable the model's existing text projection because skipping it assumes 1,024-dimensional text. MMGCN and MM-DFN use vectorized causal graphs and recurrent histories. Each backward-direction state is reset each turn, as in the original causal adaptations. MM-DFN packs all speaker histories into one recurrent batch. Forward and input gradient checks compare the graph and recurrent transforms against the original operators with dropout disabled. Dropout random number order changes in training. Selected states are also checked using the unvectorized evaluation path.

The initial loader snapshot lacked a batch-size argument and was replaced with the repository version. An early M3Net launch needed its text projection enabled. The first direct MMGCN and MM-DFN runs were interrupted before completion to vectorize slow operations. Preliminary vectorization checks caught a list/string assertion and a cuDNN backward check requiring training mode. No incomplete attempt was included. The archived training scripts for MMGCN, MM-DFN and M3Net are respectively `v2/graphs.py`, `graphs.py` and `graphs_fixed.py` on biggpu. The latest local script combines the same paths.
