# IEMOCAP held-session validation

All 48 runs completed 100 epochs and reproduced validation predictions after reloading. Hold out each of the four training sessions in turn. Average sessions and seeds 0, 1 and 42 equally. Each seed covers 5810 validation utterances across folds. Ses05 and MELD were not evaluated. Isolation was verified downstream only. The provenance of frozen CSS feature training across folds remains unverified.

|Model|Epoch 20 WF1|Mean validation peak|Epochs 15–25|Last ten|Session wins at epoch 20|
|---|---:|---:|---:|---:|---:|
|O2|68.138|69.542|67.679|66.537|—|
|Fixed groups|67.828|69.377|67.388|66.196|0/4|
|Branch dropout|67.771|69.373|67.387|66.363|1/4|
|Adaptive views|67.910|69.399|67.495|66.145|0/4|

No candidate beat O2 on both mean metrics and at least three sessions at epoch 20. Validation peak scores are optimistic because selection uses the same split. Epoch 20 was fixed before examining these scores. Historical test peaks are not comparable.

At epoch 20 adaptive views beat fixed groups by 0.135, 0.015, 0.127 and 0.047 points but lost to O2 in all four sessions. Bypassing selection at the validation peaks cost 0.178 points on average and removed fixed smoothing as well.

Adaptive views reduced neutral and sadness F1 by 0.531 and 0.399 points at epoch 20. Only peak predictions were saved. At those separate checkpoints, neutral precision rose by 0.695 points while recall fell by 1.515 points. Sadness F1 rose by 0.042 points. These shifts cannot explain particular epoch-20 errors. Late validation scores dropped despite lower training loss. No causal modality attribution is established.

[Protocol and sources](../../experiments/o2_general/README.en.md) · [Runs](scores.csv) · [Paired deltas](paired.csv) · [Classes](class20.csv) · [Peak confusion](errors.csv) · [Learning curves](curve.csv) · [Decision](decision.json)

Run errors.py in the remote run directory and redirect stdout to errors.csv. Generate remaining summaries with report.py from the repository root.
