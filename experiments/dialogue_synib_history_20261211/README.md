# History consistency and independent no-L controls

Completed: six no-L seed0 controls (450 formal epochs), six exact same-checkpoint L-bypass replays, and strict-prefix history analysis. Results: `results/dialogue_synib_history_20261211/README.md`.

Scope: fixed IEMOCAP TV35/AV31 and MELD margin>=.05 AV54 cohorts from the previous stability audit; independent causal unimodal seed0 models. First evaluate strictly earlier history consistency, then compare the same weights with L skipped, and train six matched no-L references (T/A/V x two datasets, seed0). No tuning, new M-axis mechanism, or extra seeds.

History diagnostics use two separate sources: previous observed emotion labels as an oracle diagnostic, and previous independently predicted probabilities as an inference-available proxy. Never use the current or future target label to compute history scores. Report missing previous turns, ties, incorrect-history cases, continuation/shift groups and comparison denominators.

No-L means remove downstream temporal submodules but preserve input projection, two pointwise residual FFNs and linear head. Frozen CSS text may itself contain upstream history. Random initialization of all retained modules is identical to the corresponding L model before training; no loaded pretrained/reference weights. Match data/hash, train/test IDs, seed0, optimizer, LR, dropout, cosine schedule, batch32 dialogues, training budgets100/50 and historical exploratory Test-WF1 selection. Train six fresh controls only; the existing six L models are reused. Inference-time L removal remains a distribution intervention, separately reported from retraining.

Server: biggpu, never host GPU4. Use a frozen copy of original model sources and new scripts. Existing checkpoints and outputs stay immutable; all new outputs go to a separate history root. Before training, validate no-L temporal independence, physical masks, finite backward gradients, equal retained initialization, one small train/replay probe and frozen source hashes. Require exact fresh-checkpoint prediction replay after each formal run.
