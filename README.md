# MM-Mixer: corrected Full, test-peak release

New implementation: [dialogue-level MM-Mixer](dialogue_mixer/README.md)
shares one CSS-pickle pipeline across IEMOCAP and MELD. Implementation and
the updated auxiliary branch uses physical availability and first-layer
unimodal dialogue context. Initial-run results and subsequent configurations
are recorded separately under `experiments/` and `results/`.

The concise [code bundle in processing order](code_bundle/README.md) groups
feature extraction and formats, model modules, losses, and evaluation code.

For the December 2026 model redesign, start with the
[evidence and redesign handoff](review_bundle/redesign_20261209/README.md).
It indexes 162 existing seed results, distinguishes verified input defects
from open mechanism hypotheses, and records why the original and ten-scale
residual models cannot be compared as a single-change residual experiment.

This repository freezes the **corrected Full** MM-Mixer implementation for
IEMOCAP and MELD. The machine-readable results below are from
`strict_peak_test_wf1` runs only. No earlier MELD-model metrics bundles,
best-validation metrics bundles, ablation logs, features, or model
checkpoints are included. Legacy base-model source remains vendored because
the corrected Full runner imports it.

The author-supplied manuscript base is preserved byte-for-byte at
[`paper/archive/v001/MM-mixer.tex`](paper/archive/v001/MM-mixer.tex), with its LaTeX dependencies
alongside it. Its tables and prose are unchanged.

The editable manuscript entry is now [`paper/Main.tex`](paper/Main.tex),
which inlines the supplementary material. It includes the current AMM figures;
historical scene figures remain in the version archives. The complete PDF is
[`paper/Main.pdf`](paper/Main.pdf). The `paper/` top level contains only
the current version and its dependencies; older sources and PDFs are grouped
by version under [`paper/archive/`](paper/archive/README.md). See the [version history](paper/VERSIONS.md) and
[TeX change log](paper/TEX_CHANGELOG.md) for completed revisions; each is
compiled and pushed to this repository.

| Dataset | Seed | Peak epoch | Test WF1 (%) | Test ACC (%) |
|---|---:|---:|---:|---:|
| IEMOCAP | 2025 | 36 | 71.9265 | 71.7807 |
| IEMOCAP | 2066 | 65 | 72.3451 | 72.2736 |
| IEMOCAP | 2088 | 38 | 72.0450 | 71.9039 |
| IEMOCAP | 2118 | 46 | 72.1661 | 72.0271 |
| MELD | 2025 | 47 | 67.8836 | 68.5824 |
| MELD | 2028 | 36 | 67.7815 | 68.5057 |
| MELD | 2069 | 40 | 67.8868 | 68.6207 |
| MELD | 2101 | 24 | 67.4015 | 68.0843 |

The all-four-seed mean is **72.1207 WF1 / 71.9963 ACC** on IEMOCAP and
**67.7383 WF1 / 68.4483 ACC** on MELD. The three-seed subset
(IEMOCAP: 2066, 2088, 2118; MELD: 2025, 2028, 2069) averages
**72.1854 / 72.0682** and **67.8506 / 68.5696**, respectively. The subset
was chosen by test performance; all four seeds are disclosed to make that
selection visible. The reported means and standard deviations use the
population convention (`ddof=0`). Raw per-seed, per-class results and the
exact materialized configurations are under [`results/peak_test`](results/peak_test).

**Selection caveat:** a test-peak checkpoint is selected using test WF1.
These numbers are not an unbiased held-out test estimate, and must not be
presented as validation-selected performance. Comparing them with baselines
that use a different selection rule requires caution.

The architecture used by both datasets has two alternating mixer blocks
(`S=6`, `D=256`, FFN width `1536`), a learned bias-free `Linear(3,3)`
modality-axis route, and three active pairwise residual interactions. See
[`METHOD_ALIGNMENT.md`](METHOD_ALIGNMENT.md) for the code-to-paper mapping
and the intentional dataset-specific loss differences.

## Run the frozen Full configuration

```bash
python run.py run --dataset iemocap --variant full --seed 2025 \
  --output-root outputs --dry-run
python run.py run --dataset meld --variant full --seed 2025 \
  --output-root outputs --dry-run
```

Remove `--dry-run` to train. The default maximum is 100 epochs for IEMOCAP
and 50 for MELD. The historical data/feature paths in the config snapshots
are absolute paths from the original machine; obtain and point to the same
licensed datasets and pre-extracted features before replaying elsewhere.
No dataset or pretrained feature-extractor weights are included in this repo.
The Full four-GPU scheduling example is in `launch_full.py`.

The supplemental three-seed experiment implementation is documented in
[`REVISION_EXPERIMENTS.md`](REVISION_EXPERIMENTS.md). It adds seven controlled
replacements, explicit experiment plans, a persistent GPU queue, prediction
analysis, and checkpoint-based efficiency measurement. Formal supplemental
training and prediction verification finished on 2026-10-03: all 144 positions
(119 new runs and 25 verified historical reuses) are complete, covering 48
dataset/configuration groups with three seeds each. See the
[three-seed results](results/revision_20261003/README.md) and
[run record](EXPERIMENT_RUN_20261003.md). Efficiency measurements are still
waiting for an idle GPU; the historical results above remain separate.

Previously measured baseline inference timings are available in the
[historical efficiency comparison](results/historical_efficiency_20260728/README.md).
It preserves the raw records and distinguishes dialogue batches from utterance
batches; these historical full-test timings are separate from the new
1000-target efficiency measurements.

The vendored training sources retain legacy variant branches because the
corrected Full runner imports them. **Only `--variant full` has the eight
published results above.** Each result manifest records source
hashes from its original run. Some runner/config files were subsequently
edited for path fixes, audits, and ablations; the published source is the
post-run corrected Full runner, not a byte-identical snapshot for all eight
runs. Config and metric artifact hashes still match every manifest. Do not
claim an exact source-hash replay of all eight scores without rerunning them.
