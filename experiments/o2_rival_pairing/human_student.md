# Direct agreement with secondary annotations

From the repository root run `OPENBLAS_NUM_THREADS=1 python experiments/o2_rival_pairing/human_student.py` with the private caches in README.md. CPU analysis of v103 checkpoints only. IEMOCAP Session 5 uses test-selected checkpoints. M3ED wav2vec uses validation-selected checkpoints. No training. Each noninitial turn with at least one alternative annotation has equal weight. A hit means any annotator chose the model's highest-probability class outside the primary label. Exclude IEMOCAP xxx as in audit.py. No teacher matching or correctness condition. One of 2,197 M3ED turns lacks a cross-dialogue partner under the previous categorical matching rules and remains eligible here.

|Dataset|Input|CE %|KD %|KD minus CE pp [95%]|
|---|---|---:|---:|---:|
|IEMOCAP|History|66.70|67.32|0.62 [-0.65,1.80]|
|IEMOCAP|Reply|57.24|57.27|0.03 [-0.87,0.98]|
|M3ED|History|48.98|49.67|0.70 [0.13,1.29]|
|M3ED|Reply|47.23|47.81|0.58 [0.04,1.13]|

Differences use unrounded values. Paired bootstrap over dialogues (3,000 draws, RNG 42), averaging seeds 0/1/42 before resampling, conditional on these models. Interactions are 0.59 [-1.01,2.01] and 0.12 [-0.61,0.88] pp. Both include zero. History gains reverse for seed 42 in both datasets. No evidence of a reliable additional history effect on human agreement. The all-six-correct subset in human_student.txt is exploratory and conditioned on full-history model outcomes.
