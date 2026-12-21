# Hard exchange supervision on IEMOCAP

Three TAV teachers, pure KL at temperature 1, student seeds 0/1/42. Added 0.05 times the mean softplus(-h) over eligible in-batch pairs, where h = (z_ia - z_ib) - (z_ja - z_jb) for teacher rivals a and b. The previous soft control used the teacher sigmoid preference as the target. Both use 112,315 eligible training pairs spanning 4,677 turns. Match across dialogues on primary label and single-turn rival, single-turn TV <= .05, distinct contextual rivals, excluding initial turns.

| Model | Test peak WF1 ± sample SD | Human rival hit (%) | History gain (pp, CDCP42 pairs) |
|---|---:|---:|---:|
| KL | 73.35 ± 0.05 | 67.32 | 5.48 |
| Soft | 73.19 ± 0.33 | 67.11 | 5.01 |
| Hard | 73.10 ± 0.29 | 66.67 | 4.17 |

Test-peak selection makes these exploratory comparisons. Direct hits count any secondary vote on 1,121 eligible turns. History gain subtracts single-turn from full-history human exchange advantage on identical pairs selected by an external reference. No correctness filter. All four reference sets showed smaller gains for hard supervision. Two paired 95% intervals include zero. The 3,000 dialogue bootstrap draws condition on fitted checkpoints and reference sets.

Run directory on biggpu GPU 2 was O2_HardExchange1221 under /data2/yb/multimodalERC, based on 52aa931. queue.sh trained three 100-epoch runs. See verification.txt for hashes and reload checks. replay.py exports private predictions for all three arms. Run compare.py from repo root with local private caches as specified in the script. results.txt reports reference-specific intervals and differences against KL.
