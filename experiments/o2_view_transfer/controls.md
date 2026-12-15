# Follow-up controls

First, M3ED file 4 improved under the mixed teachers on all three student seeds. This observation motivates two additional controls with exactly the same student and optimizer.

1. six: use three extra full O2 teachers trained with CE on feature 4 with new seeds 2, 3 and 4. All six TAV teachers have equal weights. The original TAV weights and the additional TAV weights use validation-selected checkpoints. Teacher count and the number of forward passes match mix. Use all three additional seeds without screening.
2. tvonly: use the three independently trained TV teachers alone to supervise a TAV student. This separates a simple replacement of the target source from a benefit of combining sources.

For IEMOCAP and MELD apply the same frozen TAV+TV average and student-side audio masking probability as in M3ED. Each dataset uses its original CSS file only. For a targeted stress control also mask 30% of eligible student text inputs on MELD during training, leaving the original TAV targets untouched. The extra mask precedes any existing modality dropout. In particular, a second random removal cannot remove the final active modality.

Test the separate suggestion of a prior-adjusted teacher in both CSS datasets, using only tau=0.25 and the train counts. Recover the archived LA25 classifier parameters at the recorded epochs by reproducible rerun. Use raw teacher logits at inference and no label adjustment in the student. Report class F1 and macro F1 as well as WF1. Do not select a tau, a checkpoint policy, or an input view by searching the test data. No combinations of these changes.

Both CSS benchmarks continue the exploratory per-seed test-peak convention, including teacher selection. All student seeds are 0, 1, 42. Training targets use only the corresponding training examples. All teachers use only the single primary label. No individual ballots or extra feature sources are accessed.

A final cost control reuses the same three full-view teachers twice. The second forward pass zeros all audio inputs. Combine both probability means with equal weights, use the original TAV student and the same three seeds. This isolates whether independent TV training adds value over inference-time masking, after the positive M3ED f4 result.

After the f4 reuse result, repeat the exact same fixed masked second pass with f1, IEMOCAP and MELD. Reuse the three original teachers without additional training. Use the same probability half-sum on the training split, all three student seeds and the unmodified original evaluation policies. F1 and f4 remain separate. No feature transfer between runs. Do not change the mask or the weight according to these results.

The fixed TAV + independently trained TV target changed both primary confidence and which competitors received probability. After observing the M3ED f4 gains and the retrospective training-annotation comparisons, factor this **same** target in a two-by-two experiment on all four input configurations. The mass arm takes the primary probability from mix and the conditional distribution on non-primary classes from TAV. The rivals arm does the reverse. Reuse TAV and mix as endpoints. These two controls require the main training labels. Neither reads the annotations of individual raters. Use the same student protocol, seeds, masks and checkpoints. Estimate the interaction as mix minus mass minus rivals plus TAV. No tuning.
