# Fixed-weight input-removal evaluation

Evaluates the final main classifier of existing Run A checkpoints under seven input combinations. No retraining or entropy adjustment. Missing modalities are zeroed before projection across the dialogue, and all valid test utterances remain in the metric denominator. The script validates source hashes, original prediction replay, source/target masks and unchanged model-state hashes. See [results](../../results/dialogue_css_input_removal_20261209/README.md) for scores and run records.
