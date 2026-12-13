"""Evaluate a fixed uniform probability ensemble on archived O2 checkpoints."""
import hashlib
import json
from pathlib import Path

import torch
from dialogue_mixer import train


def check(path, digest):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path


def evaluate(ds):
    scores, outputs = {}, []
    for seed in (0, 1, 42):
        root = Path('runs') / f'{ds}_O2_seed{seed}'
        cfg = json.loads((root / 'config.json').read_text())
        ref = json.loads((root / 'best_test_predictions.json').read_text())
        for name, digest in cfg['source_sha256'].items():
            check(Path('code/dialogue_mixer') / name, digest)
        path = cfg['training']['pickle']
        check(path, cfg['pickle_sha256'])
        data = train.CSSDialogueDataset(path, ds, 'test')
        assert data.dialogue_ids == cfg['test_dialogue_ids']
        if not outputs:
            ids, labels, classes = data.dialogue_ids, ref['labels'], cfg['classes']
        assert (ids, labels, classes) == (data.dialogue_ids, ref['labels'], cfg['classes'])
        model = train.build_model(train.MixerConfig(**cfg['model'])).eval()
        model.load_state_dict(torch.load(root / 'best_test.pt', map_location='cpu',
                                         weights_only=False)['model'], strict=True)
        probs, targets = [], []
        for batch in train.DataLoader(data, batch_size=32, collate_fn=train.collate_dialogues):
            mask = batch['umask']
            probs.append(model(batch)['logits'][mask].softmax(-1))
            targets.extend(batch['labels'][mask].tolist())
        p = torch.cat(probs)
        assert labels == targets and p.argmax(-1).tolist() == ref['predictions']
        outputs.append(p)
        scores[str(seed)] = 100 * ref['weighted_f1']
    avg = torch.stack(outputs).mean(0)
    k = avg.size(-1)
    cm = torch.bincount(torch.tensor(labels)*k + avg.argmax(-1), minlength=k*k).reshape(k, k).double()
    scores['single_mean'] = sum(scores.values()) / len(outputs)
    scores['uniform_probs'] = (200 * cm.diag() * cm.sum(1) / (cm.sum(1)+cm.sum(0))).sum().item()/len(labels)
    return scores


if __name__ == '__main__':
    with torch.inference_mode():
        print(json.dumps({ds: evaluate(ds) for ds in ('iemocap', 'meld')}, indent=2))
