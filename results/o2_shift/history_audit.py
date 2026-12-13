"""Verify all completion records and save only non-sample metadata."""
import hashlib
import json
import sys
from pathlib import Path

from history_score import OUT, ROOT, read

root = Path(sys.argv[1])
audit = {'server': 'biggpu', 'command': 'bash history_launch.sh', 'tmux': 'o2history13',
         'workers': (root/'jobs.txt').read_text().splitlines(),
         'manifest': (root/'manifest.txt').read_text().splitlines(), 'runs': {}}
for ds in ('iemocap', 'meld'):
    checks = (root/'logs'/f'check_{ds}').read_text().splitlines()
    masks = (root/'logs'/f'mask_{ds}').read_text().splitlines()
    for seed in (0, 1, 42):
        key = f'{ds}_O2_seed{seed}'
        base = ROOT / 'dialogue_css_block_order_20261211/runs' / key
        dest = root/'runs'/key
        cfg = read(dest/'config.json')
        ref = read(base/'config.json')
        for k in ('model', 'training'):
            changes = {name for name in cfg[k] if cfg[k][name] != ref[k][name]}
            assert changes == {'temporal_axis','temporal_upgrade','speaker_decoupling'} | (
                {'output'} if k == 'training' else set())
        for k in ('source_sha256','pickle_sha256','train_dialogue_ids','test_dialogue_ids'):
            assert cfg[k] == ref[k]
        peak = read(dest/'best_test_metrics.json')['epoch']
        old = read(base/'best_test_metrics.json')['epoch']
        assert f'{key} mask {old} verified' in masks
        assert f'{key} verify {peak} verified' in checks
        audit['runs'][key] = {k:cfg[k] for k in ('environment','source_commit','pickle_sha256','parameter_count')}
        audit['runs'][key].update(original_epoch=old, no_L_epoch=peak, replay_verified=True,
            hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [dest/'config.json', dest/'history.json', dest/'best_test_predictions.json',
                     root/'masked'/f'{key}.json']})
(OUT/'history_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
