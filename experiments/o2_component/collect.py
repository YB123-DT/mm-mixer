"""Run in the experiment directory after all replays."""
from pathlib import Path
import json

def read(path):
    return json.loads(path.read_text())

records = []
for mode in read(Path('plan.json')):
    for ds, epochs in [('iemocap', 100), ('meld', 50)]:
        for seed in [0, 1, 42]:
            path = Path('runs') / f'{mode}-{ds}_O2_seed{seed}'
            config = read(path/'config.json')
            status = read(path/'status.json')
            check = read(path/'verify.json')
            assert check['reloaded'] and check['mode'] == mode
            assert status['state'] == 'complete' and status['epochs'] == epochs
            assert config['training']['seed'] == seed
            assert config['training']['axis_mode'] == mode
            assert config['model']['block_order'] == 'O2'
            assert status['best'] == read(path/'best_test_metrics.json')
            records.append(dict(dataset=ds, seed=seed, **check, **status['best'],
                                pickle_sha256=config['pickle_sha256']))
assert len(records) == 6 * len(read(Path("plan.json")))
Path('records.json').write_text(json.dumps(records, indent=2)+'\n')
