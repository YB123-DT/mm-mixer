"""Create an isolated soft-lag variant from the pinned Lag36 archive."""
import hashlib
import shutil
from pathlib import Path

base = Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211')
lag = base.parent / 'MM_Mixer_O2Lag36_20261212'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


if __name__ == '__main__':
    shutil.copytree(lag/'code', 'code', ignore=shutil.ignore_patterns('__pycache__'))
    path = Path('code/dialogue_mixer/model.py')
    assert sha(path) == 'f3db0bf941e568c278273cde60fb8b91e956a519553b18b1ed45d743560f68f7'
    s = path.read_text()
    s = s.replace('        self.lag = nn.Parameter(torch.zeros(3, 6))',
                  '''        self.lag = nn.Parameter(torch.zeros(3, 6))
        self.lag_gate = nn.Parameter(torch.zeros(3, config.dim))''')
    s = s.replace('            for k in range(1, min(4, v.size(1))):',
                  '''            # Per target and lag. Gain 1 at init preserves the Lag36 gradient.
            gains = 2 * torch.sigmoid(F.linear(x, self.lag_gate))
            for k in range(1, min(4, v.size(1))):''')
    s = s.replace('update = update + F.pad(delayed,', 'update = update + gains[..., k-1:k] * F.pad(delayed,')
    assert s.count('self.lag_gate') == 2 and s.count('gains[..., k-1:k]') == 1
    path.write_text(s)
    Path('source_commit.txt').write_text((lag/'source_commit.txt').read_text().strip()+'+softlag-'+sha(path)+'\n')
