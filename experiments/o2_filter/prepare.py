"""Apply only to the pinned O2 Lag36 snapshot on biggpu."""
from pathlib import Path
import shutil
import hashlib

base = Path('/data2/yb/multimodalERC/MM_Mixer_DialogueCSS_BlockOrder_20261211')
lag = base.parent / 'MM_Mixer_O2Lag36_20261212'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


selector = '''
class RelationSelector(nn.Module):
    """Top-p relation subset with a straight-through softmax gradient."""
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(3, dim))
        # Orthogonal, fixed slot codes, each with norm sqrt(dim).
        col = torch.arange(dim)
        codes = torch.stack([(-1.)**((col >> i) % 2) for i in range(3)])
        self.register_buffer("codes", codes, persistent=False)
        self.dynamic = False
        self.record = None

    def forward(self, x, available):
        f = self.codes.expand_as(x)
        if self.dynamic:
            f = (f + F.layer_norm(x, (x.shape[-1],))) * (0.5**0.5)
        prob = F.linear(f, self.weight).softmax(-1)
        sorted_p, ids = prob.sort(descending=True)
        keep = (sorted_p.cumsum(-1) - sorted_p) < 0.70
        hard = torch.zeros_like(prob).scatter(-1, ids, keep.to(prob.dtype))
        if self.record is not None:
            self.record.append(hard[available].detach().cpu())
        return (hard + (prob - prob.detach())) * available.unsqueeze(-1)


'''

if __name__ == '__main__':
    shutil.copytree(lag/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
    p=Path('code/dialogue_mixer/model.py')
    assert sha(p)=='f3db0bf941e568c278273cde60fb8b91e956a519553b18b1ed45d743560f68f7'
    text=p.read_text()
    def replace(a,b):
        global text
        assert text.count(a)==1,a
        text=text.replace(a,b)
    replace('class DialogueMixerBlock(',selector+'class DialogueMixerBlock(')
    replace('        self.reverse = reverse','        self.reverse = reverse\n        self.selector = RelationSelector(config.dim)')
    replace('            update = route @ v\n            weights =', '''            # Preserve the self transform even when synchronous exchange is off.
            sync, _, lag_gate = uncertainty.unbind(-1)
            eye = torch.eye(3, device=x.device, dtype=torch.bool)
            route = torch.where(eye, route, route * sync.unsqueeze(-1))
            update = route @ v
            weights =''')
    replace('update = update + F.pad(delayed, (0, 0, 0, 0, k, 0))',
            'update = update + lag_gate.unsqueeze(-1) * F.pad(delayed, (0, 0, 0, 0, k, 0))')
    replace('''        elif self.reverse:
            value, route = self.modality(value, available, uncertainty, *modality_args)
            value = self.temporal(value, available, speakers)''','''        elif self.reverse:
            gates = self.selector(value, available)
            value, route = self.modality(value, available, gates, *modality_args)
            temporal = self.temporal(value, available, speakers)
            value = torch.lerp(value, temporal, gates[..., 1:2])''')
    replace('    if config.synergy_mode == "none":\n        return DialogueMMMixer(config)', '''    if config.synergy_mode == "none":
        import os
        mode = os.environ["FILTER_MODE"]
        assert mode in ("static", "dynamic") and config.block_order == "O2"
        model = DialogueMMMixer(config)
        for block in model.blocks:
            block.selector.dynamic = mode == "dynamic"
        return model''')
    p.write_text(text)
    Path('source_commit.txt').write_text((lag/'source_commit.txt').read_text().strip()+'+filter-'+sha(p)+'\n')
