"""Patch an isolated copy of the original O2 implementation."""
from prepare import base,sha
import shutil
from pathlib import Path

helpers="""
def setup_transport(layer, variant):
    layer.variant = variant
    d = layer.value.in_features
    if variant == 'baseline':
        return
    layer.register_buffer('edges', torch.where(~torch.eye(3,dtype=torch.bool).flatten())[0])
    if variant == 'rotation':
        layer.angle = nn.Parameter(torch.zeros(6,d//2))
    elif variant == 'kron':
        layer.edge_coeff = nn.Parameter(torch.empty(6).uniform_(-0.5,0.5))
        layer.down = nn.Linear(d,8,bias=False)
        layer.up = nn.Linear(8,d,bias=False)
        nn.init.zeros_(layer.up.weight)
    else:
        raise ValueError(variant)


def transport(layer,x,route,allowed):
    u = layer.value(x)
    original = route @ u
    if layer.variant == 'baseline':
        return original
    if layer.variant == 'kron':
        coeff = x.new_zeros(9).index_copy(0,layer.edges,layer.edge_coeff).view(3,3)
        return original + (coeff * allowed) @ layer.up(layer.down(x))
    # Off-diagonal rotations of consecutive channel pairs, identity on self edges.
    angles = x.new_zeros(9,u.size(-1)//2).index_copy(0,layer.edges,layer.angle)
    angles = angles.view(3,3,-1)
    pairs = u.unflatten(-1,(-1,2))
    perp = torch.stack((-pairs[...,1],pairs[...,0]),-1)
    change = (angles.cos()-1).unsqueeze(-1)*pairs.unsqueeze(-4) + angles.sin().unsqueeze(-1)*perp.unsqueeze(-4)
    return original + (route.unsqueeze(-1)*change.flatten(-2)).sum(-2)


"""
shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
p=Path('code/dialogue_mixer/model.py')
assert sha(p)=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
s=p.read_text()
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
patch('class StaticModalityMixing(nn.Module):',helpers+'class StaticModalityMixing(nn.Module):')
patch('            update = route @ self.value(x)','            update = transport(self,x,route,allowed)')
patch('        return DialogueMMMixer(config)','''        import os
        model = DialogueMMMixer(config)
        assert config.block_order == "O2" and config.layers == 2 and config.dataset=="iemocap"
        with torch.random.fork_rng(devices=[]):
            for block in model.blocks:
                assert type(block.modality) is StaticModalityMixing and block.modality.groups==1
                setup_transport(block.modality,os.environ["AXIS_MODE"])
        return model''')
p.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+operators-'+sha(p)+'\n')
