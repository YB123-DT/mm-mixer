from prepare import base,sha
import shutil
from pathlib import Path

helpers="""
def messages(u, available, mode):
    # u: masked [B,L,3,D]. Only outgoing off-diagonal messages change.
    if mode == 'loo':
        # Ridge fit each source against the two other normalized value vectors.
        z = F.normalize(u,dim=-1,eps=1e-6)
        a,b = z.roll(1,-2),z.roll(-1,-2)
        dot = lambda x,y: (x*y).sum(-1,keepdim=True)
        aa,bb,ab = dot(a,a)+0.1,dot(b,b)+0.1,dot(a,b)
        au,bu = dot(a,u),dot(b,u)
        det = aa*bb-ab.square()
        return u - ((bb*au-ab*bu)*a+(aa*bu-ab*au)*b)/det
    if mode == 'graph':
        # The mask-induced complete graph has DC projector 11^T/n.
        mask = available.unsqueeze(-1)
        n = mask.sum(-2,keepdim=True).clamp_min(1)
        dc = u.sum(-2,keepdim=True)/n
        high = u-dc
        rms = (u.square().sum((-2,-1),keepdim=True)/(n*u.size(-1))+1e-12).sqrt()
        return (dc+F.softshrink(high/rms,lambd=0.25)*rms)*mask
    raise ValueError(mode)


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
patch('            update = route @ self.value(x)','''            u = self.value(x)
            if self.variant == "baseline":
                update = route @ u
            else:
                msg = messages(u,available,self.variant)
                diag = route.diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
                update = route @ msg + diag * (u-msg)''')
patch('        return DialogueMMMixer(config)','''        import os
        model = DialogueMMMixer(config)
        assert config.block_order == "O2" and config.layers==2 and config.dataset=="iemocap"
        for index, block in enumerate(model.blocks):
            assert type(block.modality) is StaticModalityMixing and block.modality.groups == 1
            block.modality.variant = os.environ["AXIS_MODE"]
            if block.modality.variant == "first":
                block.modality.variant = "graph" if index == 0 else "baseline"
        return model''')
p.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+msg-'+sha(p)+'\n')
