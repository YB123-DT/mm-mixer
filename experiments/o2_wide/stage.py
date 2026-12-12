from prepare import base,sha
from pathlib import Path
import shutil

shutil.copytree(base/'code','code',ignore=shutil.ignore_patterns('__pycache__'))
p=Path('code/dialogue_mixer/model.py')
assert sha(p)=='695bf51626e40ffdaa2f0ed4ac3289c8145e3ac72814822a3474da51d0a49bc9'
s=p.read_text()
def patch(old,new):
    global s
    assert s.count(old)==1
    s=s.replace(old,new)

patch('        return DialogueMMMixer(config)','''        import os
        model = DialogueMMMixer(config)
        mode = os.environ["AXIS_MODE"]
        assert mode in ("baseline","dense","shuffle","history")
        assert config.dim==256 and config.block_order=="O2" and config.causal
        with torch.random.fork_rng(devices=[]):
            for i,block in enumerate(model.blocks):
                m = block.modality
                assert type(m) is StaticModalityMixing and m.groups==1
                m.mode=mode
                m.layer_index=i
                m.disable=""
                if mode=="baseline":
                    continue
                width=768 if mode=="dense" else 192 if mode=="shuffle" else 1536
                hidden=171 if mode=="history" else 256
                units=4 if mode=="shuffle" else 1
                m.wide = nn.ModuleList([nn.Sequential(nn.Linear(width,hidden,bias=False),
                    nn.GELU(),nn.Linear(hidden,768 if mode=="history" else width,bias=False))
                    for _ in range(units)])
                for unit in m.wide:
                    nn.init.zeros_(unit[-1].weight)
        return model''')
patch('            update = route @ self.value(x)','''            u = self.value(x)
            update = route @ u
            if self.mode!="baseline" and self.disable!="all":
                if self.mode=="shuffle":
                    # Repartition channels between the two blocks without permuting the output.
                    grouped=u.unflatten(-1,(4,64))
                    if self.layer_index and self.disable!="shuffle":
                        grouped=u.unflatten(-1,(64,4)).transpose(-1,-2)
                    views=grouped.transpose(2,3).flatten(-2)
                    z=torch.stack([f(views[:,:,j]) for j,f in enumerate(self.wide)],dim=2)
                    z=z.unflatten(-1,(3,64)).transpose(2,3)
                    if self.layer_index and self.disable!="shuffle":
                        z=z.transpose(-1,-2)
                    extra=z.flatten(-2)
                else:
                    vec=u.flatten(-2)
                    if self.mode=="history":
                        n=F.pad(available.long().cumsum(1)[:,:-1],(0,0,1,0))
                        past=F.pad(u.cumsum(1)[:,:-1],(0,0,0,0,1,0))/n.clamp_min(1).unsqueeze(-1)
                        past=past*available.unsqueeze(-1)
                        if self.disable=="history":
                            past=torch.zeros_like(past)
                        vec=torch.cat((vec,past.flatten(-2)),dim=-1)
                    extra=self.wide[0](vec).reshape_as(u)
                update=update+extra''')
p.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+wide-'+sha(p)+'\n')
