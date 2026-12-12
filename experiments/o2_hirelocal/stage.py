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
        assert mode in ("baseline","hire","localglobal")
        assert config.dim==256 and config.block_order=="O2" and config.causal
        for i,block in enumerate(model.blocks):
            m = block.modality
            assert type(m) is StaticModalityMixing and m.groups==1
            m.mode=mode
            m.disable=""
            zero=m.mixer.weight.new_zeros
            if mode=="hire":
                m.inner=nn.Parameter(zero(4,4))
                m.shift=1 if i==0 else -1
                m.outer=nn.Parameter(zero(4,3,3))
            elif mode=="localglobal":
                m.history_gate=nn.Parameter(zero(4,4))
                m.local_gate=nn.Parameter(zero(4,4))
                m.history_route=nn.Parameter(m.mixer.weight.detach().clone())
        return model''')
patch('            update = route @ self.value(x)','''            u = self.value(x)
            if self.mode=="hire":
                views=u.unflatten(-1,(4,64))
                if self.disable not in ("inner","all"):
                    views=views+self.inner @ F.gelu(views)
                update=route @ views.flatten(-2)
                if self.disable not in ("outer","all"):
                    # Re-index each modality by a different cyclic view offset.
                    aligned=torch.stack([views[:,:,j].roll(j*self.shift,-2) for j in range(3)],dim=2)
                    mixed=(self.outer @ aligned.transpose(2,3)).transpose(2,3)
                    restored=torch.stack([mixed[:,:,j].roll(-j*self.shift,-2) for j in range(3)],dim=2)
                    update=update+restored.flatten(-2)
            elif self.mode=="localglobal" and self.disable!="all":
                local=route @ u
                mask=available.unsqueeze(-1)
                count=F.pad(mask.long().cumsum(1)[:,:-1],(0,0,0,0,1,0))
                history=F.pad(u.cumsum(1)[:,:-1],(0,0,0,0,1,0))/count.clamp_min(1)
                global_msg=self.history_route @ history
                l=local.unflatten(-1,(4,64))
                g=global_msg.unflatten(-1,(4,64))
                if self.disable!="history_gate":
                    local=local+(l*torch.tanh(self.history_gate @ g)).flatten(-2)
                if self.disable!="local_gate":
                    local=local+(g*torch.tanh(self.local_gate @ l)).flatten(-2)
                update=local
            else:
                update=route @ u''')
p.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+hirelocal-'+sha(p)+'\n')
