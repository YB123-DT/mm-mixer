"""Apply a parameter-free dialogue mean correction to second-block outgoing messages."""
import setup_cv
from prepare import sha
from pathlib import Path

p=Path('code/dialogue_mixer/model.py')
s=p.read_text()
def patch(a,b,count=1):
    global s
    assert s.count(a)==count,a
    s=s.replace(a,b)

a='                m.layer_index=i'
patch(a,a+'''
                m.diff=os.environ["EDGE_POLICY"] if i==1 else "none"''')
a='def forward(self, value, available, uncertainty):\n        x = self.norm(value) * available.unsqueeze(-1)\n        allowed = available.unsqueeze(-1) & available.unsqueeze(-2)\n        if self.groups == 1:'
patch(a,a.replace('uncertainty):','uncertainty, speakers=None):'))
a='self.modality(value, available, uncertainty, *modality_args)'
patch(a,'self.modality(value, available, uncertainty, *modality_args, **({"speakers": speakers} if type(self.modality) is StaticModalityMixing else {}))',3)
a='            update = route @ u'
patch(a,a+'''
            if self.diff != "none" and self.disable != "all":
                same = (speakers @ speakers.transpose(1,2)) > .5
                history = torch.ones_like(same).tril(-1)
                sources = (1,) if self.diff == "audio" else (0,1,2)
                for src in sources:
                    valid = history & available[:,None,:,src]
                    active = (valid & same).any(-1)
                    mean = (valid.to(u.dtype) @ u[:,:,src]) / valid.sum(-1,keepdim=True).clamp_min(1)
                    # route already excludes unavailable senders and recipients.
                    cross = route[...,src] * (torch.arange(3,device=u.device) != src)
                    update = update - (cross * active.unsqueeze(-1)).unsqueeze(-1) * mean.unsqueeze(-2)''')
p.write_text(s)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+diff-'+sha(p)+'\n')
