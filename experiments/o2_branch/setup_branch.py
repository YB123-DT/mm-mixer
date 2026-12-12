"""Stage the original training audit with independent off-diagonal routes."""
from pathlib import Path
from prepare import sha
import stage

root=Path('code/dialogue_mixer')
def change(file,pairs):
    p=root/file
    s=p.read_text()
    for a,b in pairs:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    p.write_text(s)

change('model.py', [('            update = route @ self.value(x)', '''            u = self.value(x)
            mask = available.unsqueeze(-1)
            n = mask.sum(-2, keepdim=True).clamp_min(1)
            mean = u.sum(-2, keepdim=True)/n
            diff = u-mean
            if self.shrink:
                rms = (u.square().sum((-2,-1),keepdim=True)/(n*u.size(-1))+1e-12).sqrt()
                diff = F.softshrink(diff/rms, lambd=0.25)*rms
            dr = torch.zeros_like(self.mixer.weight).masked_scatter(self.off, self.detail)
            diag = route.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            update = diag*u + (route*self.off) @ (mean*mask) + (dr*allowed) @ (diff*mask)'''),
('        return DialogueMMMixer(config)','''        import os
        model = DialogueMMMixer(config)
        for block in model.blocks:
            m = block.modality
            assert type(m) is StaticModalityMixing and m.groups==1
            m.register_buffer("off", ~torch.eye(3,dtype=torch.bool))
            m.detail = nn.Parameter(m.mixer.weight.detach()[m.off].clone())
            m.shrink = os.environ["AXIS_MODE"] != "linear"
        return model''')])
change('surgery.py', [('params=[block.modality.value.weight for block in model.blocks]',
'''params=[p for b in model.blocks for p in (b.modality.mixer.weight,b.modality.detail)]'''),
('return counts, list(zip(params,*grads))','''parts=[]
    for p,r,h in zip(params,*grads):
        mask=model.blocks[0].modality.off if p.ndim==2 else torch.ones_like(p,dtype=torch.bool)
        parts.append((p,mask,r[mask],h[mask]))
    return counts,parts'''),
("('audit','project')","('linear','shrink','project')"),
('for p,r,h in parts:', 'for p,mask,r,h in parts:'),
('g=p.grad','g=p.grad[mask]'),
('g.copy_(new)','p.grad[mask]=new'),
('for (p,r,h),','for (p,mask,r,h),'),
('descent=old-p','descent=(old-p)[mask]')])
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+branch-'+sha(root/'model.py')+'-'+sha(root/'surgery.py')+'\n')
