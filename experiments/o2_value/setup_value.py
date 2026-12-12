"""Replace only cross-slot deviation projection, optionally untie its six edges."""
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

change('model.py', [('            update = route @ self.value(x)', '''            mask = available.unsqueeze(-1)
            n = mask.sum(-2, keepdim=True).clamp_min(1)
            u = self.value(x)
            mean = u.sum(-2, keepdim=True)/n
            v = self.diff_value(x)
            diff = v-v.sum(-2, keepdim=True)/n
            rms = (v.square().sum((-2,-1),keepdim=True)/(n*v.size(-1))+1e-12).sqrt()
            diff = F.softshrink(diff/rms, lambd=0.25)*rms
            dr = route*self.off
            if self.detail is not None:
                dr = torch.zeros_like(self.mixer.weight).masked_scatter(self.off, self.detail)*allowed
            diag = route.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            update = diag*u + (route*self.off) @ (mean*mask) + dr @ (diff*mask)'''),
('        return DialogueMMMixer(config)','''        import os, copy
        model = DialogueMMMixer(config)
        mode = os.environ["AXIS_MODE"]
        assert mode in ("G1","G2")
        for block in model.blocks:
            m = block.modality
            assert type(m) is StaticModalityMixing and m.groups==1
            m.register_buffer("off", ~torch.eye(3,dtype=torch.bool))
            m.diff_value = copy.deepcopy(m.value)
            m.detail = nn.Parameter(m.mixer.weight.detach()[m.off].clone()) if mode=="G2" else None
        return model''')])
change('surgery.py', [('params=[block.modality.value.weight for block in model.blocks]',
'''params=[p for b in model.blocks for p in (b.modality.value.weight,b.modality.diff_value.weight)]'''),
("('audit','project')","('G1','G2')"),
("        if mode=='project':\n            g.copy_(new)","")])
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+value-'+sha(root/'model.py')+'-'+sha(root/'surgery.py')+'\n')
