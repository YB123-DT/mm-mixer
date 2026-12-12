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
        assert mode in ("baseline","separate","joint")
        assert config.dim==256 and config.block_order=="O2"
        for block in model.blocks:
            m = block.modality
            assert type(m) is StaticModalityMixing and m.groups==1
            if mode=="baseline":
                continue
            w=m.mixer.weight.detach().clone()
            del m.mixer
            m.register_buffer("initial",w)
            m.register_buffer("same_view",torch.eye(4,dtype=torch.bool).repeat(3,3))
            m.routes=nn.Parameter(w.repeat(4,1,1))
            if mode=="joint":
                m.cross=nn.Parameter(w.new_zeros(108))
        return model''')
patch('''            route = self.mixer.weight.expand(*value.shape[:2], 3, 3) * allowed
            update = route @ self.value(x)''','''            if hasattr(self,"routes"):
                route = self.initial * allowed
                u = self.value(x)
                # Keep the original GEMM as reference for exact equality at step zero.
                update = route @ u
                delta = torch.diag_embed((self.routes-self.initial).permute(1,2,0))
                delta = delta.permute(0,2,1,3).reshape(12,12)
                if hasattr(self,"cross"):
                    delta = delta.masked_scatter(~self.same_view,self.cross)
                # Masked source values are zero, and targets are masked on return.
                update = update + (delta @ u.unflatten(-1,(4,64)).flatten(-3,-2)).reshape_as(u)
                route = (torch.kron(self.initial,torch.eye(4,device=u.device,dtype=u.dtype))+delta) * allowed.repeat_interleave(4,-1).repeat_interleave(4,-2)
            else:
                route = self.mixer.weight.expand(*value.shape[:2], 3, 3) * allowed
                update = route @ self.value(x)''')
p.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+views-'+sha(p)+'\n')
