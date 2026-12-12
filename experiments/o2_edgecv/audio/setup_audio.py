import setup_cv
from prepare import sha
from pathlib import Path

p=Path('code/dialogue_mixer/model.py')
s=p.read_text()
a='            route = self.mixer.weight.expand(*value.shape[:2], 3, 3) * allowed'
b='            m.layer_index=i'
assert s.count(a)==s.count(b)==1
s=s.replace(a,a+'''
            if getattr(self,"cut_audio",False):
                route = route * self.audio_mask''').replace(b,b+'''
                m.cut_audio=(i==1 and os.environ.get("EDGE_POLICY")=="audio1")
                m.register_buffer("audio_mask",torch.tensor([[1,0,1],[1,1,1],[1,0,1]],dtype=torch.bool),persistent=False)''')
p.write_text(s)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+audio-'+sha(p)+'\n')
