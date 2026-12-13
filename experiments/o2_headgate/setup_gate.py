import setup_cv
from prepare import sha
from pathlib import Path
p=Path('code/dialogue_mixer/model.py')
s=p.read_text()
def add(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,a+b)

add('                m = block.modality','''
                t=block.temporal
                t.bypass=False
                t.dynamic=os.environ["HEAD_GATE"]=="dynamic"
                t.short_bias=nn.Parameter(torch.zeros(1))
                if t.dynamic:
                    t.change_weight=nn.Parameter(torch.zeros(config.dim))''')
add('        tracks, has_keys = [], []','''
        gain = self.short_bias
        if self.dynamic:
            # Current vs immediately preceding dialogue turn, same slot.
            # A missing predecessor gives only the shared bias.
            prev = F.pad(x[:,:-1],(0,0,1,0))
            gain = gain + (x*prev @ self.change_weight).unsqueeze(-1) / math.sqrt(d)
        gain = 0.5*torch.tanh(gain)
        self.last_gain = gain.detach()''')
a='            tracks.append(projection(mixed))'
assert s.count(a)==1
s=s.replace(a,'''            if not self.bypass:
                short = mixed[..., -(2*d//self.heads):]
                # Subtract self contribution after dropout, retaining its exact mask.
                self_part = (dropped[:,-2:].diagonal(dim1=-2,dim2=-1).unsqueeze(-1)
                             * v[:,-2:]).transpose(1,2).reshape_as(short)
                short = short + gain * (short - self_part)
                mixed = torch.cat((mixed[..., :d-short.size(-1)],short),dim=-1)
            tracks.append(projection(mixed))''')
a='            mixed = (self.attention_dropout(attention) @ v).transpose(1, 2).reshape(b * modalities, length, d)'
assert s.count(a)==2
pos=s.rindex(a)
s=s[:pos]+'            dropped = self.attention_dropout(attention)\n'+s[pos:].replace(a,a.replace('self.attention_dropout(attention)','dropped'),1)
p.write_text(s)
t=p.with_name('train.py')
s=t.read_text()
add('        metrics = evaluate(model, test_loader, device)','''
        if epoch==20:
            (destination / "fixed_predictions.json").write_text(json.dumps(metrics))
            torch.save(model.state_dict(),destination/"fixed.pt")''')
t.write_text(s)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+short-'+sha(p)+'-'+sha(t)+'\n')
