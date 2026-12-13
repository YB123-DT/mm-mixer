"""Add a matched relation readout only in the last temporal block."""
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
                t.relation_mode=os.environ['RELATION_MODE'] if i==1 else None
                if i==1:
                    t.relation=nn.ModuleList([
                        nn.Sequential(nn.Linear(config.dim,64,bias=False),nn.GELU(),
                                      nn.Linear(64,config.dim,bias=False)) for _ in range(2)])
                    for branch in t.relation:
                        nn.init.zeros_(branch[-1].weight)''')
add('        tracks, has_keys = [], []','''
        relation_update = None''')
add('            has_keys.append(allowed.any(-1, keepdim=True))','''
            if self.relation_mode and not self.bypass:
                strict = allowed & (positions[None,:] < positions[:,None])
                # Mean across heads AFTER normalizing each strictly past distribution.
                weights = masked_softmax(scores - decay * distance, strict[:,None]).mean(1)
                context = weights @ x
                message = x - context if self.relation_mode=="contrast" else context
                extra = self.relation[index](message) * strict.any(-1,keepdim=True)
                relation_update = extra if relation_update is None else relation_update + extra''')
add('        update = gate * tracks[0] + (1 - gate) * tracks[1]','''
        if relation_update is not None:
            update = update + relation_update''')
p.write_text(s)
t=p.with_name('train.py')
s=t.read_text()
add('        metrics = evaluate(model, test_loader, device)','''
        if epoch==20:
            (destination/"fixed_predictions.json").write_text(json.dumps(metrics))
            torch.save(model.state_dict(),destination/"fixed.pt")''')
t.write_text(s)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+relation-'+sha(p)+'-'+sha(t)+'\n')
