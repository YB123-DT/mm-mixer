import setup_cv
from prepare import sha
from pathlib import Path

p=Path('code/dialogue_mixer/model.py')
s=p.read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)

replace('and config.block_order=="O2" and config.causal','and config.block_order=="O2" and not config.causal')
replace('                m = block.modality','''                if os.environ["DIRECTION"]=="split":
                    # Zero logits -> equal weights whenever both directions exist.
                    gate = nn.Linear(config.dim, 2)
                    nn.init.zeros_(gate.weight)
                    nn.init.zeros_(gate.bias)
                    block.temporal.direction = gate
                m = block.modality''')
replace('            attention = masked_softmax(scores - decay * distance, allowed[:, None])','''            logits = scores - decay * distance
            if hasattr(self, "direction"):
                past = positions[None, :] <= positions[:, None]
                left, right = allowed & past, allowed & ~past
                alpha = torch.sigmoid(self.direction(x)[...,index])
                alpha = torch.where(~right.any(-1), torch.ones_like(alpha), alpha)
                alpha = torch.where(~left.any(-1), torch.zeros_like(alpha), alpha)
                alpha = alpha[:,None,:,None]
                attention = alpha * masked_softmax(logits, left[:,None]) + (1-alpha) * masked_softmax(logits, right[:,None])
            else:
                attention = masked_softmax(logits, allowed[:, None])''')
p.write_text(s)
t=p.with_name('train.py')
s=t.read_text()
a='        metrics = evaluate(model, test_loader, device)'
replace(a,a+'''
        if epoch==20:
            (destination / "fixed_predictions.json").write_text(json.dumps(metrics))''')
t.write_text(s)
v=Path('source_commit.txt')
v.write_text(v.read_text().strip()+'+direction-'+sha(p)+'-'+sha(t)+'\n')
