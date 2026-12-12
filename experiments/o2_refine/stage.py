"""Extend the immutable tied O2 setup, preserving initialization and RNG."""
import setup_iter as init
from pathlib import Path
from prepare import sha,base
p=init.p
s=p.read_text()
def patch(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
patch("        if mode != 'baseline':",'''        model.deep = mode in ('R1','R3')
        model.dual = mode in ('R2','R3')
        if model.dual:
            with torch.random.fork_rng(devices=[]):
                model.feedback = nn.Linear(config.classes, 3 * config.dim, bias=False)
                model.carry = nn.Linear(config.classes, config.classes, bias=False)
                nn.init.zeros_(model.feedback.weight)
                nn.init.zeros_(model.carry.weight)
        if mode in ('R1','R2','R3'):
            assert config.fusion_mode == "concat" and config.classifier_head == "linear"
            mode = 's4'
        if mode != 'baseline':''')
patch('        initial = hidden','''        initial = hidden
        answers = []''')
patch('            if index and self.restart:', '''            if index and self.dual:
                prob = answers[-1].softmax(-1)
                correction = self.feedback(prob - 1. / prob.size(-1)).reshape_as(hidden)
                hidden = hidden + correction * dropped.unsqueeze(-1)
            if index and self.restart:''')
patch('            routes.append(route)','''            routes.append(route)
            answer = self.classifier((hidden * dropped.unsqueeze(-1)).flatten(-2))
            if index and self.dual:
                answer = answer + self.carry(answers[-1])
            answers.append(answer * valid.unsqueeze(-1))''')
patch('        logits = self.classifier(classifier_features) * valid.unsqueeze(-1)','        logits = answers[-1]')
patch('        return output','''        output.update(answers=answers, deep=self.deep)
        return output''')
p.write_text(s)
loss=p.with_name('loss.py')
assert sha(loss)=='49c802cfa6c17fecdd87a1c11d3fb5b6f563245ef491086f0bfaa9e7bf5b214f'
s=loss.read_text()
patch('    main = F.cross_entropy(logits[valid], targets, weight=weights)','''    if output.get("deep", False):
        main = torch.stack([F.cross_entropy(z[valid], targets, weight=weights)
                            for z in output["answers"]]).mean()
    else:
        main = F.cross_entropy(logits[valid], targets, weight=weights)''')
loss.write_text(s)
Path('source_commit.txt').write_text((base/'source_commit.txt').read_text().strip()+'+refine-'+sha(p)+'-'+sha(loss)+'\n')
