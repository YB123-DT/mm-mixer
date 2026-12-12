"""Build held-session validation training from the isolated wide experiment."""
import stage
from pathlib import Path
from prepare import sha
root=Path('code/dialogue_mixer')
p=root/'model.py'
s=p.read_text()
def replace(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
replace('("baseline","dense","shuffle","history")','("baseline","shuffle","drop","tokens")')
replace('m.mode=mode','''m.mode="shuffle" if mode!="baseline" else mode
                m.strategy=mode''')
replace('if mode=="baseline":','''if mode=="tokens":
                    m.selector=nn.Parameter(torch.zeros(4,4,64))
                if mode=="baseline":''')
replace('width=768 if mode=="dense" else 192 if mode=="shuffle" else 1536','width=192')
replace('units=4 if mode=="shuffle" else 1','units=4')
replace('                    views=grouped.transpose(2,3).flatten(-2)','''                    weights=None
                    if self.strategy=="tokens" and self.disable!="selection":
                        # Learned latent slots read from channel groups and write back with the same scores.
                        scores=torch.einsum("blmjd,ijd->blmij",grouped,self.selector)/8.
                        weights=(scores+torch.eye(4,device=u.device)*2.).softmax(-1)
                        grouped=weights @ grouped
                    views=grouped.transpose(2,3).flatten(-2)''')
replace('                    z=z.unflatten(-1,(3,64)).transpose(2,3)','''                    z=z.unflatten(-1,(3,64)).transpose(2,3)
                    if weights is not None:
                        z=weights.transpose(-1,-2) @ z''')
replace('                update=update+extra','''                if self.strategy=="drop" and self.training:
                    # Locked mask per dialogue and layer. Independent stream from existing dropout.
                    if not hasattr(self,"drop_rng"):
                        self.drop_rng=torch.Generator(device=u.device)
                        self.drop_rng.manual_seed(torch.initial_seed()+700+self.layer_index)
                    keep=torch.rand((u.shape[0],1,1,1),device=u.device,generator=self.drop_rng)>=0.5
                    extra=extra*keep*2.
                update=update+extra''')
p.write_text(s)
t=root/'train.py'
s=t.read_text()
assert sha(t)=='fb3452b170fc56bd01aa45ba7921d356848508445f9784b10dbf23aeb1ad73ef'
s=s.replace('args.dataset, "test", dialogue_ids=args.test_ids','args.dataset, "dev", dialogue_ids=args.dev_ids')
s=s.replace('"test_dialogue_ids": test.dialogue_ids','"dev_dialogue_ids": test.dialogue_ids').replace('best_test','best_dev').replace('strict_peak_test','strict_peak_dev')
t.write_text(s)
Path('source_commit.txt').write_text((stage.base/'source_commit.txt').read_text().strip()+'+cv-'+sha(p)+'-'+sha(t)+'\n')
