"""Check that the only difference from four teachers is the TAV component."""
from pathlib import Path
import json
import torch

torch.set_num_threads(1)
def load(path):
    return torch.load(path,map_location='cpu',weights_only=False)

for ds in ('iemocap','f4','f1','meldA','meldB'):
    name=f'{ds}_brier.pt'
    four=load(Path('../O2_LOMOFour_20261216')/name)
    six=load(name)
    assert list(four)==list(six)
    w=json.loads(Path(name).with_suffix('.json').read_text())['weights'][0]
    if ds in ('f1','f4'):
        tav=load(Path('../O2_ViewTransfer_20261215')/f'{ds}.pt')
        assert list(tav)==list(six)
        t=torch.cat(list(tav.values()),dim=1)
    else:
        short='meld' if ds.startswith('meld') else ds
        replay=load(Path('../O2_KDHigh_20261213')/short/'train_T3.pt')
        t=(replay['p'] if short=='meld' else replay[0]).transpose(0,1)
        y=replay['y'] if short=='meld' else replay[2]
        assert torch.equal(y,torch.cat([v[1] for v in six.values()]))
    expected=w*(t.mean(0)-t[2])
    observed=torch.cat([six[k][0]-four[k][0] for k in six])
    torch.testing.assert_close(observed,expected,atol=2e-6,rtol=0)
    print(ds,'mean total variation',observed.abs().sum(-1).mean().item()/2)
