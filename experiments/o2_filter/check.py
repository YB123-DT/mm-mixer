import os
import sys
import json
from prepare import base, lag
import torch
sys.path.insert(0,'code')
from dialogue_mixer.model import build_model, MixerConfig

torch.set_num_threads(1)
for ds in ('iemocap','meld'):
    cfg=json.loads((base/f'runs/{ds}_O2_seed0/config.json').read_text())
    x=torch.randn(2,6,3,256)
    a=torch.ones(2,6,3,dtype=torch.bool)
    a[0,2,1]=False
    a[1,4:]=False
    sp=torch.eye(2)[torch.arange(6)%2].expand(2,-1,-1)
    for mode in ('static','dynamic'):
        os.environ['FILTER_MODE']=mode
        torch.manual_seed(42)
        m=build_model(MixerConfig(**cfg['model'])).eval()
        assert sum(p.numel() for p in m.parameters())==cfg['parameter_count']+36+1536
        if mode=='static':
            state={k:v.clone() for k,v in m.state_dict().items()}
        else:
            assert all(torch.equal(state[k],v) for k,v in m.state_dict().items())
        for b in m.blocks:
            g=b.selector(x,a)
            assert g[a].eq(1).all()
            h=b(x,a,sp,None)[0]
            assert h[~a].eq(0).all()
            h.square().mean().backward()
            assert b.selector.weight.grad.isfinite().all() and b.selector.weight.grad.abs().sum()>0
            with torch.no_grad():
                b.selector.weight.normal_(0,0.08)
                b.modality.lag.normal_()
                h=b(x,a,sp,None)[0]
                torch.testing.assert_close(h[:,:4], b(x[:,:4],a[:,:4],sp[:,:4],None)[0])
                torch.testing.assert_close(h,b(x*a.unsqueeze(-1),a,sp,None)[0])
                assert torch.equal(b.selector(x,a),b.selector(-x,a))==(mode=='static')
        print(ds,mode,'ok')
