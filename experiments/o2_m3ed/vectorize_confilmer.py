"""Replace the per-row cosine loop in a private copy of ConFilMER after checking gradients."""
import torch
from pathlib import Path

p = Path('native/model_hyper_our.py')
s = p.read_text()
a = s.index('        utt_len = x1.size()[0]')
b = s.index('        attention_weights = F.softmax(s1',a)
new = '''        norms = x1.norm(dim=-1)
        s1 = (x1 @ x1.T) / (1e-6 + norms[:,None] * norms[None,:])
'''
torch.manual_seed(0)
x = torch.randn(64,512,requires_grad=True)
r = torch.stack([torch.einsum('bu,u->b',x,k)/(1e-6+x.norm(dim=-1)*k.norm()) for k in x])
scope = {'x1':x}
exec(new.replace('        ',''),scope)
t = scope['s1']
torch.testing.assert_close(r,t)
g = torch.randn_like(r)
torch.testing.assert_close(torch.autograd.grad(r,x,g)[0],torch.autograd.grad(t,x,g)[0])
p.write_text(s[:a]+new+s[b:])
