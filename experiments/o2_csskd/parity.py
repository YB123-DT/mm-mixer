"""Compare CSS scalar loss, three weights and gradients on the same synthetic heads."""
import ast,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from distill import terms,project
source=Path(sys.argv[1]).read_bytes()
tree=ast.parse(source)
tree.body=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('MaskedKLDivLoss','MaskedNLLLoss','PGM')]
assert len(tree.body)==3
env=dict(torch=torch,nn=nn,np=np)
exec(compile(tree,'CSS/model.py','exec'),env)
torch.manual_seed(42)
x=torch.randn(3,7,3,16,device='cuda',requires_grad=True)
z=nn.Linear(48,6).cuda()(x.flatten(2))
mask=torch.arange(7,device='cuda')[None,:]<torch.tensor([7,5,2],device='cuda')[:,None]
labels=torch.randint(0,6,mask.shape,device='cuda')
m=nn.Module()
m.students=nn.ModuleList(nn.Linear(16,6) for _ in range(3)).cuda()
logp=[h(x[:,:,i]).log_softmax(-1) for i,h in enumerate(m.students)]
prob=z.softmax(-1)
outputs=(*logp,z.log_softmax(-1),prob,*logp,prob)
report={'css_model_sha256':hashlib.sha256(source).hexdigest()}
for mode in ('pgm','weighted'):
    m.kd_mode=mode
    weight=None if mode=='pgm' else z.new_tensor([1/.086747,1/.144406,1/.227883,1/.160585,1/.127711,1/.252668])
    ref=env['PGM'](env['MaskedNLLLoss'](weight),env['MaskedKLDivLoss']())
    expected,alpha,tasks=ref(outputs,labels.flatten(),mask.float(),[x])
    actual=terms(m,dict(logits=z,hidden=x,umask=mask),labels)
    w=project(actual,[x])
    loss=w@torch.stack(actual)
    torch.testing.assert_close(torch.stack(tasks),torch.stack(actual))
    torch.testing.assert_close(w,alpha,atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(loss,expected)
    grads=[torch.autograd.grad(r,x,retain_graph=True)[0] for r in (loss,expected)]
    torch.testing.assert_close(*grads)
    report[mode]=dict(loss_diff=abs((loss-expected).item()),weight_diff=(alpha-w).abs().max().item(),
                      grad_diff=(grads[0]-grads[1]).abs().max().item())
print(json.dumps(report,indent=2))
Path('parity.json').write_text(json.dumps(report,indent=2)+'\n')
