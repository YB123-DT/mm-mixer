import torch
from run import read, base, MixerConfig, build_model, CSSDialogueDataset, collate_dialogues


def check(ds,device):
    cfg=read(base/f'runs/{ds}_O2_seed0/config.json')
    c=MixerConfig(**cfg['model'])
    model=build_model(c).to(device)
    assert sum(p.numel() for p in model.parameters())==cfg['parameter_count']+12
    data=CSSDialogueDataset(cfg['training']['pickle'],ds,'train',dialogue_ids=cfg['train_dialogue_ids'])
    raw=collate_dialogues([data[i] for i in range(4)])
    batch={k:raw[k].to(device) for k in ('t','a','v','qmask','umask','labels')}
    batch['v'][:,0]=0
    for train in (True,False):
        model.train(train)
        model.use_paths=False
        torch.manual_seed(84)
        ref=model(batch)
        rnd=torch.rand(8,device=device)
        model.use_paths=True
        torch.manual_seed(84)
        out=model(batch)
        assert torch.equal(rnd,torch.rand(8,device=device))
        assert torch.equal(out['logits'],ref['logits'])
    coeff=model.blocks[1].modality.path_coeff
    out['logits'].square().mean().backward()
    assert (coeff.grad!=0).all() and coeff.grad.isfinite().all()
    torch.optim.SGD([coeff],lr=1).step()
    assert (coeff!=0).all()
    with torch.no_grad():
        x=torch.randn(2,7,3,256,device=device)
        a=torch.rand(2,7,3,device=device)>.15
        sp=torch.eye(2,device=device)[torch.arange(7)%2].expand(2,-1,-1)
        x=x*a.unsqueeze(-1)
        h=model.blocks[0](x,a,sp,None)[0]
        msgs=model.path_messages(x,a,sp,h,None)
        m=model.blocks[1].modality
        coeff.normal_()
        y=m(h,a,None)[0]
        for idx,sign in enumerate((1,-1)):
            for mid in range(3):
                src=(mid+sign)%3
                cut=torch.zeros(3,3,device=device,dtype=torch.bool)
                cut[mid,src]=True
                alt=model.blocks[0](x,a,sp,cut)[0]
                diff=(m.value(m.norm(h))-m.value(m.norm(alt)))[:,:,mid]*a[:,:,mid,None]
                torch.testing.assert_close(msgs[idx][:,:,mid],diff)
                for j,dst in enumerate((src,3-mid-src)):
                    y[:,:,dst]+=coeff[idx,mid,j]*diff*a[:,:,dst,None]
        torch.testing.assert_close(m(h,a,msgs)[0],y,atol=2e-6,rtol=1e-5)
        orig=model(batch)
        assert orig['hidden'][~orig['available']].eq(0).all()
        for key in 'tav':
            batch[key][:,2:]=0
        torch.testing.assert_close(orig['logits'][:,:2],model(batch)['logits'][:,:2])
    print('ok',ds,device)


if __name__=='__main__':
    torch.set_num_threads(1)
    for ds in ('iemocap','meld'):
        check(ds,'cuda')
