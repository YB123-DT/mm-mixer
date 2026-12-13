import math
import torch
from torch.nn import functional as F
from .model import SpeakerTemporalMixing, MaskedModalityIdentity, masked_softmax


class Joint(SpeakerTemporalMixing):
    def forward(self, value, available, speakers):
        b,l,m,d=value.shape
        n=l*m
        active=available.reshape(b,n)
        x=self.norm(value).reshape(b,n,d)*active.unsqueeze(-1)
        q,k,v=(t.transpose(1,2) for t in self.qkv(x).reshape(b,n,3,self.heads,d//self.heads).unbind(2))
        logits=(q@k.transpose(-1,-2))/math.sqrt(d//self.heads)
        idx=torch.arange(n,device=value.device)
        time,slot=idx//m,idx%m
        lag=time[:,None]-time[None,:]
        allowed=(lag>=0)&active[:,:,None]&active[:,None,:]
        if self.mode=='J2':
            allowed=allowed&((lag==0)|(slot[:,None]==slot[None,:]))
        same=((speakers@speakers.transpose(1,2))>.5).repeat_interleave(m,1).repeat_interleave(m,2)
        tracks,has=[],[]
        for r,rel in enumerate((same,~same)):
            mask=allowed&rel
            decay=F.softplus(self.raw_decay[:,r,:])[slot].T.unsqueeze(-1)
            attn=masked_softmax(logits-decay*lag.abs(),mask[:,None])
            mixed=(self.attention_dropout(attn)@v).transpose(1,2).reshape(b,n,d)
            tracks.append((self.output_inter if r else self.output_intra)(mixed))
            has.append(mask.any(-1,keepdim=True))
        gate=torch.sigmoid(self.gate(torch.cat((x,*tracks),dim=-1)))
        gate=torch.where(~has[1],torch.ones_like(gate),gate)
        gate=torch.where(~has[0],torch.zeros_like(gate),gate)
        update=gate*tracks[0]+(1-gate)*tracks[1]
        return self._residual(value,update.reshape_as(value),available)


def install(model,config,mode):
    assert mode in ('J0','J1','J2')
    assert config.causal and config.temporal_upgrade and config.speaker_decoupling
    if mode!='J0':
        with torch.random.fork_rng(devices=[]):
            for block in model.blocks:
                joint=Joint(config)
                joint.load_state_dict(block.temporal.state_dict(),strict=True)
                joint.mode=mode
                block.temporal=joint
                block.modality=MaskedModalityIdentity()
    return model
