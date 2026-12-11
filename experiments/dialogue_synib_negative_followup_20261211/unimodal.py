"""Independent one-stream causal L+D reference; no fusion or other modalities."""
import torch
from torch import nn
from dialogue_mixer.model import MixerConfig,SpeakerTemporalMixing
class UnimodalBlock(nn.Module):
    def __init__(self,config,modality):
        super().__init__()
        self.temporal=SpeakerTemporalMixing(config)
        index='tav'.index(modality)
        # The existing temporal implementation infers stream count from input.
        # Keep only this stream's relation/head decays; no unused modal entries.
        self.temporal.raw_decay=nn.Parameter(self.temporal.raw_decay[index:index+1].detach().clone())
        self.norm=nn.LayerNorm(config.dim)
        self.ffn=nn.Sequential(nn.Linear(config.dim,config.ffn_ratio*config.dim),nn.GELU(),nn.Dropout(config.dropout),nn.Linear(config.ffn_ratio*config.dim,config.dim),nn.Dropout(config.dropout))
    def forward(self,value,available,speakers):
        value=self.temporal(value,available,speakers)
        return (value+self.ffn(self.norm(value)))*available.unsqueeze(-1)
class UnimodalCausal(nn.Module):
    def __init__(self,dataset,modality,dim=256,heads=8,layers=2,dropout=.5,attention_dropout=.1):
        super().__init__()
        if modality not in 'tav' or len(modality)!=1:raise ValueError('one modality required')
        self.modality=modality
        self.config=MixerConfig(dataset,dim=dim,heads=heads,layers=layers,dropout=dropout,attention_dropout=attention_dropout,modality_dropout=0.,causal=True,temporal_upgrade=True,modality_mixing='none',dynamic_modality=False,auxiliary_entropy=False,auxiliary_supervision=False,router_entropy='none',fusion_entropy='none')
        width=self.config.input_dims[modality]
        self.projection=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,dim),nn.GELU(),nn.Dropout(dropout))
        self.blocks=nn.ModuleList(UnimodalBlock(self.config,modality) for _ in range(layers))
        self.classifier=nn.Linear(dim,self.config.classes)
    def forward(self,batch):
        valid=batch['umask'].bool();raw=torch.where(valid.unsqueeze(-1),batch[self.modality],torch.zeros_like(batch[self.modality]))
        present=(torch.linalg.vector_norm(raw.float(),dim=-1)>self.config.missing_threshold)&valid
        hidden=(self.projection(raw)*present.unsqueeze(-1)).unsqueeze(2);available=present.unsqueeze(-1)
        for block in self.blocks:hidden=block(hidden,available,batch['qmask'].to(hidden.dtype))
        hidden=hidden.squeeze(2)
        return dict(logits=self.classifier(hidden),hidden=hidden,available=present,umask=valid)
