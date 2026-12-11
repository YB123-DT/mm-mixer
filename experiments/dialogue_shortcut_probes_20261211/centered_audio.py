"""Offline dialogue-speaker centering with original physical-mask preservation."""
import torch
from dialogue_mixer.data import CSSDialogueDataset
from unimodal import UnimodalCausal

def center_audio(audio,speakers,threshold=1e-6):
 present=torch.linalg.vector_norm(audio.float(),dim=-1)>threshold
 result=torch.zeros_like(audio);counts={}
 for sp in speakers.unique():
  use=(speakers==sp)&present;n=int(use.sum());counts[int(sp)]=n
  if n:result[use]=audio[use]-audio[use].mean(0,keepdim=True)
 return result,present,counts
class CenteredDataset(CSSDialogueDataset):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self.centering_counts=[]
  for item in self._items:
   item['physical_available']=torch.stack([torch.linalg.vector_norm(item[m].float(),dim=-1)>1e-6 for m in 'tav'],-1)
   item['a'],present,counts=center_audio(item['a'],item['qmask'].argmax(-1));assert torch.equal(present,item['physical_available'][:,1]);self.centering_counts.append(dict(dialogue_id=str(item['dialogue_id']),speaker_counts=counts,singleton_groups=sum(n==1 for n in counts.values())))
class CenteredAudio(UnimodalCausal):
 def forward(self,batch):
  assert self.modality=='a';valid=batch['umask'].bool();present=batch['physical_available'][...,1]&valid;raw=torch.where(valid.unsqueeze(-1),batch['a'],torch.zeros_like(batch['a']))
  h=(self.projection(raw)*present.unsqueeze(-1)).unsqueeze(2);available=present.unsqueeze(-1)
  for block in self.blocks:h=block(h,available,batch['qmask'].to(h.dtype))
  h=h.squeeze(2);return dict(logits=self.classifier(h),hidden=h,available=present,umask=valid)
