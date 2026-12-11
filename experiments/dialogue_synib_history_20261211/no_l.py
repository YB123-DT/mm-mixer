"""Remove only downstream temporal mixing; keep the reference pointwise FFNs."""
from unimodal import UnimodalCausal
class PointwiseBlock(__import__('torch').nn.Module):
 def __init__(self,block):
  super().__init__();self.norm=block.norm;self.ffn=block.ffn
 def forward(self,value,available,speakers):
  return (value+self.ffn(self.norm(value)))*available.unsqueeze(-1)
class UnimodalNoL(UnimodalCausal):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  # Construct all original modules first, preserving retained initialization/RNG.
  for i,block in enumerate(self.blocks):self.blocks[i]=PointwiseBlock(block)
