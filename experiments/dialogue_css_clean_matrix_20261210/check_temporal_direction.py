"""Small numerical direction check; not a trained-model performance experiment."""
import ast,json,subprocess
from pathlib import Path
import torch
from torch.nn import functional as F
from dialogue_mixer.model import MixerConfig,SpeakerTemporalMixing
repo=Path(__file__).resolve().parents[2];historical='fcf1192845067f13a533354103dbcbe793a9b250'
old=subprocess.check_output(['git','show',historical+':dialogue_mixer/model.py'],cwd=repo,text=True)
current=(repo/'dialogue_mixer/model.py').read_text()
def temporal_node(source):
    return next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='SpeakerTemporalMixing')
assert ast.dump(temporal_node(old))==ast.dump(temporal_node(current))
torch.set_num_threads(1);torch.manual_seed(23)
x=torch.randn(1,8,3,8,dtype=torch.float64);available=torch.ones(1,8,3,dtype=torch.bool);available[0,2,2]=False
speakers=F.one_hot(torch.tensor([[0,0,1,0,1,1,0,1]]),2).double();records=[]
for causal in [False,True]:
    torch.manual_seed(9)
    model=SpeakerTemporalMixing(MixerConfig('iemocap',dim=8,heads=2,temporal_upgrade=True,causal=causal,dropout=0,attention_dropout=0)).double().eval()
    with torch.no_grad():
        direct=model(x,available,speakers)
        reversed_output=model(x.flip(1),available.flip(1),speakers.flip(1)).flip(1)
    delta=(direct-reversed_output).abs().max().item()
    if not causal:assert delta<1e-12
    else:assert delta>1e-3
    records.append(dict(causal=causal,max_abs_difference_after_reversal_and_unreversal=delta))
print(json.dumps(dict(state='verified',scope='synthetic fixed-feature temporal module, float64; no performance causality claim',historical_source_commit=historical,temporal_AST_identical_to_historical=True,records=records),indent=2))
