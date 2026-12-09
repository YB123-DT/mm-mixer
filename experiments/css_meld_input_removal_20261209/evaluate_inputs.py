"""Original author CSS MELD checkpoint, fixed-weight raw-input removal inference."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--source', required=True)
p.add_argument('--checkpoint', required=True)
p.add_argument('--pickle', required=True)
p.add_argument('--output', required=True)
a = p.parse_args()
out_path = Path(a.output)
if out_path.exists():
    raise FileExistsError(out_path)
expected_gpu = 'GPU-c38d9fe1-0b58-158f-a289-32d21e96df2e'
assert os.environ.get('CUDA_VISIBLE_DEVICES') == expected_gpu
inventory = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
row = next(line for line in inventory.splitlines() if line.split(',')[0].strip() == '7')
index, uuid, free = [value.strip() for value in row.split(',')]
assert uuid == expected_gpu and int(free) >= 6000
sys.path.insert(0, a.source)
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from model import Transformer_Based_Model
from dataloader import MELDDataset

torch.set_num_threads(1)
torch.backends.cudnn.enabled = False

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()

checkpoint = torch.load(a.checkpoint,map_location='cpu')
args = checkpoint['args']
assert checkpoint['dataset'] == 'MELD'
assert args['Dataset'] == 'MELD' and not args.get('causal_context', False)
model = Transformer_Based_Model('MELD',args['temp'],1024,342,300,args['n_head'],args['rank'],args['order'],
                               n_classes=7,hidden_dim=args['hidden_dim'],n_speakers=9,dropout=args['dropout'])
model.load_state_dict(checkpoint['model_state_dict'],strict=True)
meta = {key:checkpoint[key] for key in ('epoch','best_acc','best_fscore','args','dataset','seed','classification_report','confusion_matrix')}
del checkpoint
gc.collect()
model.cuda().eval()

def state_digest():
    digest = hashlib.sha256()
    for name,tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

initial_state = state_digest()
dataset = MELDDataset(a.pickle,train=False)
loader = DataLoader(dataset,batch_size=args['batch_size'],shuffle=False,collate_fn=dataset.collate_fn,num_workers=0)
combinations = ('TAV','TA','TV','AV','T','A','V')
collected = {key:dict(predictions=[],all_raw_inputs_missing_samples=0) for key in combinations}
labels = []
ids = []
started = time.time()
with torch.no_grad():
    for data in loader:
        text,visual,audio,qmask,umask,target = [value.cuda() for value in data[:-1]]
        speakers = qmask.permute(1,0,2)
        lengths = [int(value.sum()) for value in umask]
        valid = umask.bool()
        labels.extend(target[valid].cpu().tolist())
        ids.extend(data[-1])
        raw = {'T':text,'A':audio,'V':visual}
        for keep in combinations:
            selected = {key:value if key in keep else torch.zeros_like(value) for key,value in raw.items()}
            outputs = model(selected['T'],selected['V'],selected['A'],umask,speakers,lengths)
            prediction = outputs[3].argmax(-1)[valid]
            if keep == 'TAV':
                repeat = model(text,visual,audio,umask,speakers,lengths)[3].argmax(-1)[valid]
                assert torch.equal(prediction,repeat)
            collected[keep]['predictions'].extend(prediction.cpu().tolist())
            present = torch.stack([(value.abs().sum(-1)>0).transpose(0,1) for value in selected.values()],dim=-1)
            collected[keep]['all_raw_inputs_missing_samples'] += int((~present.any(-1) & valid).sum())
assert len(labels) == 2610
assert state_digest() == initial_state
rows = []
for keep, values in collected.items():
    pred = values.pop('predictions')
    assert len(pred) == len(labels)
    cm = confusion_matrix(labels,pred,labels=list(range(7)))
    if keep == 'TAV':
        assert np.array_equal(cm,np.asarray(meta['confusion_matrix']))
        assert round(100*accuracy_score(labels,pred),2) == meta['best_acc']
        assert round(100*f1_score(labels,pred,average='weighted'),2) == meta['best_fscore']
    rows.append(dict(inputs=keep,test_samples=len(labels),**values,
                     weighted_f1=float(f1_score(labels,pred,average='weighted',zero_division=0)),
                     accuracy=float(accuracy_score(labels,pred)),
                     class_f1=f1_score(labels,pred,labels=list(range(7)),average=None,zero_division=0).tolist(),
                     confusion_matrix=cm.tolist()))
result = dict(dataset='meld', model='CSS author original bidirectional',server='biggpu',physical_gpu=7,gpu_uuid=expected_gpu,
              checkpoint=str(Path(a.checkpoint).resolve()),checkpoint_sha256=sha(a.checkpoint),checkpoint_metadata=meta,
              source_files={name:sha(Path(a.source)/name) for name in ('model.py','dataloader.py')},
              pickle=str(Path(a.pickle).resolve()),pickle_sha256=sha(a.pickle),
              test_dialogue_ids=ids,test_dialogue_ids_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),
              parameter_count=sum(value.numel() for value in model.parameters()),state_sha256=initial_state,
              exact_tav_repeat=True,tav_matches_checkpoint_confusion=True,parameters_unchanged=True,
              elapsed_seconds=time.time()-started,rows=rows,
              protocol='No retraining. Original bidirectional author model, main final classifier outputs[3], raw inputs zeroed before forward. Original text-to-audio/vision injection and all hidden branches retained. All 2610 test utterances remain in every denominator.',
              weight_download='https://drive.google.com/file/d/1lSRZb2mLOzjugJExvcOxd7_bKB10LbGz/view',
              distinction='This author checkpoint seed10068 epoch81 is not the missing historical causal seed10073 epoch87 checkpoint with WF1 66.28.')
out_path.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({key:result[key] for key in ('model','parameter_count','elapsed_seconds','rows')}),flush=True)
