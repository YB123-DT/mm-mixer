"""Run one predeclared loss with an O2 reference configuration on biggpu."""
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from objectives import objective

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dialogue_mixer.model import MixerConfig, build_model
from dialogue_mixer.data import CSSDialogueDataset, collate_dialogues
from dialogue_mixer.train import validate_biggpu_devices, move_batch

root = Path.cwd().parent
ds, variant, seed = sys.argv[1:]
seed = int(seed)
out = root/'runs'/f'{ds}_{variant}_{seed}'
out.mkdir()
gpu = os.environ['CUDA_VISIBLE_DEVICES']
validate_biggpu_devices(gpu,subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True))
ref = root.parent/'MM_Mixer_DialogueCSS_BlockOrder_20261211'/'runs'/f'{ds}_O2_seed{seed}'
cfg = json.loads((ref/'config.json').read_text())
args = cfg['training']
c = MixerConfig(**cfg['model'])
assert c.block_order=='O2' and not c.use_auxiliary_supervision and not args['class_weight']
assert args['seed']==seed and args['lr_scheduler']=='cosine' and args['batch_size']==32
epochs = args['epochs']
policy = dict(method='CE')
if variant=='DARTS':
    policy = dict(method=variant, epochs=epochs, warmup=epochs//20, hi=.7, lo=.3,
                  lambda_correct=1., lambda_wrong=[2.,3.], rivals='all')
elif variant!='CE':
    policy = dict(method='LA',tau={'LA25':.25,'LA50':.5,'LA75':.75}[variant])


def save(name, obj):
    (out/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def predict(model):
    model.eval()
    labels, logits = [], []
    for raw in test_loader:
        batch = move_batch(raw,'cuda')
        mask = batch['umask'].bool()
        labels.append(batch['labels'][mask].cpu())
        logits.append(model(batch)['logits'][mask].cpu())
    return torch.cat(labels),torch.cat(logits)


random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(1)
torch.cuda.manual_seed_all(seed)
assert sha(args['pickle'])==cfg['pickle_sha256']
train, test = [CSSDialogueDataset(args['pickle'],ds,k,dialogue_ids=cfg[k+'_dialogue_ids']) for k in ('train','test')]
assert not set(train.dialogue_ids)&set(test.dialogue_ids)
train_loader = DataLoader(train,batch_size=32,shuffle=True,collate_fn=collate_dialogues)
test_loader = DataLoader(test,batch_size=32,shuffle=False,collate_fn=collate_dialogues)
counts = torch.bincount(torch.cat([row['labels'] for row in train]),minlength=c.classes)
assert counts.tolist()==cfg['train_class_counts'] and counts.min()>0
prior=(counts/counts.sum()).cuda()
model=build_model(c).cuda()
opt=torch.optim.AdamW(model.parameters(),lr=args['lr'],weight_decay=args['weight_decay'])
scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
save('config',dict(training=dict(args,selection="fixed_early_and_last",output=str(out)),model=cfg['model'],
                   policy=policy,classes=cfg['classes'],train_counts=counts.tolist(),pickle_sha256=cfg['pickle_sha256'],
                   ref_sha=sha(ref/'config.json'),source=(root/'source_commit.txt').read_text().strip(),
                   gpu=gpu,torch=torch.__version__,numpy=np.__version__,python=sys.version))
history=[]
trajectory = []
record_curve = os.environ.get("O2_TRAJECTORY") == "1"
if record_curve:
    previous = root.parent/"MM_Mixer_O2Losses_20261212"/"runs"/out.name
    saved_y = json.loads((ref/"best_test_predictions.json").read_text())["labels"]
for epoch in range(1,epochs+1):
    model.train()
    total=n=0
    for raw in train_loader:
        batch=move_batch(raw,'cuda')
        opt.zero_grad(set_to_none=True)
        mask=batch['umask'].bool()
        z=model(batch)['logits'][mask]
        y=batch['labels'][mask]
        loss=objective(z,y,model.classifier.weight,prior,policy,epoch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        total+=loss.item()*len(y)
        n+=len(y)
    assert n==counts.sum().item()
    scheduler.step()
    history.append(total/n)
    print(epoch,total/n,flush=True)
    if epoch in (epochs//5,epochs):
        tag='early' if epoch<epochs else 'final'
        torch.save(model.state_dict(),out/(tag+'.pt'))
    if record_curve:
        labels, logits = predict(model)
        assert labels.tolist() == saved_y and torch.isfinite(logits).all()
        if epoch in (epochs//5, epochs):
            assert logits.tolist() == json.loads((previous/(tag+".json")).read_text())
        prob = logits.double().softmax(1)
        conf, pred = prob.max(1)
        bins = (conf*15).long().clamp_max(14)
        ece = torch.bincount(bins, weights=(pred==labels).double()-conf).abs().sum()/len(labels)
        trajectory.append(dict(epoch=epoch, wf1=f1_score(labels,pred,average="weighted"),
                               macro=f1_score(labels,pred,average="macro"),
                               acc=(pred==labels).double().mean().item(), ece=ece.item()))
        save("trajectory",trajectory)
    elif epoch<epochs:
        iter(test_loader)
save('history',history)
proof={}
for tag in ('early','final'):
    file=out/(tag+'.pt')
    state=torch.load(file,map_location='cpu')
    model.load_state_dict(state,strict=True)
    y,z=predict(model)
    fresh=build_model(c).cuda()
    fresh.load_state_dict(state,strict=True)
    yy,zz=predict(fresh)
    assert torch.equal(y,yy) and torch.equal(z,zz) and torch.isfinite(z).all()
    assert y.tolist()==json.loads((ref/'best_test_predictions.json').read_text())['labels']
    save(tag,z.tolist())
    proof[tag]=dict(exact=True,n=len(y),epochs=epochs//5 if tag=='early' else epochs,sha=sha(file),
                    wf1=f1_score(y,z.argmax(1),average='weighted'))
if record_curve:
    assert history == json.loads((previous/"history.json").read_text())
    proof["trajectory"] = dict(training_history_exact=True, early_final_logits_exact=True,
                               curve_sha256=sha(out/"trajectory.json"))
save('verified',proof)
