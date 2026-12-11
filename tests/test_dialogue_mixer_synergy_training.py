"""Train and reload weighted four-slot classifiers through the actual CLI."""
from contextlib import redirect_stdout
import io,json,pickle,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from dialogue_mixer import train
from dialogue_mixer.model import MixerConfig,build_model
from dialogue_mixer.data import CSSDialogueDataset,collate_dialogues

class SynergyTrainingTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(1)
 def test_weighted_CE_CLI_two_datasets_and_powers(self):
  for ds,rho in [('iemocap',.1),('meld',.15)]:
   with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);path=root/'data.pkl';out=root/'run';rng=np.random.default_rng(51);c=6 if ds=='iemocap' else 7
    labels={'tr':[0]*4+list(range(1,c)),'te':list(range(c))};ids={k:list(range(len(v))) for k,v in labels.items()}
    speakers={k:(['M' if i%2==0 else 'F' for i in range(len(v))] if ds=='iemocap' else np.eye(9)[np.arange(len(v))%2]) for k,v in labels.items()}
    dims=[1024,1582 if ds=='iemocap' else 300,342];features=[{k:rng.normal(size=(len(v),w)).astype(np.float32) for k,v in labels.items()} for w in dims]
    objects=[ids,speakers,labels,features[0],{},{},{},features[1],features[2],{},['tr'],['te']]
    if ds=='meld':objects.append([])
    path.write_bytes(pickle.dumps(objects))
    argv=['mm','train','--dataset',ds,'--pickle',str(path),'--output',str(out),'--device','cpu','--server','local','--dim','8','--heads','2','--layers','2','--epochs','2','--batch-size','1','--lr','.001','--lr-scheduler','cosine','--dropout','.3','--modality-dropout','0','--class-weight','--class-weight-power',str(rho),'--no-auxiliary-entropy','--no-auxiliary-supervision','--router-entropy','none','--fusion-entropy','none','--auxiliary-context','projection','--no-dynamic-modality','--modality-mixing','static','--temporal-upgrade','--fusion-mode','concat','--classifier-head','linear','--synergy-mode','relay_l']
    with patch.object(sys,'argv',argv),redirect_stdout(io.StringIO()):train.main()
    cfg=json.loads((out/'config.json').read_text());self.assertEqual(cfg['class_weight_power'],rho);self.assertEqual(cfg['class_weight_policy'],'train_power_mean_one');self.assertEqual(cfg['effective_synergy_mode'],'relay_l');self.assertIsNone(cfg['normalization'])
    self.assertEqual(cfg['train_class_counts'],[4]+[1]*(c-1));self.assertAlmostEqual(sum(cfg['class_weights'])/c,1.,places=6)
    saved=torch.load(out/'best_test.pt',map_location='cpu',weights_only=False);model=build_model(MixerConfig(**cfg['model']));model.load_state_dict(saved['model'],strict=True)
    data=CSSDialogueDataset(path,ds,'test');batch=collate_dialogues([data[0]])
    model.eval()
    with torch.no_grad():pred=model(batch)['logits'].argmax(-1)[batch['umask']].tolist()
    self.assertEqual(pred,json.loads((out/'best_test_predictions.json').read_text())['predictions'])
    self.assertGreater(model.classifier.weight[:,24:].abs().sum().item(),0)

if __name__=='__main__':unittest.main()
