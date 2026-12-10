import copy
import unittest
from types import SimpleNamespace
import torch
from torch import nn
import torch.nn.functional as F
from dialogue_mixer.model import DialogueMMMixer, MixerConfig
from dialogue_mixer.speaker_transition import SpeakerIndexedTransition
from dialogue_mixer.mechanism_training import apply_classifier_excess_decay, symmetric_rdrop_kl, rdrop_losses, rdrop_forward_pair

class MechanismTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(7)
    def config(self,**kw):
        return MixerConfig('meld',dim=8,heads=2,dropout=.5,temporal_upgrade=True,
            fusion_mode='concat',classifier_head='linear',auxiliary_entropy=False,
            auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',
            modality_mixing='static',**kw)
    def batch(self):
        valid=torch.tensor([[1,1,1,1,1],[1,1,1,0,0]],dtype=torch.bool)
        b={'umask':valid,'qmask':F.one_hot(torch.tensor([[0,1,0,2,1],[0,1,0,0,0]]),9).float(),
           'labels':torch.tensor([[0,1,2,3,4],[2,1,0,0,0]])}
        for m,w in self.config().input_dims.items(): b[m]=torch.randn(2,5,w)*valid[...,None]
        b['v'][0,1]=0
        return b
    def test_transition_zero_identity_and_gradients(self):
        layer=SpeakerIndexedTransition(7)
        e=torch.randn(2,5,7,requires_grad=True); b=self.batch()
        out=layer(e,b['umask'],b['qmask'])
        self.assertTrue(torch.equal(out,e*b['umask'][...,None]))
        grad=torch.randn_like(e); out.backward(grad)
        torch.testing.assert_close(e.grad,grad*b['umask'][...,None],rtol=1e-6,atol=1e-6)
        for p in layer.parameters(): self.assertTrue(torch.isfinite(p.grad).all());self.assertGreater(p.grad.abs().sum().item(),0)
        self.assertEqual(sum(p.numel() for p in layer.parameters()),98)
    def test_transition_reference_causal_and_padding(self):
        layer=SpeakerIndexedTransition(7)
        with torch.no_grad():
            layer.transition_same.normal_();layer.transition_diff.normal_()
        e=torch.randn(2,5,7);b=self.batch(); actual=layer(e,b['umask'],b['qmask'])
        for n in range(2):
            history={};previous=None;previous_speaker=None
            for t in range(5):
                if not b['umask'][n,t]: self.assertTrue(torch.equal(actual[n,t],torch.zeros(7)));continue
                s=int(b['qmask'][n,t].argmax());expected=e[n,t]
                if s in history: expected=expected+layer._message(history[s],layer.transition_same)
                if previous is not None and s!=previous_speaker: expected=expected+layer._message(previous,layer.transition_diff)
                torch.testing.assert_close(actual[n,t],expected)
                history[s]=expected;previous=expected;previous_speaker=s
        changed=e.clone();changed[:,3:]+=100*torch.randn_like(changed[:,3:])
        torch.testing.assert_close(layer(changed,b['umask'],b['qmask'])[:,:3],actual[:,:3])
        actual.square().sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in layer.parameters()))
    def test_zero_models_and_parameter_counts(self):
        b=self.batch()
        for setting,delta in [({'temporal_mechanism':'speaker_delta'},6),({'speaker_transition':True},98)]:
            torch.manual_seed(123);baseline=DialogueMMMixer(self.config());rng=torch.get_rng_state()
            torch.manual_seed(123);model=DialogueMMMixer(self.config(**setting));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertEqual(sum(p.numel() for p in model.parameters())-sum(p.numel() for p in baseline.parameters()),delta)
            for training in [False,True]:
                baseline.train(training);model.train(training)
                torch.manual_seed(77);old=baseline(b);rng=torch.get_rng_state()
                torch.manual_seed(77);new=model(b)
                self.assertTrue(torch.equal(old['logits'],new['logits']))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
    def test_rdrop_mask_and_independent_dropout(self):
        model=DialogueMMMixer(self.config(modality_dropout=.9));model.train();batch=self.batch()
        first,second=rdrop_forward_pair(model,batch)
        self.assertTrue(torch.equal(first['dropped_available'],second['dropped_available']))
        self.assertFalse(torch.equal(first['logits'],second['logits']))
        losses=rdrop_losses(first,second,batch['labels'],alpha=.3)
        self.assertGreater(losses['rdrop_kl'].item(),0)
        losses['loss'].backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        with self.assertRaises(ValueError):model(batch,dropped_available_override=torch.zeros_like(first['dropped_available']))
    def test_kl_analytic_and_padding(self):
        x=torch.randn(2,5,7,requires_grad=True);y=torch.randn_like(x,requires_grad=True);mask=self.batch()['umask']
        a=F.softmax(x[mask],-1);b=F.softmax(y[mask],-1)
        expected=.5*((a*(a.log()-b.log())).sum(-1)+(b*(b.log()-a.log())).sum(-1)).mean()
        loss=symmetric_rdrop_kl(x,y,mask);torch.testing.assert_close(loss,expected)
        torch.testing.assert_close(loss,symmetric_rdrop_kl(y,x,mask))
        self.assertEqual(symmetric_rdrop_kl(x,x,mask).item(),0)
        loss.backward();self.assertTrue(torch.equal(x.grad[~mask],torch.zeros_like(x.grad[~mask])))
    def test_exact_slice_decay_with_adam_moments(self):
        model=nn.Module();model.config=SimpleNamespace(dim=3,fusion_mode='concat',classifier_head='linear');model.classifier=nn.Linear(9,4)
        actual=torch.optim.AdamW(model.parameters(),lr=.02,weight_decay=.0001)
        text=nn.Parameter(model.classifier.weight[:,:3].detach().clone());av=nn.Parameter(model.classifier.weight[:,3:].detach().clone())
        bias=nn.Parameter(model.classifier.bias.detach().clone())
        expected=torch.optim.AdamW([{'params':[text,bias],'weight_decay':.0001},{'params':[av],'weight_decay':.1}],lr=.02)
        for lr in [.02,.009,.001]:
            for g in actual.param_groups+expected.param_groups:g['lr']=lr
            grad=torch.randn_like(model.classifier.weight);bg=torch.randn_like(bias)
            model.classifier.weight.grad=grad.clone();model.classifier.bias.grad=bg.clone()
            text.grad=grad[:,:3].clone();av.grad=grad[:,3:].clone();bias.grad=bg.clone()
            apply_classifier_excess_decay(model,actual,.1);actual.step();expected.step()
            torch.testing.assert_close(model.classifier.weight[:,:3],text,atol=1e-7,rtol=1e-6)
            torch.testing.assert_close(model.classifier.weight[:,3:],av,atol=1e-7,rtol=1e-6)
            torch.testing.assert_close(model.classifier.bias,bias,atol=0,rtol=0)

if __name__=='__main__':unittest.main()
