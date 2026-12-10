"""Exit-only private FFNs and zero-start modality adapters preserve the backbone."""
from pathlib import Path
import subprocess
import sys
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.model import DialogueMixerBlock

ROOT=Path(__file__).resolve().parents[1]


def config(dataset='iemocap',**overrides):
    values=dict(dim=16,heads=2,dropout=0.,attention_dropout=0.,modality_dropout=0.,
                auxiliary_context='projection',auxiliary_entropy=False,
                auxiliary_supervision=False,router_entropy='none',fusion_entropy='none',
                temporal_upgrade=True,modality_mixing='static',dynamic_modality=False,
                fusion_mode='concat',classifier_head='linear')
    values.update(overrides)
    return MixerConfig(dataset,**values)


def batch(cfg):
    generator=torch.Generator().manual_seed(509)
    data={m:torch.randn(2,5,width,generator=generator) for m,width in cfg.input_dims.items()}
    data['umask']=torch.tensor([[True]*5,[True]*3+[False]*2])
    data['qmask']=F.one_hot(torch.arange(5).remainder(2).expand(2,-1),cfg.speakers).float()
    data['labels']=torch.arange(5).remainder(cfg.classes).expand(2,-1).clone()
    data['labels'][~data['umask']]=-100
    data['v'][0,1].zero_()
    return data


class ExitAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1);torch.manual_seed(531)
        for mode in ('exit','adapter32'):
            try:config(ffn_sharing=mode)
            except ValueError:self.fail(f'{mode} FFN policy is not implemented')

    def test_existing_shared_and_modality_paths_preserve_frozen_states_outputs_rng_and_gradients(self):
        for version,mode in (('58ded2b','shared'),('b8b3069','modality')):
            name='_exit_adapter_reference_'+version;legacy=types.ModuleType(name);sys.modules[name]=legacy
            try:
                source=subprocess.check_output(['git','show',version+':dialogue_mixer/model.py'],cwd=ROOT,text=True)
                exec(compile(source,version+'/model.py','exec'),legacy.__dict__)
                for dataset in ('iemocap','meld'):
                    options=dict(dim=16,heads=2,dropout=.3,attention_dropout=.1,modality_dropout=.1,
                                 auxiliary_context='projection')
                    if mode=='modality':options['ffn_sharing']=mode
                    torch.manual_seed(25);actual=DialogueMMMixer(MixerConfig(dataset,**options));rng=torch.get_rng_state()
                    torch.manual_seed(25);reference=legacy.DialogueMMMixer(legacy.MixerConfig(dataset,**options))
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    self.assertEqual(actual.state_dict().keys(),reference.state_dict().keys())
                    for key,value in actual.state_dict().items():self.assertTrue(torch.equal(value,reference.state_dict()[key]),key)
                    data=batch(actual.config)
                    for training in (False,True):
                        actual.train(training);reference.train(training);actual.zero_grad(set_to_none=True);reference.zero_grad(set_to_none=True)
                        torch.manual_seed(71);out=actual(data);rng=torch.get_rng_state();torch.manual_seed(71);expected=reference(data)
                        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                        for key,value in out.items():
                            if torch.is_tensor(value):torch.testing.assert_close(value,expected[key],rtol=0,atol=0,msg=key)
                            else:self.assertEqual(value,expected[key])
                        dialogue_loss(out,data['labels'])['loss'].backward();dialogue_loss(expected,data['labels'])['loss'].backward()
                        other=dict(reference.named_parameters())
                        for key,param in actual.named_parameters():
                            self.assertEqual(param.grad is None,other[key].grad is None,key)
                            if param.grad is not None:torch.testing.assert_close(param.grad,other[key].grad,rtol=0,atol=0,msg=key)
            finally:sys.modules.pop(name,None)

    def test_exit_only_copies_the_final_block_for_two_three_and_four_layers(self):
        for layers in (2,3,4):
            for temporal in ('shared','full'):
                torch.manual_seed(33);shared=DialogueMMMixer(config(layers=layers,temporal_sharing=temporal));rng=torch.get_rng_state()
                torch.manual_seed(33);exit_model=DialogueMMMixer(config(layers=layers,temporal_sharing=temporal,ffn_sharing='exit'))
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual([b.ffn_sharing for b in exit_model.blocks],['shared']*(layers-1)+['modality'])
                for index,(base,block) in enumerate(zip(shared.blocks,exit_model.blocks)):
                    if index<layers-1:
                        self.assertIsInstance(block.ffn,nn.Sequential);self.assertIsInstance(block.norm,nn.LayerNorm)
                        for key,value in base.ffn.state_dict().items():self.assertTrue(torch.equal(value,block.ffn.state_dict()[key]))
                    else:
                        self.assertIsInstance(block.ffn,nn.ModuleList);self.assertIsInstance(block.norm,nn.ModuleList)
                        for m in range(3):
                            for key,value in base.ffn.state_dict().items():self.assertTrue(torch.equal(value,block.ffn[m].state_dict()[key]))
                            for key,value in base.norm.state_dict().items():self.assertTrue(torch.equal(value,block.norm[m].state_dict()[key]))
                    for section in ('temporal','modality'):
                        for key,value in getattr(base,section).state_dict().items():self.assertTrue(torch.equal(value,getattr(block,section).state_dict()[key]))
                for key,value in shared.classifier.state_dict().items():self.assertTrue(torch.equal(value,exit_model.classifier.state_dict()[key]))

    def test_exit_initial_function_and_dropout_rng_match_shared(self):
        for dataset in ('iemocap','meld'):
            for layers in (2,3,4):
                opts=dict(dim=256,heads=8,layers=layers,dropout=.3,attention_dropout=.1,modality_dropout=.1)
                torch.manual_seed(41);shared=DialogueMMMixer(config(dataset,**opts))
                torch.manual_seed(41);exit_model=DialogueMMMixer(config(dataset,ffn_sharing='exit',**opts))
                data=batch(shared.config)
                for training in (False,True):
                    shared.train(training);exit_model.train(training)
                    torch.manual_seed(83);expected=shared(data);rng=torch.get_rng_state();torch.manual_seed(83);actual=exit_model(data)
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    for key in ('logits','hidden','fused','routes'):
                        self.assertLessEqual((actual[key]-expected[key]).abs().max().item(),2e-6)
                        torch.testing.assert_close(actual[key],expected[key],rtol=1e-6,atol=2e-6)

    def test_adapters_are_bias_free_independent_zero_up_and_preserve_seeded_backbone(self):
        for dataset in ('iemocap','meld'):
            torch.manual_seed(37);shared=DialogueMMMixer(config(dataset,dim=256,heads=8));rng=torch.get_rng_state()
            torch.manual_seed(37);adapter=DialogueMMMixer(config(dataset,dim=256,heads=8,ffn_sharing='adapter32'))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            for key,value in shared.state_dict().items():self.assertTrue(torch.equal(value,adapter.state_dict()[key]),key)
            self.assertEqual(sum(p.numel() for p in adapter.parameters())-sum(p.numel() for p in shared.parameters()),98304)
            ids=[]
            for block in adapter.blocks:
                self.assertIsInstance(block.norm,nn.LayerNorm);self.assertIsInstance(block.ffn,nn.Sequential)
                self.assertEqual(len(block.adapters),3)
                for branch in block.adapters:
                    self.assertEqual(len(branch),3);self.assertIsInstance(branch[1],nn.GELU)
                    self.assertEqual(branch[0].weight.shape,(32,256));self.assertEqual(branch[2].weight.shape,(256,32))
                    self.assertIsNone(branch[0].bias);self.assertIsNone(branch[2].bias)
                    self.assertGreater(branch[0].weight.abs().max().item(),0.)
                    self.assertEqual(branch[2].weight.abs().max().item(),0.)
                    self.assertFalse(any(isinstance(m,nn.Dropout) for m in branch.modules()))
                    ids.append(branch[0].weight.data_ptr())
            self.assertEqual(len(set(ids)),6)

    def test_zero_up_adapter_models_match_initial_train_eval_outputs_and_common_gradients_exactly(self):
        for dataset in ('iemocap','meld'):
            for width,heads in ((16,2),(256,8)):
                options=dict(dim=width,heads=heads,dropout=.35,attention_dropout=.2,modality_dropout=.1)
                torch.manual_seed(53);shared=DialogueMMMixer(config(dataset,**options))
                torch.manual_seed(53);adapter=DialogueMMMixer(config(dataset,ffn_sharing='adapter32',**options))
                data=batch(shared.config)
                for training in (False,True):
                    shared.train(training);adapter.train(training);shared.zero_grad(set_to_none=True);adapter.zero_grad(set_to_none=True)
                    torch.manual_seed(89);expected=shared(data);rng=torch.get_rng_state();torch.manual_seed(89);actual=adapter(data)
                    self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                    for key in actual:
                        if torch.is_tensor(actual[key]):torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0,msg=key)
                        else:self.assertEqual(actual[key],expected[key])
                    dialogue_loss(actual,data['labels'])['loss'].backward();dialogue_loss(expected,data['labels'])['loss'].backward()
                    parameters=dict(adapter.named_parameters())
                    for name,param in shared.named_parameters():
                        self.assertEqual(param.grad is None,parameters[name].grad is None,name)
                        if param.grad is not None:torch.testing.assert_close(param.grad,parameters[name].grad,rtol=0,atol=0,msg=name)

    def test_adapter_input_is_shared_preln_and_up_then_down_receive_real_updates(self):
        block=DialogueMixerBlock(config(ffn_sharing='adapter32'));value=torch.randn(2,5,3,16);target=torch.randn_like(value)
        normalized=[];inputs=[]
        hooks=[block.norm.register_forward_hook(lambda module,args,out:normalized.append(out.detach().clone()))]
        hooks += [branch[0].register_forward_pre_hook(lambda module,args,m=m:inputs.append((m,args[0].detach().clone()))) for m,branch in enumerate(block.adapters)]
        optimizer=torch.optim.AdamW(block.parameters(),lr=.01,weight_decay=0.)
        registered={id(p) for group in optimizer.param_groups for p in group['params']}
        self.assertTrue(all(id(p) in registered for b in block.adapters for p in b.parameters()))
        down_before=[b[0].weight.detach().clone() for b in block.adapters]
        up_before=[b[2].weight.detach().clone() for b in block.adapters]
        (block._feature_update(value)-target).square().mean().backward()
        self.assertEqual(len(normalized),1)
        for m,actual in inputs:torch.testing.assert_close(actual,normalized[0][:,:,m],rtol=0,atol=0)
        for branch in block.adapters:
            self.assertEqual(branch[0].weight.grad.abs().max().item(),0.)
            self.assertGreater(branch[2].weight.grad.abs().max().item(),0.)
        optimizer.step()
        for m,branch in enumerate(block.adapters):
            self.assertTrue(torch.equal(branch[0].weight,down_before[m]))
            self.assertFalse(torch.equal(branch[2].weight,up_before[m]))
        optimizer.zero_grad(set_to_none=True)
        (block._feature_update(value)-target).square().mean().backward()
        for branch in block.adapters:
            self.assertGreater(branch[0].weight.grad.abs().max().item(),0.)
            self.assertTrue(torch.isfinite(branch[0].weight.grad).all());self.assertTrue(torch.isfinite(branch[2].weight.grad).all())
        optimizer.step()
        for m,branch in enumerate(block.adapters):self.assertFalse(torch.equal(branch[0].weight,down_before[m]))
        for h in hooks:h.remove()

    def test_exit_final_private_parameters_are_registered_and_receive_real_updates(self):
        for dataset in ('iemocap','meld'):
            model=DialogueMMMixer(config(dataset,layers=3,ffn_sharing='exit'))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=0.)
            registered={id(p) for group in optimizer.param_groups for p in group['params']}
            chosen={name:p for name,p in model.named_parameters()
                    if name.startswith(('blocks.2.norm.','blocks.2.ffn.'))}
            self.assertEqual(len(chosen),18)
            self.assertTrue(all(id(p) in registered for p in chosen.values()))
            before={name:p.detach().clone() for name,p in chosen.items()}
            data=batch(model.config);dialogue_loss(model(data),data['labels'])['loss'].backward()
            for name,p in chosen.items():
                self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
            optimizer.step()
            for name,p in chosen.items():self.assertFalse(torch.equal(before[name],p),name)

    def test_exit_and_adapter_mask_padding_and_causal_semantics(self):
        for mode in ('exit','adapter32'):
            for dataset in ('iemocap','meld'):
                model=DialogueMMMixer(config(dataset,layers=3,ffn_sharing=mode)).eval();data=batch(model.config);out=model(data)
                self.assertTrue(torch.equal(out['hidden'][~out['physical_available']],torch.zeros_like(out['hidden'][~out['physical_available']])))
                changed={k:v.clone() for k,v in data.items()};changed['t'][:,3:,0].add_(5.)
                torch.testing.assert_close(out['logits'][:,:3],model(changed)['logits'][:,:3],rtol=0,atol=0)
                for modality in ('t','a','v'):data[modality].zero_()
                model.zero_grad(set_to_none=True);empty=model(data);loss=dialogue_loss(empty,data['labels'])['loss'];loss.backward()
                self.assertTrue(torch.isfinite(empty['logits']).all())
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_actual_f1_linear_counts_and_invalid_policy(self):
        expected={'iemocap':(3660418,2706562),'meld':(3330431,2376575)}
        for dataset in ('iemocap','meld'):
            base=DialogueMMMixer(config(dataset,dim=256,heads=8))
            exit_model=DialogueMMMixer(config(dataset,dim=256,heads=8,ffn_sharing='exit'))
            adapter=DialogueMMMixer(config(dataset,dim=256,heads=8,ffn_sharing='adapter32'))
            base_n=sum(p.numel() for p in base.parameters());exit_n=sum(p.numel() for p in exit_model.parameters());adapter_n=sum(p.numel() for p in adapter.parameters())
            self.assertEqual((exit_n,adapter_n),expected[dataset]);self.assertEqual(exit_n-base_n,1052160);self.assertEqual(adapter_n-base_n,98304)
        with self.assertRaises(ValueError):config(ffn_sharing='adapter64')


if __name__=='__main__':unittest.main()
