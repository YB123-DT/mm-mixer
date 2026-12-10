"""Separate auxiliary CE from the two detached-entropy consumers."""
from dataclasses import fields
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from dialogue_mixer.model import DialogueMMMixer, DynamicModalityMixing, MixerConfig
from dialogue_mixer.loss import dialogue_loss

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ((False, 'none', 'none'), (True, 'none', 'none'),
            (True, 'concat', 'none'), (True, 'none', 'concat'),
            (True, 'concat', 'concat'), (True, 'bias', 'none'),
            (True, 'none', 'bias'))


def config(dataset='iemocap', **kwargs):
    needed = {'auxiliary_supervision', 'router_entropy', 'fusion_entropy'}
    assert needed <= {f.name for f in fields(MixerConfig)}, 'independent auxiliary/entropy controls are missing'
    options = dict(dim=16, heads=2, dropout=0., attention_dropout=0.,
                   modality_dropout=0., auxiliary_context='projection')
    options.update(kwargs)
    return MixerConfig(dataset, **options)


def batch_for(cfg):
    batch = {m: torch.randn(2, 5, width) for m, width in cfg.input_dims.items()}
    batch['umask'] = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    batch['qmask'] = F.one_hot(torch.arange(5).remainder(2).expand(2, -1), cfg.speakers).float()
    batch['labels'] = torch.arange(5).remainder(cfg.classes).expand(2, -1).clone()
    batch['labels'][~batch['umask']] = -100
    batch['v'][0, 1].zero_()
    for modality in ('t', 'a', 'v'):
        batch[modality][0, 2].zero_()
    return batch


class EntropyPolicyModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(371)

    def test_explicit_policy_and_legacy_fallbacks_and_invalid_values(self):
        cfg = config()
        self.assertTrue(cfg.use_auxiliary_supervision)
        self.assertEqual((cfg.router_entropy_mode, cfg.fusion_entropy_mode), ('concat', 'concat'))
        cfg = config(auxiliary_entropy=False)
        self.assertFalse(cfg.use_auxiliary_supervision)
        self.assertEqual((cfg.router_entropy_mode, cfg.fusion_entropy_mode), ('none', 'none'))
        cfg = config(auxiliary_entropy=False, auxiliary_supervision=True,
                     router_entropy='bias', fusion_entropy='none')
        self.assertTrue(cfg.use_auxiliary_supervision)
        self.assertEqual(cfg.router_entropy_mode, 'bias')
        for key, value in [('auxiliary_supervision', 1), ('router_entropy', 'bad'), ('fusion_entropy', False)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                config(**{key: value})

    def test_explicit_a4_preserves_historical_initialization_outputs_rng_and_gradients(self):
        module = types.ModuleType('_entropy_reference')
        sys.modules[module.__name__] = module
        source = subprocess.check_output(['git', 'show', '0337049:dialogue_mixer/model.py'], cwd=ROOT, text=True)
        exec(compile(source, '0337049/model.py', 'exec'), module.__dict__)
        for dataset in ('iemocap', 'meld'):
            for training in (False, True):
                with self.subTest(dataset=dataset, training=training):
                    cfg = config(dataset, auxiliary_supervision=True, router_entropy='concat',
                                 fusion_entropy='concat', dropout=.3, attention_dropout=.2, modality_dropout=.4)
                    options = dict(dim=16, heads=2, auxiliary_context='projection', dropout=.3,
                                   attention_dropout=.2, modality_dropout=.4)
                    torch.manual_seed(918)
                    reference = module.DialogueMMMixer(module.MixerConfig(dataset, **options)).train(training)
                    reference_rng = torch.get_rng_state().clone()
                    torch.manual_seed(918)
                    actual = DialogueMMMixer(cfg).train(training)
                    self.assertTrue(torch.equal(reference_rng, torch.get_rng_state()))
                    self.assertEqual(set(actual.state_dict()), set(reference.state_dict()))
                    for name, value in actual.state_dict().items():
                        torch.testing.assert_close(value, reference.state_dict()[name], rtol=0, atol=0)
                    batch = batch_for(cfg)
                    torch.manual_seed(872)
                    expected_output = reference(batch)
                    expected_rng = torch.get_rng_state().clone()
                    torch.manual_seed(872)
                    output = actual(batch)
                    self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                    for key, value in expected_output.items():
                        if value is None:
                            self.assertIsNone(output[key])
                        else:
                            torch.testing.assert_close(output[key], value, rtol=0, atol=0, msg=key)
                    dialogue_loss(output, batch['labels'])['loss'].backward()
                    dialogue_loss(expected_output, batch['labels'])['loss'].backward()
                    for (name, value), (other_name, other) in zip(actual.named_parameters(), reference.named_parameters()):
                        self.assertEqual(name, other_name)
                        self.assertEqual(value.grad is None, other.grad is None)
                        if value.grad is not None:
                            torch.testing.assert_close(value.grad, other.grad, rtol=0, atol=0, msg=name)

    def test_all_variants_mask_missing_padding_and_have_finite_trainable_gradients(self):
        for dataset in ('iemocap', 'meld'):
            for supervise, router, fusion in VARIANTS:
                with self.subTest(dataset=dataset, policy=(supervise, router, fusion)):
                    cfg = config(dataset, auxiliary_supervision=supervise, router_entropy=router, fusion_entropy=fusion)
                    model = DialogueMMMixer(cfg)
                    batch = batch_for(cfg)
                    output = model(batch)
                    self.assertEqual(cfg.use_auxiliary_supervision, supervise)
                    self.assertTrue(torch.isfinite(output['logits']).all())
                    self.assertFalse(output['weights'][0, 2].any())
                    self.assertFalse(output['routes'][:, 0, 2].any())
                    self.assertFalse(output['weights'][0, 1, 2])
                    self.assertFalse(output['logits'][1, 3:].any())
                    result = dialogue_loss(output, batch['labels'])
                    self.assertTrue(torch.isfinite(result['loss']))
                    result['loss'].backward()
                    parameters = dict(model.named_parameters())
                    for name, parameter in parameters.items():
                        if not supervise and name.startswith('auxiliary.'):
                            self.assertIsNone(parameter.grad, name)
                        else:
                            self.assertIsNotNone(parameter.grad, name)
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    biases = {n: p for n, p in parameters.items() if 'entropy_bias' in n}
                    self.assertEqual(len(biases), (cfg.layers if router == 'bias' else 0) + (1 if fusion == 'bias' else 0))
                    for name, parameter in biases.items():
                        self.assertGreater(float(parameter.grad.abs()), 0., name)
                    if supervise:
                        self.assertGreater(float(result['auxiliary']), 0.)
                    else:
                        self.assertIsNone(output['aux_logits'])
                        self.assertEqual(float(result['auxiliary']), 0.)

    def test_a0_and_a1_have_identical_main_initialization_forward_and_rng(self):
        for dataset in ('iemocap', 'meld'):
            cfg0 = config(dataset, auxiliary_supervision=False, router_entropy='none', fusion_entropy='none',
                          dropout=.3, attention_dropout=.2, modality_dropout=.2)
            cfg1 = config(dataset, auxiliary_supervision=True, router_entropy='none', fusion_entropy='none',
                          dropout=.3, attention_dropout=.2, modality_dropout=.2)
            torch.manual_seed(919)
            a0 = DialogueMMMixer(cfg0)
            rng0 = torch.get_rng_state().clone()
            torch.manual_seed(919)
            a1 = DialogueMMMixer(cfg1)
            self.assertTrue(torch.equal(rng0, torch.get_rng_state()))
            self.assertEqual(set(a0.state_dict()), set(a1.state_dict()))
            for name, value in a0.state_dict().items():
                torch.testing.assert_close(value, a1.state_dict()[name], rtol=0, atol=0)
            batch = batch_for(cfg0)
            torch.manual_seed(737)
            output0 = a0(batch)
            rng0 = torch.get_rng_state().clone()
            torch.manual_seed(737)
            output1 = a1(batch)
            self.assertTrue(torch.equal(rng0, torch.get_rng_state()))
            torch.testing.assert_close(output0['logits'], output1['logits'], rtol=0, atol=0)
            self.assertIsNone(output0['aux_logits'])
            self.assertIsNotNone(output1['aux_logits'])

    def test_auxiliary_only_heads_do_not_affect_main_logits_and_ce_trains_heads(self):
        cfg = config(auxiliary_supervision=True, router_entropy='none', fusion_entropy='none')
        model = DialogueMMMixer(cfg).eval()
        batch = batch_for(cfg)
        before = model(batch)
        with torch.no_grad():
            for head in model.auxiliary.values():
                head.weight.add_(torch.randn_like(head.weight) * 10)
                head.bias.add_(torch.randn_like(head.bias) * 10)
        after = model(batch)
        torch.testing.assert_close(before['logits'], after['logits'], rtol=0, atol=0)
        self.assertFalse(torch.equal(before['aux_logits'], after['aux_logits']))
        dialogue_loss(after, batch['labels'])['loss'].backward()
        self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.auxiliary.parameters()))
        self.assertIsNone(after['uncertainty'])

    def test_auxiliary_supervision_switch_skips_ce_even_when_entropy_heads_exist(self):
        # Keep logits for an entropy-only diagnostic, but CE must be independently disabled.
        cfg = config(auxiliary_supervision=False, router_entropy='concat', fusion_entropy='none')
        model = DialogueMMMixer(cfg)
        batch = batch_for(cfg)
        out = model(batch)
        out['aux_logits'].retain_grad()
        result = dialogue_loss(out, batch['labels'])
        self.assertEqual(float(result['auxiliary']), 0.)
        result['loss'].backward()
        self.assertIsNone(out['aux_logits'].grad)
        self.assertTrue(all(p.grad is None for p in model.auxiliary.parameters()))

    def test_router_bias_penalizes_source_columns_and_entropy_is_detached(self):
        cfg = config(router_entropy='bias', fusion_entropy='none')
        layer = DynamicModalityMixing(cfg)
        with torch.no_grad():
            for p in layer.router.parameters():
                p.zero_()
        hidden = torch.randn(1, 1, 3, cfg.dim)
        present = torch.ones(1, 1, 3, dtype=torch.bool)
        uniform = torch.zeros(1, 1, 3, requires_grad=True)
        _, before = layer(hidden, present, uniform)
        entropy = torch.tensor([[[.8, .0, .0]]], requires_grad=True)
        update, after = layer(hidden, present, entropy)
        self.assertTrue((after[..., 0] < before[..., 0]).all())
        self.assertTrue((after[..., 1:] > before[..., 1:]).all())
        torch.testing.assert_close(F.softplus(layer.raw_entropy_bias), torch.ones(()))
        update.square().sum().backward()
        self.assertIsNone(entropy.grad)
        self.assertIsNotNone(layer.raw_entropy_bias.grad)

    def test_entropy_consumers_are_independent_and_fusion_bias_is_monotone(self):
        for router, fusion in (('concat', 'none'), ('none', 'concat'), ('bias', 'none'), ('none', 'bias')):
            with self.subTest(router=router, fusion=fusion):
                cfg = config(auxiliary_supervision=True, router_entropy=router, fusion_entropy=fusion)
                model = DialogueMMMixer(cfg).eval()
                if fusion == 'bias':
                    with torch.no_grad():
                        for p in model.aggregate_score.parameters(): p.zero_()
                batch = batch_for(cfg)
                zero = torch.zeros(2, 5, 3)
                high = zero.clone();high[..., 0] = .8
                with patch('dialogue_mixer.model.normalized_entropy', return_value=zero):
                    before = model(batch)
                with patch('dialogue_mixer.model.normalized_entropy', return_value=high):
                    after = model(batch)
                if router == 'none':
                    torch.testing.assert_close(before['routes'], after['routes'], rtol=0, atol=0)
                    self.assertFalse(torch.equal(before['weights'], after['weights']))
                else:
                    self.assertFalse(torch.equal(before['routes'], after['routes']))
                    # Fusion's input width has no entropy channel in these variants.
                    self.assertEqual(model.aggregate_score[0].in_features, cfg.dim + 1)
                if fusion == 'bias':
                    valid = batch['umask'] & before['available'][..., 0]
                    self.assertTrue((after['weights'][..., 0][valid] < before['weights'][..., 0][valid]).all())


if __name__ == '__main__':
    unittest.main()
