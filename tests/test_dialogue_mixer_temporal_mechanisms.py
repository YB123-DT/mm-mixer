"""Behavioral checks for isolated speaker difference / joint-stimulus paths."""
import types
import unittest

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer.model import MixerConfig, SpeakerTemporalMixing
from dialogue_mixer.temporal_mechanisms import SpeakerBaselineDeviation, JointInterTemporalMixing


def config(mode="speaker_delta", **overrides):
    options = dict(dim=8, heads=2, temporal_upgrade=True, dropout=0., attention_dropout=0.,
                   modality_dropout=0.)
    options.update(overrides)
    base = MixerConfig("meld", **options)
    return types.SimpleNamespace(**{**vars(base), "temporal_mechanism": mode})


def inputs():
    value = torch.randn(2, 6, 3, 8)
    available = torch.ones(2, 6, 3, dtype=torch.bool)
    available[0, 1, 2] = False
    available[1, 4:] = False
    speakers = F.one_hot(torch.tensor([[0, 1, 0, 2, 1, 0], [0, 1, 0, 1, 0, 1]]), 9).float()
    return value, available, speakers


class SpeakerBaselineTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(315)

    def test_zero_start_matches_original_rng_forward_and_gradients(self):
        for training in (False, True):
            cfg = config(dropout=.5, attention_dropout=.2)
            torch.manual_seed(18)
            original = SpeakerTemporalMixing(cfg)
            expected_rng = torch.get_rng_state()
            torch.manual_seed(18)
            actual = SpeakerBaselineDeviation(cfg)
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
            original.train(training); actual.train(training)
            value, mask, speakers = inputs()
            a = value.clone().requires_grad_(); b = value.clone().requires_grad_()
            torch.manual_seed(42)
            expected = original(a, mask, speakers)
            expected_rng = torch.get_rng_state()
            torch.manual_seed(42)
            result = actual(b, mask, speakers)
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            result.square().sum().backward(); expected.square().sum().backward()
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
            for name, parameter in original.named_parameters():
                torch.testing.assert_close(parameter.grad, dict(actual.named_parameters())[name].grad, rtol=0, atol=0)
            self.assertTrue(torch.isfinite(actual.delta_gate.grad).all())
            self.assertGreater(actual.delta_gate.grad.abs().sum().item(), 0)
            self.assertEqual(sum(p.numel() for p in actual.parameters()) - sum(p.numel() for p in original.parameters()), 3)

    def test_difference_uses_only_same_speaker_available_strict_history(self):
        layer = SpeakerBaselineDeviation(config())
        value, mask, speakers = inputs()
        delta = layer.difference(value, mask, speakers)
        normalized = layer.norm(value) * mask.unsqueeze(-1)
        torch.testing.assert_close(delta[0, 0], torch.zeros(3, 8))
        torch.testing.assert_close(delta[0, 1], torch.zeros(3, 8))
        torch.testing.assert_close(delta[0, 2], normalized[0, 2] - normalized[0, 0])
        torch.testing.assert_close(delta[0, 5], normalized[0, 5] - normalized[0, [0, 2]].mean(0))
        # Speaker1's missing visual at t1 cannot be used at their next turn t4.
        torch.testing.assert_close(delta[0, 4, 2], torch.zeros(8))
        torch.testing.assert_close(delta[1, 4:], torch.zeros_like(delta[1, 4:]))
        changed = value.clone(); changed[0, 1] += torch.randn_like(changed[0, 1]) * 50
        torch.testing.assert_close(layer.difference(changed, mask, speakers)[0, 2], delta[0, 2])

    def test_nonzero_gate_is_causal_and_masks_all_missing(self):
        layer = SpeakerBaselineDeviation(config())
        layer.delta_gate.data.copy_(torch.tensor([.2, -.3, .7]))
        value, mask, speakers = inputs()
        baseline = layer(value, mask, speakers)
        changed = value.clone(); changed[:, 4:] = torch.randn_like(changed[:, 4:]) * 80
        torch.testing.assert_close(layer(changed, mask, speakers)[:, :4], baseline[:, :4])
        result = layer(value.requires_grad_(), torch.zeros_like(mask), speakers)
        self.assertTrue(torch.equal(result, torch.zeros_like(result)))
        result.sum().backward()
        self.assertTrue(torch.isfinite(value.grad).all())


class JointInterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(315)

    def modes(self):
        return ("joint_inter", "joint_query_inter")

    def test_seeded_original_weights_and_parameter_count(self):
        for mode in self.modes():
            cfg = config(mode)
            torch.manual_seed(42); original = SpeakerTemporalMixing(cfg); rng = torch.get_rng_state()
            torch.manual_seed(42); actual = JointInterTemporalMixing(cfg)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            for name, weight in original.state_dict().items():
                torch.testing.assert_close(weight, actual.state_dict()[name], rtol=0, atol=0)
            self.assertEqual(sum(p.numel() for p in actual.parameters()) - sum(p.numel() for p in original.parameters()), (3*8+3)*8)

    def test_first_turn_has_identity_and_both_tracks_exclude_current(self):
        for mode in self.modes():
            layer = JointInterTemporalMixing(config(mode))
            value, mask, speakers = inputs()
            result = layer(value, mask, speakers)
            torch.testing.assert_close(result[:, 0], value[:, 0])
            # At t1 only another speaker's t0 exists, so changing current
            # features changes its query/gate, but never its first-turn output.
            captured = []
            hook = layer.attention_dropout.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach()))
            layer(value, mask, speakers); hook.remove()
            self.assertEqual(len(captured), 2)
            for attention in captured:
                self.assertTrue(torch.equal(attention.triu(0), torch.zeros_like(attention)))

    def test_future_missing_values_and_padding_do_not_affect_active_prefix(self):
        for mode in self.modes():
            layer = JointInterTemporalMixing(config(mode))
            value, mask, speakers = inputs()
            result = layer(value, mask, speakers)
            changed = value.clone()
            changed[:, 4:] = torch.randn_like(changed[:, 4:]) * 40
            torch.testing.assert_close(layer(changed, mask, speakers)[:, :4], result[:, :4])
            changed = value.clone()
            changed[~mask] = torch.randn_like(changed[~mask]) * 40
            torch.testing.assert_close(layer(changed, mask, speakers), result)
            self.assertTrue(torch.equal(result[~mask], torch.zeros_like(result[~mask])))

    def test_inactive_sources_zero_even_with_learned_norm_bias(self):
        for mode in self.modes():
            layer = JointInterTemporalMixing(config(mode))
            layer.norm.bias.data.fill_(3.)
            value, mask, speakers = inputs(); mask[:] = False
            normalized = layer.norm(value)
            torch.testing.assert_close(layer.joint_representation(normalized, mask), torch.zeros(2, 6, 8))
            value.requires_grad_()
            result = layer(value, mask, speakers)
            self.assertTrue(torch.equal(result, torch.zeros_like(result)))
            result.sum().backward()
            self.assertTrue(torch.isfinite(value.grad).all())
            for p in layer.parameters():
                if p.grad is not None: self.assertTrue(torch.isfinite(p.grad).all())

    def test_partner_audio_can_stimulate_current_text(self):
        for mode in self.modes():
            layer = JointInterTemporalMixing(config(mode))
            value, mask, speakers = inputs()
            result = layer(value, mask, speakers)
            changed = value.clone(); changed[0, 0, 1] = torch.randn(8) * 4
            new = layer(changed, mask, speakers)
            self.assertGreater((new[0, 1, 0] - result[0, 1, 0]).abs().max().item(), 1e-6)
            mask[0, 0, 1] = False
            torch.testing.assert_close(layer(changed, mask, speakers)[0, 1], layer(value, mask, speakers)[0, 1])

    def test_joint_query_inter_projection_computed_once_and_broadcast(self):
        layer = JointInterTemporalMixing(config("joint_query_inter"))
        value, mask, speakers = inputs()
        projected = []; gates = []
        h1 = layer.output_inter.register_forward_hook(lambda m, args, out: projected.append(out.detach()))
        h2 = layer.gate.register_forward_pre_hook(lambda m, args: gates.append(args[0].detach()))
        layer(value, mask, speakers); h1.remove(); h2.remove()
        self.assertEqual(len(projected), 1)
        self.assertEqual(projected[0].shape, (2, 6, 8))
        actual_inter = gates[0][..., 16:].reshape(2, 3, 6, 8)
        for modality in range(3):
            torch.testing.assert_close(actual_inter[:, modality], projected[0])

    def test_available_visual_without_text_is_valid_joint_source(self):
        layer = JointInterTemporalMixing(config("joint_inter"))
        value, mask, speakers = inputs()
        mask[0, 0] = torch.tensor([False, False, True])
        before = layer(value, mask, speakers)
        changed = value.clone(); changed[0, 0, 2] = torch.randn(8) * 6
        after = layer(changed, mask, speakers)
        self.assertGreater((after[0, 1, 0] - before[0, 1, 0]).abs().max().item(), 1e-6)

    def test_train_backward_updates_joint_fusion_and_qkv(self):
        for mode in self.modes():
            layer = JointInterTemporalMixing(config(mode, dropout=.5, attention_dropout=.1))
            value, mask, speakers = inputs(); value.requires_grad_()
            optimizer = torch.optim.AdamW(layer.parameters(), lr=.01)
            initial = layer.joint_fusion.weight.detach().clone()
            layer(value, mask, speakers).square().sum().backward()
            for p in (layer.joint_fusion.weight, layer.qkv.weight, layer.raw_decay,
                      layer.output_intra.weight, layer.output_inter.weight, layer.gate.weight):
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(p.grad.abs().sum().item(), 0)
            optimizer.step()
            self.assertFalse(torch.equal(initial, layer.joint_fusion.weight))


if __name__ == "__main__":
    unittest.main()
