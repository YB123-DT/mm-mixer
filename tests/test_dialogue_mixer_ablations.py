"""Behavioral checks for the four independent Run-A structural ablations."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss


FLAGS = ("temporal_axis", "speaker_decoupling", "dynamic_modality", "auxiliary_entropy")


def config_for(dataset="iemocap", **overrides):
    settings = dict(dim=16, heads=2, dropout=0., attention_dropout=0.,
                    modality_dropout=0., separate_auxiliary_mask=True,
                    auxiliary_context="projection")
    settings.update(overrides)
    return MixerConfig(dataset, **settings)


def batch_for(config):
    length = 6
    result = {m: torch.randn(2, length, width) for m, width in config.input_dims.items()}
    result["umask"] = torch.tensor([[True] * length, [True] * 4 + [False] * 2])
    result["qmask"] = F.one_hot(torch.arange(length).remainder(2).expand(2, -1), config.speakers).float()
    result["labels"] = torch.arange(length).remainder(config.classes).expand(2, -1).clone()
    result["labels"][~result["umask"]] = -100
    return result


def clone_batch(batch):
    return {k: v.clone() for k, v in batch.items()}


class RunAAblationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(317)
        torch.set_num_threads(1)

    def test_each_single_ablation_trains_active_parameters_on_both_datasets(self):
        for dataset in ("iemocap", "meld"):
            for flag in FLAGS:
                with self.subTest(dataset=dataset, removed=flag):
                    config = config_for(dataset, **{flag: False})
                    model = DialogueMMMixer(config).train()
                    batch = batch_for(config)
                    output = model(batch)
                    self.assertEqual(output["logits"].shape, (2, 6, config.classes))
                    loss = dialogue_loss(output, batch["labels"])["loss"]
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    before = {}
                    for name, parameter in model.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertGreater(parameter.grad.abs().sum().item(), 0., name)
                        before[name] = parameter.detach().clone()
                    torch.optim.SGD(model.parameters(), lr=.2).step()
                    for name, parameter in model.named_parameters():
                        self.assertFalse(torch.equal(before[name], parameter), name)

    def test_without_l_axis_current_prediction_ignores_other_utterances_and_speakers(self):
        for dataset in ("iemocap", "meld"):
            with self.subTest(dataset=dataset):
                config = config_for(dataset, temporal_axis=False)
                model = DialogueMMMixer(config).eval()
                batch = batch_for(config)
                baseline = model(batch)
                changed = clone_batch(batch)
                for modality in ("t", "a", "v"):
                    changed[modality][:, :3] = torch.randn_like(changed[modality][:, :3]) * 100
                    changed[modality][:, 4:] = torch.randn_like(changed[modality][:, 4:]) * 100
                changed["qmask"].zero_()
                changed["qmask"][..., 0] = 1
                modified = model(changed)
                torch.testing.assert_close(baseline["logits"][:, 3], modified["logits"][:, 3], rtol=0, atol=0)
                self.assertFalse(any(".temporal." in name for name, _ in model.named_parameters()))

    def test_without_speaker_split_is_speaker_invariant_but_still_causal_and_contextual(self):
        for dataset in ("iemocap", "meld"):
            with self.subTest(dataset=dataset):
                config = config_for(dataset, speaker_decoupling=False)
                model = DialogueMMMixer(config).eval()
                batch = batch_for(config)
                original = model(batch)
                changed = clone_batch(batch)
                changed["qmask"].zero_()
                changed["qmask"][..., 0] = 1
                torch.testing.assert_close(original["logits"], model(changed)["logits"], rtol=0, atol=0)
                changed = clone_batch(batch)
                for modality in ("t", "a", "v"):
                    changed[modality][:, 3:] = torch.randn_like(changed[modality][:, 3:]) * 20
                torch.testing.assert_close(original["logits"][:, :3], model(changed)["logits"][:, :3], rtol=0, atol=0)
                changed = clone_batch(batch)
                changed["t"][:, 0] = torch.randn_like(changed["t"][:, 0]) * 20
                self.assertGreater((original["logits"][:, 3] - model(changed)["logits"][:, 3]).abs().max().item(), 1e-7)
                self.assertFalse(any(".temporal.gate." in name for name, _ in model.named_parameters()))

    def test_static_m_axis_uses_shared_signed_linear_weights_and_keeps_gradients(self):
        for dataset in ("iemocap", "meld"):
            with self.subTest(dataset=dataset):
                config = config_for(dataset, dynamic_modality=False)
                model = DialogueMMMixer(config).eval()
                matrices = [module for block in model.blocks for module in block.modality.modules()
                            if isinstance(module, nn.Linear) and module.weight.shape == (3, 3)]
                self.assertEqual(len(matrices), config.layers)
                expected = torch.tensor([[-.5, .2, .4], [.1, -.2, .5], [.7, .3, -.1]])
                with torch.no_grad():
                    for module in matrices:
                        self.assertIsNone(module.bias)
                        module.weight.copy_(expected)
                batch = batch_for(config)
                first = model(batch)
                changed = clone_batch(batch)
                for modality in ("t", "a", "v"):
                    changed[modality] = torch.randn_like(changed[modality]) * 10
                second = model(changed)
                torch.testing.assert_close(first["routes"], second["routes"], rtol=0, atol=0)
                self.assertTrue((first["routes"][:, 0, 0] < 0).any())
                self.assertFalse(torch.allclose(first["routes"][:, 0, 0].sum(-1), torch.ones(config.layers, 3)))
                torch.testing.assert_close(first["routes"][:, 0, 0], first["routes"][:, 1, 2], rtol=0, atol=0)
                dialogue_loss(first, batch["labels"])["loss"].backward()
                for module in matrices:
                    self.assertGreater(module.weight.grad.abs().sum().item(), 0.)
                self.assertFalse(any(".modality.router." in name for name, _ in model.named_parameters()))

    def test_without_aux_entropy_removes_heads_and_entropy_inputs_and_uses_main_ce_only(self):
        for dataset in ("iemocap", "meld"):
            with self.subTest(dataset=dataset):
                config = config_for(dataset, auxiliary_entropy=False)
                model = DialogueMMMixer(config).eval()
                batch = batch_for(config)
                with patch("dialogue_mixer.model.normalized_entropy", side_effect=AssertionError("entropy must not run")):
                    output = model(batch)
                for key in ("aux_logits", "uncertainty", "routing_uncertainty"):
                    self.assertIsNone(output[key], key)
                self.assertFalse(any(name.startswith("auxiliary.") for name, _ in model.named_parameters()))
                self.assertEqual(model.aggregate_score[0].in_features, config.dim + 1)
                for block in model.blocks:
                    self.assertEqual(block.modality.router[0].in_features, 3 * config.dim + 3)
                main = F.cross_entropy(output["logits"][batch["umask"]], batch["labels"][batch["umask"]])
                losses = dialogue_loss(output, batch["labels"], auxiliary_weight=3.)
                torch.testing.assert_close(losses["loss"], main, rtol=0, atol=0)
                self.assertEqual(losses["auxiliary"].item(), 0.)
                self.assertTrue(losses["auxiliary"].requires_grad)

    def test_all_ablations_preserve_missing_modality_and_padding_zeros(self):
        for dataset in ("iemocap", "meld"):
            for flag in FLAGS:
                with self.subTest(dataset=dataset, removed=flag):
                    config = config_for(dataset, **{flag: False})
                    model = DialogueMMMixer(config).eval()
                    batch = batch_for(config)
                    batch["v"][0, 1].zero_()
                    for modality in ("t", "a", "v"):
                        batch[modality][0, 2].zero_()
                    original = model(batch)
                    absent = ~original["available"]
                    self.assertEqual(original["hidden"][absent].abs().sum().item(), 0.)
                    self.assertEqual(original["weights"][absent].abs().sum().item(), 0.)
                    for route in original["routes"]:
                        self.assertEqual(route.masked_select(absent.unsqueeze(-1).expand_as(route)).abs().sum().item(), 0.)
                        self.assertEqual(route.masked_select(absent.unsqueeze(-2).expand_as(route)).abs().sum().item(), 0.)
                    changed = clone_batch(batch)
                    for modality in ("t", "a", "v"):
                        changed[modality][~batch["umask"]] = 1e6
                    modified = model(changed)
                    torch.testing.assert_close(original["logits"], modified["logits"], rtol=0, atol=0)
                    self.assertEqual(original["logits"][~batch["umask"]].abs().sum().item(), 0.)
                    self.assertTrue(torch.isfinite(original["logits"]).all())


if __name__ == "__main__":
    unittest.main()
