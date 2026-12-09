from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.model import masked_softmax, normalized_entropy
from dialogue_mixer.train import is_improvement, validate_biggpu_devices


def batch_for(config, length=5):
    features = {m: torch.randn(2, length, width) for m, width in config.input_dims.items()}
    features["umask"] = torch.tensor([[True] * length, [True] * (length - 2) + [False] * 2])
    speakers = torch.arange(length).remainder(2).expand(2, -1)
    features["qmask"] = F.one_hot(speakers, config.speakers).float()
    features["labels"] = torch.arange(length).remainder(config.classes).expand(2, -1).clone()
    features["labels"][~features["umask"]] = -100
    return features


def config_for(dataset="iemocap", **kwargs):
    return MixerConfig(dataset, dim=16, heads=2, dropout=0, attention_dropout=0, modality_dropout=0, **kwargs)


class DialogueMixerModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        torch.set_num_threads(1)

    def test_both_datasets_forward_backward_and_parameter_updates(self):
        for dataset in ("iemocap", "meld"):
            config = config_for(dataset)
            model = DialogueMMMixer(config)
            batch = batch_for(config)
            result = model(batch)
            self.assertEqual(result["logits"].shape, (2, 5, config.classes))
            self.assertEqual(result["hidden"].shape, (2, 5, 3, 16))
            self.assertFalse(result["uncertainty"].requires_grad)
            loss = dialogue_loss(result, batch["labels"])["loss"]
            loss.backward()
            before = {}
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                before[name] = parameter.detach().clone()
            torch.optim.SGD(model.parameters(), lr=0.1).step()
            for name, parameter in model.named_parameters():
                self.assertFalse(torch.equal(before[name], parameter), name)

    def test_causal_future_features_and_speakers_do_not_change_prefix(self):
        config = config_for()
        model = DialogueMMMixer(config).eval()
        batch = batch_for(config)
        original = model(batch)["logits"][:, :2]
        changed = {k: v.clone() for k, v in batch.items()}
        for m in ("t", "a", "v"):
            changed[m][:, 2:] = torch.randn_like(changed[m][:, 2:]) * 10
        changed["qmask"][:, 2:] = changed["qmask"][:, 2:].flip(-1)
        torch.testing.assert_close(original, model(changed)["logits"][:, :2], atol=1e-6, rtol=1e-6)

    def test_bidirectional_mode_can_use_future(self):
        config = config_for(causal=False)
        model = DialogueMMMixer(config).eval()
        batch = batch_for(config)
        before = model(batch)["logits"][:, 0]
        batch["t"][:, 3:] = torch.randn_like(batch["t"][:, 3:]) * 10
        self.assertGreater((before - model(batch)["logits"][:, 0]).abs().max().item(), 1e-6)

    def test_padding_and_missing_values_stay_zero_even_with_biases(self):
        config = config_for()
        model = DialogueMMMixer(config).eval()
        batch = batch_for(config)
        batch["v"].zero_()
        batch["t"][0, 2].zero_()
        batch["a"][0, 2].zero_()  # A wholly missing valid utterance.
        baseline = model(batch)
        missing = ~baseline["available"]
        self.assertTrue(torch.equal(baseline["hidden"][missing], torch.zeros_like(baseline["hidden"][missing])))
        self.assertTrue(torch.isfinite(baseline["logits"]).all())
        for m in ("t", "a", "v"):
            batch[m][~batch["umask"]] = 1e9
        modified = model(batch)
        torch.testing.assert_close(baseline["logits"][batch["umask"]], modified["logits"][batch["umask"]])
        self.assertEqual(modified["weights"][..., 2].abs().sum().item(), 0)
        self.assertEqual(modified["routes"][..., 2].abs().sum().item(), 0)

    def test_routing_rows_sum_to_one_only_when_available(self):
        config = config_for()
        batch = batch_for(config)
        batch["v"][0, 1].zero_()
        result = DialogueMMMixer(config).eval()(batch)
        expected = result["available"].float()
        torch.testing.assert_close(result["routes"].sum(-1), expected.expand(config.layers, -1, -1, -1))
        expected_fusion = result["available"].any(-1).float()
        torch.testing.assert_close(result["weights"].sum(-1), expected_fusion)

    def test_no_inter_speaker_keys_and_all_masked_softmax_are_safe(self):
        config = config_for()
        batch = batch_for(config)
        batch["qmask"].zero_()
        batch["qmask"][..., 0] = 1
        model = DialogueMMMixer(config)
        loss = dialogue_loss(model(batch), batch["labels"])["loss"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for dtype in (torch.float32, torch.float16):
            scores = torch.randn(2, 3, dtype=dtype, requires_grad=True)
            weights = masked_softmax(scores, torch.zeros(2, 3, dtype=torch.bool))
            self.assertTrue(torch.equal(weights, torch.zeros_like(weights)))
            weights.sum().backward()
            self.assertTrue(torch.isfinite(scores.grad).all())

    def test_auxiliary_loss_exactly_ignores_missing_and_padding(self):
        config = config_for()
        batch = batch_for(config)
        batch["v"].zero_()
        result = DialogueMMMixer(config)(batch)
        loss = dialogue_loss(result, batch["labels"], 0.3)
        valid = batch["umask"]
        y = batch["labels"][valid]
        reference = F.cross_entropy(result["logits"][valid], y)
        aux = result["aux_logits"][valid]
        reference_aux = (F.cross_entropy(aux[:, 0], y, reduction="none") + F.cross_entropy(aux[:, 1], y, reduction="none")).mean() / 2
        torch.testing.assert_close(loss["loss"], reference + 0.3 * reference_aux)
        result["available"].zero_()
        self.assertEqual(dialogue_loss(result, batch["labels"])["auxiliary"].item(), 0)

    def test_aux_entropy_detaches_and_dropout_never_drops_last_modality(self):
        logits = torch.randn(3, 6, requires_grad=True)
        u = normalized_entropy(logits)
        self.assertFalse(u.requires_grad)
        self.assertTrue(((u >= 0) & (u <= 1)).all())
        model = DialogueMMMixer(MixerConfig("iemocap", dim=16, heads=2, modality_dropout=0.99))
        available = torch.ones(2, 100, 3, dtype=torch.bool)
        available[:, :10, 1:] = False
        dropped = model._drop_modalities(available)
        self.assertTrue(dropped.any(-1).all())
        self.assertTrue(torch.equal(dropped[:, :10], available[:, :10]))
        self.assertTrue((dropped[:, 10:].sum(-1) == 2).any())
        model.eval()
        self.assertTrue(torch.equal(model._drop_modalities(available), available))

    def test_selection_keeps_strict_test_peak_and_first_tie(self):
        self.assertTrue(is_improvement(0.7, 0.6))
        self.assertFalse(is_improvement(0.7, 0.7))
        self.assertFalse(is_improvement(0.6, 0.7))

    def test_biggpu_device_identity_requires_healthy_full_uuids(self):
        inventory = "4, GPU-bad\n6, GPU-healthy\n7, GPU-also-healthy\n"
        validate_biggpu_devices("GPU-healthy", inventory)
        validate_biggpu_devices("GPU-healthy,GPU-also-healthy", inventory)
        for visible in ("4", "6", "GPU-bad", "GPU-heal", "", "GPU-unknown", "GPU-healthy,GPU-healthy"):
            with self.subTest(visible=visible), self.assertRaises(ValueError):
                validate_biggpu_devices(visible, inventory)
        with self.assertRaises(ValueError):
            validate_biggpu_devices("GPU-healthy", "6, GPU-healthy\n")


if __name__ == "__main__":
    unittest.main()
