"""Four-block capacity checks without changing existing model defaults."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.train import main


def batch_for(config):
    batch = {m: torch.randn(2, 6, width) for m, width in config.input_dims.items()}
    batch["umask"] = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    batch["qmask"] = F.one_hot(torch.arange(6).remainder(2).expand(2, -1), config.speakers).float()
    batch["labels"] = torch.arange(6).remainder(config.classes).expand(2, -1).clone()
    batch["labels"][~batch["umask"]] = -100
    batch["v"][0, 1].zero_()
    for modality in ("t", "a", "v"):
        batch[modality][0, 2].zero_()
    return batch


class FourLayerMixerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(719)
        torch.set_num_threads(1)

    def test_four_layers_train_every_active_parameter_and_preserve_masks(self):
        for dataset in ("iemocap", "meld"):
            with self.subTest(dataset=dataset):
                config = MixerConfig(dataset, dim=16, heads=2, layers=4, dropout=0.,
                                     attention_dropout=0., modality_dropout=0.,
                                     auxiliary_context="projection")
                model = DialogueMMMixer(config).train()
                batch = batch_for(config)
                order, handles = [], []
                for index, block in enumerate(model.blocks):
                    for axis, module in (("L", block.temporal), ("M", block.modality), ("D", block.ffn)):
                        handles.append(module.register_forward_hook(
                            lambda module, args, out, name=f"{axis}{index}": order.append(name)))
                try:
                    output = model(batch)
                finally:
                    for handle in handles:
                        handle.remove()
                self.assertEqual(order, ["L0", "M0", "D0", "M1", "L1", "D1",
                                         "L2", "M2", "D2", "M3", "L3", "D3"])
                self.assertEqual(output["routes"].shape, (4, 2, 6, 3, 3))
                absent = ~output["available"]
                self.assertEqual(output["hidden"][absent].count_nonzero().item(), 0)
                self.assertEqual(output["weights"][absent].count_nonzero().item(), 0)
                self.assertEqual(output["logits"][~batch["umask"]].count_nonzero().item(), 0)
                for route in output["routes"]:
                    self.assertEqual(route.masked_select(absent.unsqueeze(-1).expand_as(route)).count_nonzero().item(), 0)
                    self.assertEqual(route.masked_select(absent.unsqueeze(-2).expand_as(route)).count_nonzero().item(), 0)
                loss = dialogue_loss(output, batch["labels"])["loss"]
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

    def test_four_layers_remain_causal_and_ignore_padding_features(self):
        for dataset in ("iemocap", "meld"):
            with self.subTest(dataset=dataset):
                config = MixerConfig(dataset, dim=16, heads=2, layers=4, dropout=0.,
                                     attention_dropout=0., modality_dropout=0.,
                                     auxiliary_context="projection")
                model = DialogueMMMixer(config).eval()
                batch = batch_for(config)
                baseline = model(batch)
                changed = {k: v.clone() for k, v in batch.items()}
                for modality in ("t", "a", "v"):
                    changed[modality][:, 3:] = torch.randn_like(changed[modality][:, 3:]) * 20
                changed["qmask"][:, 3:] = changed["qmask"][:, 3:].roll(1, -1)
                torch.testing.assert_close(baseline["logits"][:, :3], model(changed)["logits"][:, :3],
                                           rtol=1e-6, atol=1e-6)
                changed = {k: v.clone() for k, v in batch.items()}
                for modality in ("t", "a", "v"):
                    changed[modality][~batch["umask"]] = 1e6
                torch.testing.assert_close(baseline["logits"], model(changed)["logits"], rtol=0, atol=0)

    def test_dim384_eight_heads_and_cli_four_layers_on_both_datasets(self):
        for dataset in ("iemocap", "meld"):
            with self.subTest(dataset=dataset):
                config = MixerConfig(dataset, dim=384, heads=8, layers=4, dropout=0.,
                                     attention_dropout=0., modality_dropout=0.,
                                     auxiliary_context="projection")
                with torch.no_grad():
                    output = DialogueMMMixer(config).eval()(batch_for(config))
                self.assertEqual(output["hidden"].shape, (2, 6, 3, 384))
                self.assertTrue(torch.isfinite(output["logits"]).all())
                argv = ["dialogue_mixer", "train", "--dataset", dataset, "--pickle", "/unused.pkl",
                        "--output", "/unused", "--layers", "4", "--dim", "384", "--heads", "8",
                        "--auxiliary-context", "projection", "--no-class-weight"]
                with patch("sys.argv", argv), patch("dialogue_mixer.train.run_training") as train:
                    main()
                args, parsed = train.call_args.args
                self.assertEqual(parsed.layers, 4)
                self.assertEqual(parsed.dim, 384)
                self.assertEqual(parsed.heads, 8)
                self.assertEqual(args.epochs, 100 if dataset == "iemocap" else 50)


if __name__ == "__main__":
    unittest.main()
