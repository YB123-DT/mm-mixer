"""Integration checks for independent auxiliary CE and entropy attribution."""
from __future__ import annotations

from dataclasses import fields
from pathlib import Path
import subprocess
import sys
import types
import unittest

import torch
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "A0": (False, "none", "none"),
    "A1": (True, "none", "none"),
    "A2": (True, "concat", "none"),
    "A3": (True, "none", "concat"),
    "A4": (True, "concat", "concat"),
    "A5": (True, "bias", "none"),
    "A6": (True, "none", "bias"),
}


def settings(**overrides):
    values = dict(dim=16, heads=2, layers=2, dropout=0., attention_dropout=0.,
                  modality_dropout=0., auxiliary_context="projection")
    values.update(overrides)
    return values


def batch_for(config):
    torch.manual_seed(911)
    batch = {m: torch.randn(2, 6, width) for m, width in config.input_dims.items()}
    batch["umask"] = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    batch["qmask"] = F.one_hot(torch.arange(6).remainder(2).expand(2, -1), config.speakers).float()
    batch["labels"] = torch.arange(6).remainder(config.classes).expand(2, -1).clone()
    batch["labels"][~batch["umask"]] = -100
    batch["v"][0, 1].zero_()
    for m in ("t", "a", "v"):
        batch[m][0, 2].zero_()
    return batch


def clone_batch(batch):
    return {key: value.clone() for key, value in batch.items()}


def change_auxiliary_confidence(model):
    with torch.no_grad():
        for index, head in enumerate(model.auxiliary.values()):
            head.weight.zero_()
            head.bias.zero_()
            head.bias[0] = 1. + 5. * index


class EntropyAttributionIntegrationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(73)

    def config(self, dataset="iemocap", variant="A4", **overrides):
        required = {"auxiliary_supervision", "router_entropy", "fusion_entropy"}
        self.assertTrue(required <= {field.name for field in fields(MixerConfig)},
                        "independent auxiliary supervision and entropy configuration is missing")
        supervision, router, fusion = VARIANTS[variant]
        return MixerConfig(dataset, **settings(auxiliary_supervision=supervision,
                                              router_entropy=router, fusion_entropy=fusion,
                                              **overrides))

    def test_explicit_a4_matches_historical_initialization_outputs_rng_and_gradients(self):
        name = "_aux_entropy_attribution_historical_model"
        reference = types.ModuleType(name)
        sys.modules[name] = reference
        try:
            source = subprocess.check_output(["git", "show", "c6dd2f8:dialogue_mixer/model.py"],
                                             cwd=ROOT, text=True)
            exec(compile(source, "c6dd2f8/model.py", "exec"), reference.__dict__)
            for dataset in ("iemocap", "meld"):
                opts = dict(dropout=.3, attention_dropout=.2, modality_dropout=.4)
                torch.manual_seed(112)
                actual = DialogueMMMixer(self.config(dataset, **opts))
                actual_rng = torch.get_rng_state().clone()
                torch.manual_seed(112)
                expected = reference.DialogueMMMixer(reference.MixerConfig(dataset, **settings(**opts)))
                self.assertTrue(torch.equal(actual_rng, torch.get_rng_state()))
                self.assertEqual(actual.state_dict().keys(), expected.state_dict().keys())
                for key, value in actual.state_dict().items():
                    torch.testing.assert_close(value, expected.state_dict()[key], rtol=0, atol=0)
                batch = batch_for(actual.config)
                for training in (False, True):
                    with self.subTest(dataset=dataset, training=training):
                        actual.train(training); expected.train(training)
                        actual.zero_grad(set_to_none=True); expected.zero_grad(set_to_none=True)
                        torch.manual_seed(193)
                        output = actual(batch)
                        rng = torch.get_rng_state().clone()
                        torch.manual_seed(193)
                        baseline = expected(batch)
                        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                        for key in baseline:
                            torch.testing.assert_close(output[key], baseline[key], rtol=0, atol=0,
                                                       msg=lambda msg, k=key: f"{k}: {msg}")
                        dialogue_loss(output, batch["labels"])["loss"].backward()
                        dialogue_loss(baseline, batch["labels"])["loss"].backward()
                        expected_parameters = dict(expected.named_parameters())
                        for key, parameter in actual.named_parameters():
                            other = expected_parameters[key].grad
                            if other is None:
                                self.assertIsNone(parameter.grad, key)
                            else:
                                torch.testing.assert_close(parameter.grad, other, rtol=0, atol=0,
                                                           msg=lambda msg, k=key: f"gradient {k}: {msg}")
        finally:
            sys.modules.pop(name, None)

    def test_all_variants_train_on_both_datasets_with_finite_updates(self):
        for dataset in ("iemocap", "meld"):
            for variant in VARIANTS:
                with self.subTest(dataset=dataset, variant=variant):
                    config = self.config(dataset, variant)
                    model = DialogueMMMixer(config).train()
                    before = {key: parameter.detach().clone() for key, parameter in model.named_parameters()}
                    batch = batch_for(config)
                    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
                    output = model(batch)
                    loss = dialogue_loss(output, batch["labels"])
                    self.assertTrue(torch.isfinite(loss["loss"]))
                    self.assertEqual(loss["auxiliary"].item() == 0., variant == "A0")
                    loss["loss"].backward()
                    for key, parameter in model.named_parameters():
                        if parameter.grad is not None:
                            self.assertTrue(torch.isfinite(parameter.grad).all(), key)
                    optimizer.step()
                    changed = {key for key, parameter in model.named_parameters()
                               if not torch.equal(before[key], parameter)}
                    self.assertIn("classifier.weight", changed)
                    if variant != "A0":
                        self.assertTrue(any(key.startswith("auxiliary.") for key in changed))
                    if variant in ("A5", "A6"):
                        self.assertTrue(any("entropy_bias" in key for key in changed), changed)
                    for value in output.values():
                        if torch.is_tensor(value):
                            self.assertTrue(torch.isfinite(value).all())

    def test_a0_and_a1_start_with_identical_main_paths_and_random_draws(self):
        for dataset in ("iemocap", "meld"):
            opts = dict(dropout=.3, attention_dropout=.2, modality_dropout=.4)
            torch.manual_seed(44)
            a0 = DialogueMMMixer(self.config(dataset, "A0", **opts))
            initialization_rng = torch.get_rng_state().clone()
            torch.manual_seed(44)
            a1 = DialogueMMMixer(self.config(dataset, "A1", **opts))
            self.assertTrue(torch.equal(initialization_rng, torch.get_rng_state()))
            self.assertEqual(a0.state_dict().keys(), a1.state_dict().keys())
            for name, value in a0.state_dict().items():
                torch.testing.assert_close(value, a1.state_dict()[name], rtol=0, atol=0)
            batch = batch_for(a0.config)
            for training in (False, True):
                a0.train(training); a1.train(training)
                torch.manual_seed(188)
                before = a0(batch)
                rng = torch.get_rng_state().clone()
                torch.manual_seed(188)
                after = a1(batch)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertIsNone(before["aux_logits"])
                self.assertIsNotNone(after["aux_logits"])
                for key in ("logits", "routes", "weights", "hidden", "fused"):
                    torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)

    def test_main_loss_cannot_train_auxiliary_heads_but_auxiliary_ce_can(self):
        for variant in ("A1", "A2", "A3", "A4", "A5", "A6"):
            with self.subTest(variant=variant):
                config = self.config(variant=variant)
                model = DialogueMMMixer(config).eval()
                batch = batch_for(config)
                output = model(batch)
                dialogue_loss(output, batch["labels"])["main"].backward()
                for parameter in model.auxiliary.parameters():
                    self.assertTrue(parameter.grad is None or parameter.grad.abs().sum().item() == 0.)
                model.zero_grad(set_to_none=True)
                dialogue_loss(model(batch), batch["labels"])["auxiliary"].backward()
                self.assertTrue(any(parameter.grad is not None and parameter.grad.abs().sum().item() > 0.
                                    for parameter in model.auxiliary.parameters()))

    def test_a1_auxiliary_confidence_does_not_change_any_main_path_output(self):
        for dataset in ("iemocap", "meld"):
            model = DialogueMMMixer(self.config(dataset, "A1")).eval()
            batch = batch_for(model.config)
            before = model(batch)
            change_auxiliary_confidence(model)
            after = model(batch)
            self.assertFalse(torch.equal(before["aux_logits"], after["aux_logits"]))
            for key in ("logits", "routes", "weights", "hidden", "fused"):
                torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)

    def test_router_only_entropy_changes_routes_with_no_direct_fusion_entropy_input(self):
        for variant in ("A2", "A5"):
            model = DialogueMMMixer(self.config(variant=variant)).eval()
            captured = []
            handle = model.aggregate_score.register_forward_pre_hook(
                lambda module, args: captured.append(args[0].detach().clone()))
            batch = batch_for(model.config)
            try:
                before = model(batch)
                change_auxiliary_confidence(model)
                after = model(batch)
            finally:
                handle.remove()
            self.assertFalse(torch.equal(before["routes"], after["routes"]))
            self.assertEqual(captured[0].shape[-1], model.config.dim + 1)
            self.assertEqual(captured[1].shape[-1], model.config.dim + 1)
            for context, output in zip(captured, (before, after)):
                expected = torch.cat((model.aggregate_norm(output["hidden"]) * output["available"].unsqueeze(-1),
                                      output["available"].to(context.dtype).unsqueeze(-1)), dim=-1)
                torch.testing.assert_close(context, expected, rtol=0, atol=0)

    def test_fusion_only_entropy_leaves_hidden_and_routes_identical(self):
        for variant in ("A3", "A6"):
            model = DialogueMMMixer(self.config(variant=variant)).eval()
            batch = batch_for(model.config)
            before = model(batch)
            change_auxiliary_confidence(model)
            after = model(batch)
            for key in ("routes", "hidden"):
                torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
            self.assertFalse(torch.equal(before["weights"], after["weights"]))

    def test_causality_padding_and_physical_missing_masks_hold_for_all_variants(self):
        for dataset in ("iemocap", "meld"):
            for variant in VARIANTS:
                with self.subTest(dataset=dataset, variant=variant):
                    model = DialogueMMMixer(self.config(dataset, variant)).eval()
                    batch = batch_for(model.config)
                    before = model(batch)
                    altered = clone_batch(batch)
                    for modality in ("t", "a", "v"):
                        altered[modality][:, 4:] = torch.randn_like(altered[modality][:, 4:]) * 50.
                    after = model(altered)
                    torch.testing.assert_close(before["logits"][:, :4], after["logits"][:, :4], rtol=0, atol=0)
                    self.assertEqual(before["hidden"][~before["available"]].abs().sum().item(), 0.)
                    self.assertEqual(before["weights"][~before["available"]].abs().sum().item(), 0.)
                    self.assertEqual(before["logits"][~batch["umask"]].abs().sum().item(), 0.)
                    self.assertEqual(before["routes"][:, 0, 1, :, 2].abs().sum().item(), 0.)
                    self.assertEqual(before["routes"][:, 0, 1, 2, :].abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
