"""Regression evidence for the fixed-setting mask/context comparisons."""
from __future__ import annotations

import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_COMMIT = "976ed7ea72e09c4163b4e2acc7cfe86478d340d9"


def historical_module(filename, commit=REFERENCE_COMMIT):
    name = "_controlled_reference_" + commit[:8] + "_" + Path(filename).stem
    module = types.ModuleType(name)
    # dataclasses resolves annotations through the defining module.
    sys.modules[name] = module
    source = subprocess.check_output(
        ["git", "show", f"{commit}:dialogue_mixer/{filename}"],
        cwd=ROOT, text=True,
    )
    exec(compile(source, f"{commit}/{filename}", "exec"), module.__dict__)
    return module


def make_config(dataset="iemocap", **overrides):
    values = dict(dim=16, heads=2, dropout=0., attention_dropout=0., modality_dropout=0.)
    values.update(overrides)
    return MixerConfig(dataset, **values)


def make_batch(config):
    length = 5
    batch = {m: torch.randn(2, length, width) for m, width in config.input_dims.items()}
    batch["umask"] = torch.tensor([[True] * length, [True] * 3 + [False] * 2])
    batch["qmask"] = F.one_hot(torch.arange(length).remainder(2).expand(2, -1), config.speakers).float()
    batch["labels"] = torch.arange(length).remainder(config.classes).expand(2, -1).clone()
    batch["labels"][~batch["umask"]] = -100
    batch["v"][0, 1].zero_()
    return batch


def drop_text(available):
    dropped = available.clone()
    dropped[..., 0] = False
    return dropped


class ControlledDialogueMixerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference_model = historical_module("model.py")
        cls.reference_loss = historical_module("loss.py")

    def setUp(self):
        torch.manual_seed(71)
        torch.set_num_threads(1)

    def test_legacy_switch_matches_original_eval_and_training_rng_and_gradients(self):
        for dataset in ("iemocap", "meld"):
            for training in (False, True):
                with self.subTest(dataset=dataset, training=training):
                    config = make_config(dataset, dropout=.3, attention_dropout=.2,
                                         modality_dropout=.7,
                                         separate_auxiliary_mask=False,
                                         auxiliary_context="projection")
                    reference_config = self.reference_model.MixerConfig(
                        dataset, dim=16, heads=2, dropout=.3,
                        attention_dropout=.2, modality_dropout=.7)
                    model = DialogueMMMixer(config).train(training)
                    reference = self.reference_model.DialogueMMMixer(reference_config).train(training)
                    reference.load_state_dict(model.state_dict(), strict=True)
                    batch = make_batch(config)
                    torch.manual_seed(119)
                    actual = model(batch)
                    actual_rng = torch.get_rng_state().clone()
                    torch.manual_seed(119)
                    expected = reference(batch)
                    self.assertTrue(torch.equal(torch.get_rng_state(), actual_rng))
                    for key in expected:
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0,
                                                   msg=lambda msg, k=key: f"{k}: {msg}")
                    actual_loss = dialogue_loss(actual, batch["labels"])
                    expected_loss = self.reference_loss.dialogue_loss(expected, batch["labels"])
                    for key in actual_loss:
                        torch.testing.assert_close(actual_loss[key], expected_loss[key])
                    actual_loss["loss"].backward()
                    expected_loss["loss"].backward()
                    expected_parameters = dict(reference.named_parameters())
                    for name, param in model.named_parameters():
                        other = expected_parameters[name]
                        self.assertEqual(param.grad is None, other.grad is None, name)
                        if param.grad is not None:
                            torch.testing.assert_close(param.grad, other.grad, atol=1e-6,
                                                       rtol=1e-5, msg=lambda msg, n=name: f"{n}: {msg}")

    def test_defaults_preserve_corrected_v2_forward_rng_and_unweighted_gradients(self):
        commit = "fc72d78f30201d070942e1d236e94d449c431343"
        reference_model = historical_module("model.py", commit)
        reference_loss = historical_module("loss.py", commit)
        for dataset in ("iemocap", "meld"):
            for training in (False, True):
                with self.subTest(dataset=dataset, training=training):
                    config = make_config(dataset, dropout=.3, attention_dropout=.2,
                                         modality_dropout=.7)
                    self.assertTrue(config.separate_auxiliary_mask)
                    self.assertEqual(config.auxiliary_context, "first_l")
                    reference_config = reference_model.MixerConfig(
                        dataset, dim=16, heads=2, dropout=.3,
                        attention_dropout=.2, modality_dropout=.7)
                    model = DialogueMMMixer(config).train(training)
                    reference = reference_model.DialogueMMMixer(reference_config).train(training)
                    reference.load_state_dict(model.state_dict(), strict=True)
                    batch = make_batch(config)
                    torch.manual_seed(119)
                    actual = model(batch)
                    actual_rng = torch.get_rng_state().clone()
                    torch.manual_seed(119)
                    expected = reference(batch)
                    self.assertTrue(torch.equal(torch.get_rng_state(), actual_rng))
                    for key in expected:
                        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0,
                                                   msg=lambda msg, k=key: f"{k}: {msg}")
                    actual_loss = dialogue_loss(actual, batch["labels"], class_weights=None)
                    expected_loss = reference_loss.dialogue_loss(expected, batch["labels"],
                                                                 class_weights=None)
                    for key in actual_loss:
                        torch.testing.assert_close(actual_loss[key], expected_loss[key])
                    actual_loss["loss"].backward()
                    expected_loss["loss"].backward()
                    expected_parameters = dict(reference.named_parameters())
                    for name, parameter in model.named_parameters():
                        other = expected_parameters[name]
                        self.assertEqual(parameter.grad is None, other.grad is None, name)
                        if parameter.grad is not None:
                            torch.testing.assert_close(parameter.grad, other.grad, atol=1e-6,
                                                       rtol=1e-5, msg=lambda msg, n=name: f"{n}: {msg}")

    def test_mask_only_fix_preserves_main_path_and_supervises_dropped_text(self):
        legacy_config = make_config(separate_auxiliary_mask=False, auxiliary_context="projection")
        fixed_config = make_config(separate_auxiliary_mask=True, auxiliary_context="projection")
        legacy = DialogueMMMixer(legacy_config).train()
        fixed = DialogueMMMixer(fixed_config).train()
        fixed.load_state_dict(legacy.state_dict(), strict=True)
        batch = make_batch(fixed_config)
        with patch.object(legacy, "_drop_modalities", side_effect=drop_text):
            before = legacy(batch)
        with patch.object(fixed, "_drop_modalities", side_effect=drop_text):
            after = fixed(batch)
        for key in ("logits", "hidden", "fused", "weights", "routes", "routing_uncertainty"):
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
        self.assertFalse(before["auxiliary_available"][..., 0].any())
        self.assertTrue(after["auxiliary_available"][..., 0][batch["umask"]].all())
        for output, model, should_have_gradient in ((before, legacy, False), (after, fixed, True)):
            dialogue_loss(output, batch["labels"])["auxiliary"].backward()
            grad = model.auxiliary["t"].weight.grad
            if should_have_gradient:
                self.assertGreater(grad.abs().sum().item(), 0)
            else:
                self.assertEqual(grad.abs().sum().item(), 0)
        valid = batch["umask"]
        expected_auxiliary = []
        for b, t in valid.nonzero().tolist():
            present = after["physical_available"][b, t]
            expected_auxiliary.append(F.cross_entropy(
                after["aux_logits"][b, t, present],
                batch["labels"][b, t].expand(int(present.sum()))))
        torch.testing.assert_close(dialogue_loss(after, batch["labels"])["auxiliary"],
                                   torch.stack(expected_auxiliary).mean())

    def test_context_choice_changes_only_whether_auxiliary_head_uses_history(self):
        for context in ("projection", "first_l"):
            with self.subTest(context=context):
                config = make_config(auxiliary_context=context, separate_auxiliary_mask=True)
                model = DialogueMMMixer(config).eval()
                batch = make_batch(config)
                original = model(batch)
                changed = {k: v.clone() for k, v in batch.items()}
                changed["t"][:, 0] = torch.randn_like(changed["t"][:, 0]) * 10
                modified = model(changed)
                delta = (original["aux_logits"][:, 2, 0] - modified["aux_logits"][:, 2, 0]).abs().max().item()
                if context == "projection":
                    self.assertEqual(delta, 0)
                else:
                    self.assertGreater(delta, 1e-6)
                # A text history edit does not enter audio/vision auxiliary heads.
                torch.testing.assert_close(original["aux_logits"][:, :, 1:], modified["aux_logits"][:, :, 1:])
                self.assertFalse(original["uncertainty"].requires_grad)

    def test_available_diagonal_is_retained_in_all_controlled_modes(self):
        for separate, context in ((False, "projection"), (True, "projection"), (True, "first_l")):
            with self.subTest(separate=separate, context=context):
                config = make_config(separate_auxiliary_mask=separate, auxiliary_context=context)
                model = DialogueMMMixer(config).eval()
                output = model(make_batch(config))
                diagonal = output["routes"].diagonal(dim1=-2, dim2=-1)
                available = output["available"].expand_as(diagonal)
                self.assertTrue((diagonal[available] > 0).all())
                self.assertEqual(diagonal[~available].abs().sum().item(), 0)
                torch.testing.assert_close(output["routes"].sum(-1), available.float())


if __name__ == "__main__":
    unittest.main()
