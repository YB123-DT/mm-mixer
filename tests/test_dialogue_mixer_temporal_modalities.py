"""Per-modality L-axis ablations keep inputs, M/D axes and shared weights intact."""
from __future__ import annotations

from contextlib import redirect_stderr
import io
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from dialogue_mixer import DialogueMMMixer, MixerConfig, dialogue_loss
from dialogue_mixer.model import MODALITIES, SpeakerTemporalMixing


ROOT = Path(__file__).resolve().parents[1]
REMOVALS = {"av": 0, "tv": 1, "ta": 2}


def make_config(dataset="iemocap", **overrides):
    settings = dict(dim=16, heads=2, dropout=0., attention_dropout=0.,
                    modality_dropout=0., auxiliary_context="projection")
    settings.update(overrides)
    return MixerConfig(dataset, **settings)


def make_batch(config):
    length = 6
    batch = {m: torch.randn(2, length, width) for m, width in config.input_dims.items()}
    batch["umask"] = torch.tensor([[True] * length, [True] * 4 + [False] * 2])
    batch["qmask"] = F.one_hot(torch.arange(length).remainder(2).expand(2, -1), config.speakers).float()
    batch["labels"] = torch.arange(length).remainder(config.classes).expand(2, -1).clone()
    batch["labels"][~batch["umask"]] = -100
    batch["v"][0, 1].zero_()
    return batch


def temporal_inputs(config):
    batch = make_batch(config)
    value = torch.randn(2, 6, 3, config.dim)
    available = batch["umask"].unsqueeze(-1).expand(-1, -1, 3).clone()
    available[0, 1, 2] = False
    available[0, 2, 0] = False
    return value, available, batch["qmask"]


class TemporalModalityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(831)
        torch.set_num_threads(1)

    def test_disabled_stream_is_masked_identity_and_other_streams_and_rng_match(self):
        for split in (True, False):
            config = make_config(dropout=.3, attention_dropout=.2, speaker_decoupling=split)
            baseline = SpeakerTemporalMixing(config)
            value, available, speakers = temporal_inputs(config)
            for training in (False, True):
                baseline.train(training)
                for selected, disabled in REMOVALS.items():
                    with self.subTest(split=split, training=training, enabled=selected):
                        ablated = SpeakerTemporalMixing(make_config(
                            dropout=.3, attention_dropout=.2, speaker_decoupling=split,
                            temporal_modalities=selected)).train(training)
                        ablated.load_state_dict(baseline.state_dict(), strict=True)
                        torch.manual_seed(117)
                        expected = baseline(value, available, speakers)
                        expected_rng = torch.get_rng_state().clone()
                        torch.manual_seed(117)
                        actual = ablated(value, available, speakers)
                        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                        torch.testing.assert_close(actual[:, :, disabled],
                                                   value[:, :, disabled] * available[:, :, disabled, None],
                                                   rtol=0, atol=0)
                        for index, modality in enumerate(MODALITIES):
                            if modality in selected:
                                torch.testing.assert_close(actual[:, :, index], expected[:, :, index],
                                                           rtol=0, atol=0)
                        self.assertEqual(actual[~available].abs().sum().item(), 0.)

    def test_selected_l_stream_loses_own_history_but_other_l_streams_keep_it(self):
        for split in (True, False):
            for selected, disabled in REMOVALS.items():
                with self.subTest(split=split, enabled=selected):
                    config = make_config(temporal_modalities=selected, speaker_decoupling=split)
                    layer = SpeakerTemporalMixing(config).eval()
                    value, available, speakers = temporal_inputs(config)
                    original = layer(value, available, speakers)
                    for index in range(3):
                        changed = value.clone()
                        changed[:, 0, index] = torch.randn_like(changed[:, 0, index]) * 20
                        actual = layer(changed, available, speakers)
                        difference = (actual[:, 3, index] - original[:, 3, index]).abs().max().item()
                        if index == disabled:
                            self.assertEqual(difference, 0.)
                        else:
                            self.assertGreater(difference, 1e-7)

    def test_every_block_bypasses_selected_l_stream_including_contextual_auxiliary(self):
        for dataset in ("iemocap", "meld"):
            for selected, disabled in REMOVALS.items():
                for context in ("projection", "first_l"):
                    with self.subTest(dataset=dataset, enabled=selected, context=context):
                        config = make_config(dataset, temporal_modalities=selected,
                                             auxiliary_context=context, layers=3,
                                             dropout=.2, attention_dropout=.1,
                                             modality_dropout=.7)
                        model = DialogueMMMixer(config).train()
                        called = set()

                        def capture(index):
                            def check(module, inputs, output):
                                value, available, _ = inputs
                                torch.testing.assert_close(
                                    output[:, :, disabled],
                                    value[:, :, disabled] * available[:, :, disabled, None],
                                    rtol=0, atol=0)
                                called.add(index)
                            return check

                        handles = [block.temporal.register_forward_hook(capture(i))
                                   for i, block in enumerate(model.blocks)]
                        try:
                            output = model(make_batch(config))
                        finally:
                            for handle in handles:
                                handle.remove()
                        self.assertEqual(called, set(range(config.layers)))
                        self.assertTrue(torch.isfinite(output["logits"]).all())

    def test_ablation_keeps_raw_modality_auxiliary_supervision_and_m_routing(self):
        for dataset in ("iemocap", "meld"):
            for selected, disabled in REMOVALS.items():
                with self.subTest(dataset=dataset, enabled=selected):
                    config = make_config(dataset, temporal_modalities=selected)
                    output = DialogueMMMixer(config).eval()(make_batch(config))
                    self.assertTrue(output["physical_available"][0, 0].all())
                    self.assertTrue(output["auxiliary_available"][0, 0, disabled])
                    self.assertTrue(output["available"][0, 0, disabled])
                    self.assertGreater(output["aux_logits"][0, 0, disabled].abs().sum().item(), 0.)
                    # Disabled L stream remains an available M-axis source, to every target.
                    self.assertTrue((output["routes"][:, 0, 0, :, disabled] > 0).all())
                    self.assertGreater(output["weights"][0, 0, disabled].item(), 0.)

    def test_both_datasets_all_ablations_train_every_active_shared_parameter(self):
        for dataset in ("iemocap", "meld"):
            for selected in REMOVALS:
                with self.subTest(dataset=dataset, enabled=selected):
                    config = make_config(dataset, temporal_modalities=selected)
                    model = DialogueMMMixer(config).train()
                    batch = make_batch(config)
                    output = model(batch)
                    self.assertEqual(output["logits"].shape, (2, 6, config.classes))
                    loss = dialogue_loss(output, batch["labels"])["loss"]
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for name, parameter in model.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertGreater(parameter.grad.abs().sum().item(), 0., name)

    def test_ablation_does_not_change_parameter_values_keys_or_counts_at_initialization(self):
        for dataset in ("iemocap", "meld"):
            torch.manual_seed(51)
            baseline = DialogueMMMixer(make_config(dataset))
            for selected in REMOVALS:
                with self.subTest(dataset=dataset, enabled=selected):
                    torch.manual_seed(51)
                    actual = DialogueMMMixer(make_config(dataset, temporal_modalities=selected))
                    self.assertEqual(actual.state_dict().keys(), baseline.state_dict().keys())
                    self.assertEqual(sum(p.numel() for p in actual.parameters()),
                                     sum(p.numel() for p in baseline.parameters()))
                    for key, value in actual.state_dict().items():
                        torch.testing.assert_close(value, baseline.state_dict()[key], rtol=0, atol=0)
                    actual.load_state_dict(baseline.state_dict(), strict=True)

    def test_default_matches_historical_initialization_forward_and_rng(self):
        commit = "01b9fc2184ef872ae4e978a76a5a288e0b613270"
        name = "_temporal_modalities_reference_model"
        reference = types.ModuleType(name)
        sys.modules[name] = reference
        source = subprocess.check_output(["git", "show", f"{commit}:dialogue_mixer/model.py"],
                                         cwd=ROOT, text=True)
        exec(compile(source, f"{commit}/model.py", "exec"), reference.__dict__)
        for dataset in ("iemocap", "meld"):
            for context in ("projection", "first_l"):
                settings = dict(dim=16, heads=2, dropout=.3, attention_dropout=.2,
                                modality_dropout=.4, auxiliary_context=context)
                torch.manual_seed(503)
                actual = DialogueMMMixer(MixerConfig(dataset, **settings))
                torch.manual_seed(503)
                expected = reference.DialogueMMMixer(reference.MixerConfig(dataset, **settings))
                self.assertEqual(actual.state_dict().keys(), expected.state_dict().keys())
                for key, value in actual.state_dict().items():
                    torch.testing.assert_close(value, expected.state_dict()[key], rtol=0, atol=0)
                batch = make_batch(actual.config)
                for training in (False, True):
                    with self.subTest(dataset=dataset, context=context, training=training):
                        actual.train(training)
                        expected.train(training)
                        torch.manual_seed(113)
                        actual_output = actual(batch)
                        actual_rng = torch.get_rng_state().clone()
                        torch.manual_seed(113)
                        expected_output = expected(batch)
                        self.assertTrue(torch.equal(actual_rng, torch.get_rng_state()))
                        self.assertEqual(actual_output.keys(), expected_output.keys())
                        for key in expected_output:
                            torch.testing.assert_close(actual_output[key], expected_output[key],
                                                       rtol=0, atol=0, msg=lambda msg, k=key: f"{k}: {msg}")

    def test_cli_maps_each_modality_selection_and_rejects_invalid_values(self):
        import dialogue_mixer.train as train
        argv = ["train.py", "train", "--dataset", "meld", "--pickle", "/unused.pkl",
                "--output", "/unused"]
        for selected in ("tav", *REMOVALS):
            with self.subTest(enabled=selected):
                with patch.object(sys, "argv", argv + ["--temporal-modalities", selected]), \
                        patch.object(train, "run_training") as run:
                    train.main()
                args, config = run.call_args.args
                self.assertEqual(args.temporal_modalities, selected)
                self.assertEqual(config.temporal_modalities, selected)
                self.assertTrue(config.temporal_axis)
        with patch.object(sys, "argv", argv), patch.object(train, "run_training") as run:
            train.main()
        self.assertEqual(run.call_args.args[1].temporal_modalities, "tav")
        for invalid in ("", "t", "va", "TAV", "invalid"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    make_config(temporal_modalities=invalid)
                with patch.object(sys, "argv", argv + ["--temporal-modalities", invalid]), \
                        redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    train.main()
                self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
