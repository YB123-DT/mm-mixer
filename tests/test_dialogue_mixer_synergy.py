"""Behavioral checks for relay capacity, time propagation and private tracks."""
from dataclasses import replace
import copy
import unittest

import torch
import torch.nn.functional as F

from dialogue_mixer.model import MixerConfig, DialogueMMMixer, build_model
from dialogue_mixer.synergy import SynergyDialogueMMMixer, SynergyTemporalMixing


def config(dataset="meld", mode="none", **extra):
    options = dict(dim=8, heads=2, layers=2, ffn_ratio=2, dropout=.4,
                   attention_dropout=.1, modality_dropout=.1, causal=True,
                   auxiliary_context="projection", temporal_upgrade=True,
                   dynamic_modality=False, modality_mixing="static", fusion_mode="concat",
                   classifier_head="linear", auxiliary_entropy=False, auxiliary_supervision=False,
                   router_entropy="none", fusion_entropy="none", synergy_mode=mode)
    options.update(extra)
    return MixerConfig(dataset, **options)


def batch(cfg):
    valid = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]], dtype=torch.bool)
    result = {m: torch.randn(2, 5, width) * valid[..., None] for m, width in cfg.input_dims.items()}
    result.update(umask=valid, qmask=F.one_hot(torch.tensor([[0, 1, 0, 2 if cfg.speakers > 2 else 1, 0],
                                                         [0, 1, 0, 0, 0]]), cfg.speakers).float(),
                  labels=torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, -100, -100]]))
    result["v"][0, 1] = 0
    return result


class SynergyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(142)

    def test_factory_and_parameter_counts(self):
        for dataset in ("iemocap", "meld"):
            cfg = config(dataset)
            torch.manual_seed(31); base = build_model(cfg)
            n = sum(p.numel() for p in base.parameters())
            for mode in ("relay_no_l", "relay_l", "private_l"):
                actual = build_model(replace(cfg, synergy_mode=mode))
                self.assertIsInstance(actual, SynergyDialogueMMMixer)
                added = 14 + cfg.dim * cfg.classes + (4 * cfg.heads if mode != "relay_no_l" else 0)
                self.assertEqual(sum(p.numel() for p in actual.parameters()) - n, added)
                self.assertEqual(actual.classifier.weight.shape, (cfg.classes, 4 * cfg.dim))
                self.assertEqual(sum("s_raw_decay" in name for name, _ in actual.named_parameters()), 0 if mode == "relay_no_l" else 2)

    def test_relay_initializes_exactly_with_original_rng_and_logits(self):
        for dataset in ("iemocap", "meld"):
            cfg = config(dataset); inputs = batch(cfg)
            for mode in ("relay_no_l", "relay_l"):
                torch.manual_seed(31); original = DialogueMMMixer(cfg); expected_rng = torch.get_rng_state()
                torch.manual_seed(31); actual = build_model(replace(cfg, synergy_mode=mode))
                self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                for name, value in original.state_dict().items():
                    counterpart = actual.state_dict()[name]
                    if name == "classifier.weight": counterpart = counterpart[:, :3 * cfg.dim]
                    self.assertTrue(torch.equal(value, counterpart), name)
                for training in (False, True):
                    original.train(training); actual.train(training)
                    torch.manual_seed(52); expected = original(inputs); expected_rng = torch.get_rng_state()
                    torch.manual_seed(52); result = actual(inputs)
                    self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
                    self.assertTrue(torch.equal(expected["logits"], result["logits"]), (dataset, mode, training))
                    self.assertTrue(torch.equal(expected["hidden"], result["hidden"][:, :, :3]))
                    self.assertGreater(result["hidden"][:, :, 3].abs().sum().item(), 0)

    def test_counters_and_synergy_noise_vary_without_advancing_default_rng(self):
        cfg = config(mode="relay_l")
        model = build_model(cfg).train(); temporal = model.blocks[0].temporal
        x = torch.randn(2, 5, cfg.dim); available = torch.ones(2, 5, dtype=torch.bool); speakers = batch(cfg)["qmask"]
        before = torch.get_rng_state()
        with temporal.isolated_synergy_rng(x): first = temporal.synergy_forward(x, available, speakers)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with temporal.isolated_synergy_rng(x): second = temporal.synergy_forward(x, available, speakers)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertFalse(torch.equal(first, second))
        self.assertEqual(temporal.synergy_rng_counter.item(), 2)
        model.eval()
        state_before = {k: v.clone() for k, v in model.state_dict().items()}; inputs = batch(cfg); rng = torch.get_rng_state()
        model(inputs)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for k, v in state_before.items(): self.assertTrue(torch.equal(v, model.state_dict()[k]), k)

    def test_initial_shared_backward_matches_original(self):
        cfg = config(); inputs = batch(cfg)
        for mode in ("relay_no_l", "relay_l"):
            torch.manual_seed(31); original = DialogueMMMixer(cfg).train()
            torch.manual_seed(31); actual = build_model(replace(cfg, synergy_mode=mode)).train()
            torch.manual_seed(91); ref = original(inputs)
            torch.manual_seed(91); out = actual(inputs)
            valid = inputs["umask"]
            F.cross_entropy(ref["logits"][valid], inputs["labels"][valid]).backward()
            F.cross_entropy(out["logits"][valid], inputs["labels"][valid]).backward()
            actual_parameters = dict(actual.named_parameters())
            for name, parameter in original.named_parameters():
                other = actual_parameters[name].grad
                if name == "classifier.weight": other = other[:, :3 * cfg.dim]
                torch.testing.assert_close(parameter.grad, other, rtol=1e-6, atol=1e-7, msg=name)

    def test_checkpoint_counters_reproduce_next_training_pass(self):
        cfg = config(mode="relay_l"); inputs = batch(cfg); first = build_model(cfg).train()
        first(inputs); saved = copy.deepcopy(first.state_dict()); rng = torch.get_rng_state()
        second = build_model(cfg).train(); second.load_state_dict(saved, strict=True)
        torch.set_rng_state(rng); a = first(inputs)
        torch.set_rng_state(rng); b = second(inputs)
        self.assertTrue(torch.equal(a["logits"], b["logits"]))
        self.assertTrue(torch.equal(a["hidden"], b["hidden"]))

    def test_shapes_missing_and_source_inputs_not_mutated(self):
        for mode in ("relay_no_l", "relay_l", "private_l"):
            cfg = config(mode=mode); model = build_model(cfg).eval(); inputs = batch(cfg)
            before = {k: v.clone() for k, v in inputs.items()}; out = model(inputs)
            self.assertEqual(out["hidden"].shape, (2, 5, 4, cfg.dim))
            self.assertEqual(out["routes"].shape, (2, 2, 5, 4, 4))
            self.assertEqual(out["physical_available"].shape, (2, 5, 3))
            self.assertEqual(out["dropped_available"].shape, (2, 5, 3))
            self.assertTrue(torch.equal(out["available"][..., 3], out["dropped_available"].any(-1)))
            self.assertTrue(torch.equal(out["hidden"][~out["available"]], torch.zeros_like(out["hidden"][~out["available"]])))
            for k, v in before.items(): self.assertTrue(torch.equal(v, inputs[k]), k)
            for m in cfg.input_dims: inputs[m].zero_()
            empty = model(inputs)
            self.assertTrue(torch.equal(empty["hidden"], torch.zeros_like(empty["hidden"])))
            self.assertTrue(torch.equal(empty["routes"], torch.zeros_like(empty["routes"])))
            empty["logits"].sum().backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_causal_future_perturbation_after_opening_readout_and_feedback(self):
        for mode in ("relay_no_l", "relay_l", "private_l"):
            cfg = config(mode=mode); model = build_model(cfg).eval(); inputs = batch(cfg)
            with torch.no_grad():
                model.classifier.weight[:, 3 * cfg.dim:].normal_()
                for block in model.blocks: block.modality.s_to_tav.normal_()
            old = model(inputs); changed = {k: v.clone() for k, v in inputs.items()}
            for m in cfg.input_dims: changed[m][:, 3:] = torch.randn_like(changed[m][:, 3:]) * 30
            actual = model(changed)
            torch.testing.assert_close(actual["logits"][:, :3], old["logits"][:, :3], rtol=0, atol=0)

    def test_only_temporal_synergy_reads_other_time_positions_directly(self):
        cfg = config(dropout=0., attention_dropout=0., modality_dropout=0.)
        value = torch.randn(2, 5, 4, cfg.dim); available = torch.ones(2, 5, 4, dtype=torch.bool); speakers = batch(cfg)["qmask"]
        changed = value.clone(); changed[:, 0, 3] = torch.randn_like(changed[:, 0, 3]) * 10
        for mode in ("relay_no_l", "relay_l"):
            model = build_model(replace(cfg, synergy_mode=mode)).eval(); layer = model.blocks[0].temporal
            old = layer(value, available, speakers); new = layer(changed, available, speakers)
            if mode == "relay_no_l": self.assertTrue(torch.equal(old[:, 1:, 3], new[:, 1:, 3]))
            else: self.assertGreater((old[:, 1:, 3] - new[:, 1:, 3]).abs().sum().item(), 0)
            self.assertTrue(torch.equal(old[:, :, :3], new[:, :, :3]))

    def test_private_tav_tracks_do_not_read_other_modalities(self):
        cfg = config(mode="private_l", dropout=0., attention_dropout=0., modality_dropout=0.)
        model = build_model(cfg).eval(); inputs = batch(cfg)
        model.classifier.weight.data[:, 3 * cfg.dim:].normal_()
        for b in model.blocks: b.modality.s_to_tav.data.fill_(10.)
        old = model(inputs); changed = {k: v.clone() for k, v in inputs.items()}; changed["a"] *= -9
        out = model(changed)
        torch.testing.assert_close(old["hidden"][:, :, 0], out["hidden"][:, :, 0], rtol=0, atol=0)
        self.assertGreater((old["hidden"][:, :, 3] - out["hidden"][:, :, 3]).abs().sum().item(), 0)
        routes = out["routes"]
        for left, right in ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (0, 3), (1, 3), (2, 3)):
            self.assertTrue(torch.equal(routes[..., left, right], torch.zeros_like(routes[..., left, right])))

    def test_readout_and_feedback_receive_gradients_then_synergy_path_learns(self):
        cfg = config(mode="relay_l", dropout=0., attention_dropout=0., modality_dropout=0.)
        model = build_model(cfg).train(); inputs = batch(cfg); opt = torch.optim.AdamW(model.parameters(), lr=.01)
        valid = inputs["umask"]
        for step in range(2):
            opt.zero_grad(); out = model(inputs)
            loss = F.cross_entropy(out["logits"][valid], inputs["labels"][valid]); loss.backward()
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
            self.assertGreater(model.classifier.weight.grad[:, 3 * cfg.dim:].abs().sum().item(), 0)
            self.assertGreater(model.blocks[1].modality.s_to_tav.grad.abs().sum().item(), 0)
            if step == 1:
                self.assertGreater(model.blocks[0].modality.tav_to_s.grad.abs().sum().item(), 0)
                self.assertGreater(model.blocks[1].temporal.s_raw_decay.grad.abs().sum().item(), 0)
            opt.step()
        self.assertGreater(model.classifier.weight[:, 3 * cfg.dim:].abs().sum().item(), 0)

    def test_private_mode_has_no_hidden_source_gradient_into_text(self):
        cfg = config(mode="private_l", dropout=0., attention_dropout=0., modality_dropout=0.)
        model = build_model(cfg).eval(); inputs = batch(cfg); inputs["a"].requires_grad_()
        model(inputs)["hidden"][:, :, 0].square().sum().backward()
        self.assertTrue(torch.equal(inputs["a"].grad, torch.zeros_like(inputs["a"].grad)))

if __name__ == "__main__": unittest.main()
