from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from dialogue_mixer.loss import balanced_class_weights, dialogue_loss


def fixture():
    main = torch.tensor([[[2., 0., -1.], [0., 1., 2.], [1., 0., 0.]],
                         [[0., 2., 1.], [0., 0., 0.], [0., 0., 0.]]], requires_grad=True)
    aux = torch.tensor([[[[2., 0., 1.], [0., 1., 2.], [-1., 2., 0.]],
                         [[1., 0., 2.], [0., 1., 1.], [2., 0., 1.]],
                         [[0., 1., 2.], [1., 2., 0.], [0., 2., 1.]]],
                        [[[1., 2., 0.], [2., 1., 0.], [1., 0., 2.]],
                         [[0., 0., 0.]] * 3,
                         [[0., 0., 0.]] * 3]], requires_grad=True)
    valid = torch.tensor([[True, True, True], [True, False, False]])
    physical = torch.tensor([[[True, True, False], [True, False, False],
                              [False, False, False]], [[True, True, True],
                              [False, False, False], [False, False, False]]])
    dropped = physical.clone()
    dropped[0, 0, 1] = False
    return {"logits": main, "aux_logits": aux, "umask": valid,
            "physical_available": physical, "available": dropped}, torch.tensor([[0, 2, 1], [1, -100, -100]])


class DialogueMixerLossTest(unittest.TestCase):
    def test_weighted_formula_and_shared_denominator(self):
        out, labels = fixture()
        weights = torch.tensor([0.5, 2., 3.])
        result = dialogue_loss(out, labels, auxiliary_weight=0.7, class_weights=weights)
        valid = out["umask"]
        y = labels[valid]
        main_ce = F.cross_entropy(out["logits"][valid], y, reduction="none")
        expected_main = (main_ce * weights[y]).sum() / weights[y].sum()
        aux_numerator = torch.tensor(0.)
        for b, t in valid.nonzero().tolist():
            present = out["physical_available"][b, t]
            if present.any():
                target = labels[b, t].expand(int(present.sum()))
                aux_numerator += F.cross_entropy(out["aux_logits"][b, t, present],
                                                 target, reduction="sum") * weights[labels[b, t]] / present.sum()
        expected_aux = aux_numerator / weights[y].sum()
        torch.testing.assert_close(result["main"], expected_main)
        torch.testing.assert_close(result["auxiliary"], expected_aux)
        torch.testing.assert_close(result["loss"], expected_main + 0.7 * expected_aux)

    def test_unweighted_formula_and_physical_drop_supervision(self):
        out, labels = fixture()
        result = dialogue_loss(out, labels)
        result["loss"].backward()
        # This physically observed audio branch was removed from main fusion.
        self.assertFalse(out["available"][0, 0, 1])
        self.assertGreater(out["aux_logits"].grad[0, 0, 1].abs().sum().item(), 0)
        self.assertEqual(out["aux_logits"].grad[0, 0, 2].abs().sum().item(), 0)
        self.assertEqual(out["aux_logits"].grad[0, 2].abs().sum().item(), 0)
        self.assertEqual(out["logits"].grad[~out["umask"]].abs().sum().item(), 0)
        count = int(out["umask"].sum())
        aux_reference = []
        for b, t in out["umask"].nonzero().tolist():
            present = out["physical_available"][b, t]
            if present.any():
                y = labels[b, t].expand(int(present.sum()))
                aux_reference.append(F.cross_entropy(out["aux_logits"][b, t, present], y))
        torch.testing.assert_close(result["auxiliary"], sum(aux_reference) / count)

    def test_main_dropout_mask_does_not_control_auxiliary_loss(self):
        out, labels = fixture()
        before = dialogue_loss(out, labels)["auxiliary"]
        out["available"].zero_()
        torch.testing.assert_close(dialogue_loss(out, labels)["auxiliary"], before)

    def test_all_physical_missing_and_padding_logits_are_skipped(self):
        out, labels = fixture()
        out["physical_available"].zero_()
        out["aux_logits"] = torch.full_like(out["aux_logits"], float("nan"), requires_grad=True)
        result = dialogue_loss(out, labels, class_weights=[0.5, 2., 3.])
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertEqual(result["auxiliary"].item(), 0)
        result["loss"].backward()
        self.assertTrue(torch.equal(out["aux_logits"].grad, torch.zeros_like(out["aux_logits"])))

    def test_balanced_weights_are_training_count_formula(self):
        weights = balanced_class_weights([0, 0, 0, 1, 1, 2], 3)
        self.assertEqual(weights.dtype, torch.float32)
        torch.testing.assert_close(weights, torch.tensor([2/3, 1., 2.]))
        # Helpers take only the supplied training labels: adding a different
        # training example changes its class weight without external data use.
        other = balanced_class_weights([0, 0, 0, 1, 1, 2, 2], 3)
        self.assertNotEqual(weights[2].item(), other[2].item())

    def test_invalid_training_labels_and_missing_classes_are_rejected(self):
        for labels in ([], [0., 1.], [-1, 0], [0, 3], [0, 0], [[0, 1]]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                balanced_class_weights(labels, 3)
        for c in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                balanced_class_weights([0, 1], c)

    def test_invalid_weight_vectors_are_rejected(self):
        out, labels = fixture()
        for weights in ([1., 1.], [1., 0., 1.], [1., -1., 1.],
                        [1., float("nan"), 1.], [1., float("inf"), 1.], [[1., 1., 1.]]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                dialogue_loss(out, labels, class_weights=weights)


if __name__ == "__main__":
    unittest.main()
