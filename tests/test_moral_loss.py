import unittest
from types import SimpleNamespace

import torch
from torch import nn
from ultralytics.nn.modules.head import Detect
from ultralytics.utils.loss import v8DetectionLoss

from src.moral.loss import MoralV8DetectionLoss, validate_supported_model


class TinyDetectModel(nn.Module):
    def __init__(self, *, end2end=False):
        super().__init__()
        head = Detect(nc=2, reg_max=4, end2end=end2end, ch=(8,))
        head.stride = torch.tensor([8.0])
        self.model = nn.ModuleList([head])
        self.args = SimpleNamespace(box=1.0, cls=1.0, dfl=1.0)


def make_predictions(batch_size=1, seed=29):
    generator = torch.Generator().manual_seed(seed)
    # A 4x4 feature map at stride 8 yields 16 anchors over a 32x32 synthetic image.
    feats = torch.randn((batch_size, 8, 4, 4), generator=generator)
    boxes = torch.randn((batch_size, 16, 16), generator=generator, requires_grad=True)
    scores = torch.randn((batch_size, 2, 16), generator=generator, requires_grad=True)
    return {"boxes": boxes, "scores": scores, "feats": [feats]}


def make_batch(batch_size=1, *, empty=False, weights=None):
    if empty:
        batch_idx = torch.zeros((0,), dtype=torch.float32)
        cls = torch.zeros((0, 1), dtype=torch.float32)
        bboxes = torch.zeros((0, 4), dtype=torch.float32)
    elif batch_size == 1:
        batch_idx = torch.tensor([0.0])
        cls = torch.tensor([[0.0]])
        bboxes = torch.tensor([[0.5, 0.5, 0.65, 0.65]])
    else:
        batch_idx = torch.tensor([0.0, 1.0])
        cls = torch.tensor([[0.0], [1.0]])
        bboxes = torch.tensor([[0.35, 0.5, 0.45, 0.60], [0.65, 0.5, 0.45, 0.60]])
    batch = {"batch_idx": batch_idx, "cls": cls, "bboxes": bboxes}
    if weights is not None:
        batch["pseudo_weight"] = torch.tensor(weights, dtype=torch.float32)
    return batch


def evaluate(criterion, weights=None, batch=None, batch_size=1):
    predictions = make_predictions(batch_size=batch_size)
    batch = batch or make_batch(batch_size, weights=weights)
    total, components = criterion(predictions, batch)
    scalar = total.sum()
    scalar.backward()
    return total.detach(), components, predictions["boxes"].grad, predictions["scores"].grad


class MoralLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = TinyDetectModel()

    def test_unit_weights_match_stock_loss_and_gradients(self):
        batch = make_batch(weights=[1.0])
        stock = evaluate(v8DetectionLoss(self.model), batch=batch)
        moral = evaluate(MoralV8DetectionLoss(self.model), batch=batch)
        torch.testing.assert_close(moral[0], stock[0], rtol=1e-6, atol=1e-6)
        for key in stock[1]:
            torch.testing.assert_close(moral[1][key], stock[1][key], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(moral[2], stock[2], rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(moral[3], stock[3], rtol=1e-6, atol=1e-6)

    def test_reduced_weight_scales_positive_terms_but_not_background_bce(self):
        criterion = MoralV8DetectionLoss(self.model)
        batch_full = make_batch(weights=[1.0])
        batch_low = make_batch(weights=[0.25])
        pred_full = make_predictions()
        pred_low = make_predictions()
        assignment, components_full, _ = criterion.get_assigned_targets_and_loss(pred_full, batch_full)
        assignment_low, components_low, _ = criterion.get_assigned_targets_and_loss(pred_low, batch_low)
        fg = assignment[0][0]
        self.assertTrue(fg.any().item())
        self.assertTrue(torch.equal(assignment[0], assignment_low[0]))
        torch.testing.assert_close(components_low[0], components_full[0] * 0.25, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(components_low[2], components_full[2] * 0.25, rtol=1e-5, atol=1e-7)

        (criterion(pred_full, batch_full)[0].sum()).backward()
        (criterion(pred_low, batch_low)[0].sum()).backward()
        torch.testing.assert_close(
            pred_low["scores"].grad[0, 1, :], pred_full["scores"].grad[0, 1, :],
            rtol=1e-6, atol=1e-7,
        )
        # The assigned class-0 positive component changes; it is not the whole BCE
        # because its negative component remains at the standard weight.
        self.assertFalse(torch.allclose(pred_low["scores"].grad[0, 0, fg], pred_full["scores"].grad[0, 0, fg]))
        self.assertTrue(torch.isfinite(pred_low["boxes"].grad).all())
        self.assertTrue(torch.isfinite(pred_low["scores"].grad).all())

    def test_classification_weights_only_positive_bce_component(self):
        criterion = MoralV8DetectionLoss(self.model)
        target = torch.tensor([[[0.6, 0.0, 0.0], [0.0, 0.0, 0.0]]])
        logits_full = torch.tensor([[[0.7, -0.3, 1.1], [-0.2, 0.4, 0.8]]], requires_grad=True)
        logits_low = logits_full.detach().clone().requires_grad_(True)
        target_sum = torch.tensor(1.0)
        full = criterion._classification_loss(logits_full, target, torch.ones((1, 2)), target_sum)
        low = criterion._classification_loss(logits_low, target, torch.tensor([[0.25, 1.0]]), target_sum)
        full.backward()
        low.backward()
        q, z = target[0, 0, 0], logits_full.detach()[0, 0, 0]
        negative_gradient = (1 - q) * torch.sigmoid(z)
        positive_gradient = -q * torch.sigmoid(-z)
        expected_full = negative_gradient + positive_gradient
        expected_low = negative_gradient + 0.25 * positive_gradient
        torch.testing.assert_close(logits_full.grad[0, 0, 0], expected_full)
        torch.testing.assert_close(logits_low.grad[0, 0, 0], expected_low)
        torch.testing.assert_close(logits_low.grad[0, 0, 1:], logits_full.grad[0, 0, 1:])
        torch.testing.assert_close(logits_low.grad[0, 1], logits_full.grad[0, 1])

    def test_multiple_images_use_each_images_local_gt_index(self):
        criterion = MoralV8DetectionLoss(self.model)
        batch = make_batch(batch_size=2, weights=[0.25, 0.75])
        predictions = make_predictions(batch_size=2)
        assignments, components, _ = criterion.get_assigned_targets_and_loss(predictions, batch)
        fg_mask, target_gt_idx = assignments[:2]
        self.assertEqual(fg_mask.shape[0], 2)
        self.assertTrue(fg_mask[0].any().item())
        self.assertTrue(fg_mask[1].any().item())
        self.assertTrue((target_gt_idx[0, fg_mask[0]] == 0).all().item())
        self.assertTrue((target_gt_idx[1, fg_mask[1]] == 0).all().item())
        total, _ = criterion(predictions, batch)
        total.sum().backward()
        self.assertTrue(torch.isfinite(components).all())
        self.assertTrue(torch.isfinite(predictions["boxes"].grad).all())
        self.assertTrue(torch.isfinite(predictions["scores"].grad).all())

    def test_empty_batch_is_finite_and_keeps_background_cls_loss(self):
        criterion = MoralV8DetectionLoss(self.model)
        predictions = make_predictions()
        batch = make_batch(empty=True, weights=[])
        total, items = criterion(predictions, batch)
        self.assertTrue(torch.isfinite(total).all())
        self.assertEqual(items["box_loss"].item(), 0.0)
        self.assertEqual(items["dfl_loss"].item(), 0.0)
        self.assertGreater(items["cls_loss"].item(), 0.0)
        total.sum().backward()
        self.assertTrue(torch.isfinite(predictions["boxes"].grad).all())
        self.assertTrue(torch.isfinite(predictions["scores"].grad).all())
        self.assertGreater(predictions["scores"].grad.abs().sum().item(), 0.0)

    def test_invalid_weight_lengths_and_zero_are_rejected(self):
        criterion = MoralV8DetectionLoss(self.model)
        predictions = make_predictions()
        for bad_weights in ([0.0], [1.01], [float("nan")], [0.2, 0.3]):
            with self.subTest(weights=bad_weights), self.assertRaises(ValueError):
                criterion(predictions, make_batch(weights=bad_weights))

    def test_incompatible_end_to_end_head_is_rejected(self):
        with self.assertRaises(TypeError):
            validate_supported_model(TinyDetectModel(end2end=True))

        class NonDetect(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = nn.ModuleList([nn.Conv2d(1, 1, 1)])
        with self.assertRaises(TypeError):
            validate_supported_model(NonDetect())


if __name__ == "__main__":
    unittest.main()
