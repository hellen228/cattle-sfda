"""MORAL-weighted YOLOv8 detection loss for Ultralytics 8.4.163."""

from __future__ import annotations

import importlib.metadata
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ultralytics.nn.modules.head import Detect
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors

EXPECTED_ULTRALYTICS_VERSION = "8.4.163"


def validate_supported_model(model: nn.Module) -> Detect:
    """Reject heads whose assignment/output contract is not YOLOv8 Detect+DFL."""
    version = importlib.metadata.version("ultralytics")
    if version != EXPECTED_ULTRALYTICS_VERSION:
        raise RuntimeError(
            f"MORAL v0 requiere ultralytics=={EXPECTED_ULTRALYTICS_VERSION}; encontrado {version}."
        )
    modules = getattr(model, "model", None)
    if modules is None or len(modules) == 0:
        raise TypeError("Modelo incompatible: se esperaba una secuencia YOLO con cabeza Detect final.")
    head = modules[-1]
    if not isinstance(head, Detect):
        raise TypeError(f"MORAL v0 solo admite ultralytics.nn.modules.head.Detect; recibió {type(head).__name__}.")
    if getattr(head, "one2one_cv2", None) is not None:
        raise TypeError("MORAL v0 no admite cabezas end-to-end (E2ELoss/one2one).")
    if int(getattr(head, "reg_max", 0)) <= 1:
        raise TypeError("MORAL v0 requiere la rama DFL de una cabeza YOLOv8 estándar (reg_max > 1).")
    if int(getattr(head, "nc", 0)) <= 0 or not hasattr(head, "stride"):
        raise TypeError("La cabeza Detect no expone nc/stride compatibles.")
    return head


class MoralV8DetectionLoss(v8DetectionLoss):
    """Instance-weighted copy of the 8.4.163 v8DetectionLoss core.

    Positive BCE, CIoU and DFL terms are scaled by the assigned GT's weight;
    BCE terms at background anchors retain weight one. The stock unweighted
    ``target_scores_sum`` normalizer and batch-size multiplier are preserved.
    """

    def __init__(self, model: nn.Module, tal_topk: int = 10, tal_topk2: int | None = None):
        validate_supported_model(model)
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        if self.class_weights is not None and not torch.allclose(self.class_weights, torch.ones_like(self.class_weights)):
            raise ValueError("MORAL v0 no implementa balance de clases; desactive cls_pw/class_weights.")

    def _classification_loss(
        self,
        pred_scores: torch.Tensor,
        target_scores: torch.Tensor,
        anchor_weights: torch.Tensor,
        target_scores_sum: torch.Tensor,
    ) -> torch.Tensor:
        """Weight only target-positive BCE terms; preserve every negative term."""
        target_scores = target_scores.to(pred_scores.dtype)
        # Retain the exact stock operation for the unit-weight equivalence case.
        # This avoids small float32 differences from the algebraically equivalent
        # softplus decomposition below.
        if torch.all(anchor_weights == 1):
            bce_loss = self.bce(pred_scores, target_scores)
            if self.class_weights is not None:
                bce_loss *= self.class_weights
            return bce_loss.sum() / target_scores_sum
        # BCE(z, q) = q*softplus(-z) + (1-q)*softplus(z). MORAL scales only
        # q*softplus(-z); all background and non-target negative contributions
        # remain exactly at their stock weight.
        positive = F.softplus(-pred_scores) * target_scores
        negative = F.softplus(pred_scores) * (1.0 - target_scores)
        if self.class_weights is not None:
            positive *= self.class_weights
            negative *= self.class_weights
        weighted_positive = positive * anchor_weights.unsqueeze(-1)
        return (negative + weighted_positive).sum() / target_scores_sum

    def get_assigned_targets_and_loss(self, preds: dict[str, torch.Tensor], batch: dict[str, Any]) -> tuple:
        """Compute stock assignment/losses plus strictly-positive instance weights."""
        loss = torch.zeros(3, device=self.device)
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        if pred_scores.shape[-1] != self.nc:
            raise TypeError(f"Predicción con {pred_scores.shape[-1]} clases; el head declara nc={self.nc}.")
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        batch_idx = batch["batch_idx"].view(-1, 1)
        classes = batch["cls"].view(-1, 1)
        boxes = batch["bboxes"]
        if len(batch_idx) != len(classes) or len(classes) != len(boxes):
            raise ValueError("batch_idx, cls y bboxes deben tener el mismo número de instancias.")
        instance_weights = batch.get("pseudo_weight")
        if instance_weights is None:
            instance_weights = torch.ones(len(boxes), device=self.device, dtype=torch.float32)
        else:
            instance_weights = torch.as_tensor(instance_weights, device=self.device, dtype=torch.float32).view(-1)
        if len(instance_weights) != len(boxes):
            raise ValueError("pseudo_weight no está alineado con las instancias del batch.")
        if not torch.isfinite(instance_weights).all() or (instance_weights <= 0).any() or (instance_weights > 1).any():
            raise ValueError("MORAL v0 exige pesos finitos estrictamente positivos en (0, 1].")

        # Layout consumed by the inherited stock preprocessor: [batch, cls, xywh, weight].
        targets = torch.cat(
            (batch_idx, classes, boxes, instance_weights.to(dtype=boxes.dtype).view(-1, 1)), dim=1
        )
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes, gt_weights = targets.split((1, 4, 1), 2)
        gt_weights = gt_weights.squeeze(-1)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        # Keep Ultralytics' quality normalizer unweighted and clamped exactly as stock.
        target_scores_sum = target_scores.sum().clamp_(min=1)
        anchor_weights = torch.ones_like(fg_mask, dtype=target_scores.dtype)
        if fg_mask.any():
            local_gt_weights = gt_weights.gather(1, target_gt_idx.long())
            anchor_weights = torch.where(fg_mask, local_gt_weights.to(anchor_weights.dtype), anchor_weights)

        # Weight only positive BCE components; no negative-prediction term is changed.
        loss[1] = self._classification_loss(pred_scores, target_scores, anchor_weights, target_scores_sum)

        weighted_target_scores = target_scores * anchor_weights.unsqueeze(-1)
        loss[0], loss[2] = self.bbox_loss(
            pred_distri,
            pred_bboxes,
            anchor_points,
            target_bboxes / stride_tensor,
            weighted_target_scores,
            target_scores_sum,
            fg_mask,
            imgsz,
            stride_tensor,
        )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )
