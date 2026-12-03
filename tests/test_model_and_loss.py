"""Automated tests for custom CNN forward pass, gradient flow, loss math, and decoding."""

from __future__ import annotations

import torch

from src.model import RoboticArmDetector, decode_predictions
from src.train import CustomDetectionLoss, compute_detection_metrics


def test_custom_cnn_forward_and_backward_gradients() -> None:
    model = RoboticArmDetector(in_channels=3, base_channels=16, num_classes=3, dropout=0.0)
    x = torch.randn(2, 3, 320, 320)
    preds = model(x)

    assert len(preds) == 2
    assert preds[0].shape == (2, 20, 20, 8)  # 5 + 3 classes
    assert preds[1].shape == (2, 10, 10, 8)

    targets = [
        {
            "boxes_cxcywh_norm": torch.tensor([[0.5, 0.5, 0.6, 0.6], [0.25, 0.25, 0.15, 0.15]], dtype=torch.float32),
            "labels": torch.tensor([0, 1], dtype=torch.long),
            "boxes_xywh": torch.tensor([[64.0, 64.0, 192.0, 192.0], [56.0, 56.0, 48.0, 48.0]], dtype=torch.float32),
        },
        {
            "boxes_cxcywh_norm": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.long),
            "boxes_xywh": torch.zeros((0, 4), dtype=torch.float32),
        },
    ]

    criterion = CustomDetectionLoss()
    loss, parts = criterion(preds, targets)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    assert parts["num_pos"] == 2

    loss.backward()
    grads_nonzero = any(
        p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.parameters()
    )
    assert grads_nonzero is True


def test_decode_predictions_and_metrics_perfect_match() -> None:
    model = RoboticArmDetector(in_channels=3, base_channels=16, num_classes=3, dropout=0.0)
    x = torch.randn(1, 3, 320, 320)
    preds = model(x)
    decoded = decode_predictions(preds, image_size=(320, 320), conf_threshold=0.01)
    assert len(decoded) == 1
    assert decoded[0]["boxes_xyxy"].ndim == 2

    perfect_preds = [
        {
            "boxes_xyxy": torch.tensor([[20.0, 20.0, 120.0, 120.0]]),
            "scores": torch.tensor([0.95]),
            "labels": torch.tensor([0]),
        }
    ]
    perfect_targets = [
        {
            "boxes_xywh": torch.tensor([[20.0, 20.0, 100.0, 100.0]]),
            "labels": torch.tensor([0]),
        }
    ]
    metrics = compute_detection_metrics(perfect_preds, perfect_targets, num_classes=3, iou_threshold=0.5)
    assert metrics["mAP50"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["mean_iou"] == 1.0
