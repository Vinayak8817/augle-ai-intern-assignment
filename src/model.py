"""Phase 2: Custom multi-scale CNN object detector built completely from scratch (no pretrained backbones)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms


class ConvBNAct(nn.Module):
    """Custom Conv2d -> BatchNorm2d -> SiLU building block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class SqueezeExcite(nn.Module):
    """Lightweight channel attention block to emphasize robotic arm geometry features."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class CustomResidualBlock(nn.Module):
    """Residual block with two 3x3 convolutions, Squeeze-Excite attention, and identity skip connection."""

    def __init__(self, channels: int, use_se: bool = True) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, kernel_size=3, stride=1)
        self.conv2 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.se = SqueezeExcite(channels) if use_se else nn.Identity()
        self.out_act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.conv1(x)
        out = self.se(self.conv2(out))
        return self.out_act(out + residual)


class DetectionHead(nn.Module):
    """Decoupled anchor-free grid detection head predicting [tx, ty, tw, th, obj] and class logits."""

    def __init__(self, in_channels: int, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.stem = ConvBNAct(in_channels, in_channels, kernel_size=3, stride=1)
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

        self.box_obj_branch = nn.Sequential(
            ConvBNAct(in_channels, in_channels, kernel_size=3, stride=1),
            nn.Conv2d(in_channels, 5, kernel_size=1),
        )
        self.cls_branch = nn.Sequential(
            ConvBNAct(in_channels, in_channels, kernel_size=3, stride=1),
            nn.Conv2d(in_channels, num_classes, kernel_size=1),
        )

        # Initialize objectness bias slightly negative so early predictions don't flood background
        nn.init.constant_(self.box_obj_branch[-1].bias[4], -2.0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        """Return tensor of shape (B, 5 + num_classes, H, W)."""
        x = self.drop(self.stem(feat))
        box_obj = self.box_obj_branch(x)
        cls_logits = self.cls_branch(x)
        return torch.cat([box_obj, cls_logits], dim=1)


class RoboticArmDetector(nn.Module):
    """Custom 2-scale FPN Convolutional Object Detector built entirely from scratch.

    Architecture (for 320x320 input):
      - Stem: 3 -> C (160x160, stride 2)
      - Stage 1: C -> 2C (80x80, stride 4) + 2 Residual blocks
      - Stage 2: 2C -> 4C (40x40, stride 8) + 2 Residual blocks
      - Stage 3: 4C -> 6C (20x20, stride 16) + 3 Residual blocks  -> FPN P3 (20x20 grid)
      - Stage 4: 6C -> 8C (10x10, stride 32) + 2 Residual blocks  -> FPN P4 (10x10 grid)
      - Top-down fusion: Upsample(P4) + Lateral(Stage3) -> P3_fused
      - Decoupled Detection Heads at P3 (20x20, fine objects) and P4 (10x10, large arms)
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        num_classes: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.num_classes = num_classes

        c1 = base_channels          # 32
        c2 = base_channels * 2      # 64
        c3 = base_channels * 4      # 128
        c4 = base_channels * 6      # 192
        c5 = base_channels * 8      # 256
        fpn_c = base_channels * 4   # 128

        # Custom scratch backbone
        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c1, kernel_size=3, stride=2),
            ConvBNAct(c1, c1, kernel_size=3, stride=1),
        )
        self.stage1 = nn.Sequential(
            ConvBNAct(c1, c2, kernel_size=3, stride=2),
            CustomResidualBlock(c2),
            CustomResidualBlock(c2),
        )
        self.stage2 = nn.Sequential(
            ConvBNAct(c2, c3, kernel_size=3, stride=2),
            CustomResidualBlock(c3),
            CustomResidualBlock(c3),
        )
        self.stage3 = nn.Sequential(
            ConvBNAct(c3, c4, kernel_size=3, stride=2),
            CustomResidualBlock(c4),
            CustomResidualBlock(c4),
            CustomResidualBlock(c4),
        )
        self.stage4 = nn.Sequential(
            ConvBNAct(c4, c5, kernel_size=3, stride=2),
            CustomResidualBlock(c5),
            CustomResidualBlock(c5),
        )

        # Custom Feature Pyramid Network
        self.lat4 = ConvBNAct(c5, fpn_c, kernel_size=1, stride=1, padding=0)
        self.lat3 = ConvBNAct(c4, fpn_c, kernel_size=1, stride=1, padding=0)
        self.fpn_p4_refine = ConvBNAct(fpn_c, fpn_c, kernel_size=3, stride=1)
        self.fpn_p3_refine = ConvBNAct(fpn_c, fpn_c, kernel_size=3, stride=1)

        # Multi-scale decoupled detection heads
        self.head_p3 = DetectionHead(fpn_c, num_classes=num_classes, dropout=dropout)
        self.head_p4 = DetectionHead(fpn_c, num_classes=num_classes, dropout=dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None and m.out_channels != 5:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Forward pass returning multi-scale prediction maps `[P3_pred, P4_pred]`.

        Each map has shape `(B, H_grid, W_grid, 5 + num_classes)`.
        """
        x0 = self.stem(x)       # /2
        x1 = self.stage1(x0)    # /4
        x2 = self.stage2(x1)    # /8
        x3 = self.stage3(x2)    # /16
        x4 = self.stage4(x3)    # /32

        p4_lat = self.lat4(x4)
        p4_feat = self.fpn_p4_refine(p4_lat)

        p4_up = F.interpolate(p4_lat, size=x3.shape[-2:], mode="bilinear", align_corners=False)
        p3_feat = self.fpn_p3_refine(self.lat3(x3) + p4_up)

        pred_p3 = self.head_p3(p3_feat).permute(0, 2, 3, 1).contiguous()
        pred_p4 = self.head_p4(p4_feat).permute(0, 2, 3, 1).contiguous()
        return [pred_p3, pred_p4]

    def get_architecture_summary(self) -> dict[str, Any]:
        """Return exact parameter counts and layer metadata for logging and documentation."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        conv_layers = sum(1 for m in self.modules() if isinstance(m, nn.Conv2d))
        res_blocks = sum(1 for m in self.modules() if isinstance(m, CustomResidualBlock))
        return {
            "model_name": "RoboticArmDetector (Custom 2-Scale Residual-SE FPN)",
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "conv2d_layers": int(conv_layers),
            "residual_blocks": int(res_blocks),
            "base_channels": self.base_channels,
            "num_classes": self.num_classes,
            "strides": [16, 32],
        }


def decode_grid_boxes(raw_pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode raw grid predictions `(B, H, W, 5 + C)` into normalized cxcywh boxes, obj logits, and cls logits."""
    bsz, gh, gw, _ = raw_pred.shape
    device = raw_pred.device
    dtype = raw_pred.dtype

    gy, gx = torch.meshgrid(
        torch.arange(gh, device=device, dtype=dtype),
        torch.arange(gw, device=device, dtype=dtype),
        indexing="ij",
    )
    grid_x = gx.view(1, gh, gw)
    grid_y = gy.view(1, gh, gw)

    tx = raw_pred[..., 0]
    ty = raw_pred[..., 1]
    tw = raw_pred[..., 2]
    th = raw_pred[..., 3]
    obj_logit = raw_pred[..., 4]
    cls_logits = raw_pred[..., 5:]

    cx = (grid_x + torch.sigmoid(tx)) / float(gw)
    cy = (grid_y + torch.sigmoid(ty)) / float(gh)
    bw = torch.sigmoid(tw)
    bh = torch.sigmoid(th)

    boxes_cxcywh = torch.stack([cx, cy, bw, bh], dim=-1)
    return boxes_cxcywh, obj_logit, cls_logits


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert `[..., 4]` boxes from `[cx, cy, w, h]` to `[x1, y1, x2, y2]`."""
    cx, cy, w, h = boxes.unbind(dim=-1)
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return torch.stack([x1, y1, x2, y2], dim=-1)


@torch.no_grad()
def decode_predictions(
    preds: list[torch.Tensor],
    image_size: tuple[int, int],
    conf_threshold: float = 0.25,
    nms_iou_threshold: float = 0.45,
    max_detections: int = 50,
) -> list[dict[str, torch.Tensor]]:
    """Decode multi-scale predictions into final NMS-filtered pixel-space detections per image."""
    img_h, img_w = image_size
    batch_size = preds[0].shape[0]
    per_image_boxes: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
    per_image_scores: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
    per_image_labels: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

    for scale_pred in preds:
        boxes_norm, obj_logit, cls_logits = decode_grid_boxes(scale_pred)
        obj_prob = torch.sigmoid(obj_logit)
        cls_prob = torch.softmax(cls_logits, dim=-1)
        best_cls_prob, best_cls_idx = cls_prob.max(dim=-1)
        scores = obj_prob * best_cls_prob

        boxes_xyxy = cxcywh_to_xyxy(boxes_norm)
        boxes_xyxy[..., [0, 2]] = boxes_xyxy[..., [0, 2]].clamp(0.0, 1.0) * float(img_w)
        boxes_xyxy[..., [1, 3]] = boxes_xyxy[..., [1, 3]].clamp(0.0, 1.0) * float(img_h)

        for b in range(batch_size):
            flat_scores = scores[b].reshape(-1)
            mask = flat_scores >= conf_threshold
            if not mask.any():
                continue
            b_boxes = boxes_xyxy[b].reshape(-1, 4)[mask]
            b_scores = flat_scores[mask]
            b_labels = best_cls_idx[b].reshape(-1)[mask]
            per_image_boxes[b].append(b_boxes)
            per_image_scores[b].append(b_scores)
            per_image_labels[b].append(b_labels)

    outputs: list[dict[str, torch.Tensor]] = []
    for b in range(batch_size):
        if not per_image_boxes[b]:
            device = preds[0].device
            outputs.append(
                {
                    "boxes_xyxy": torch.zeros((0, 4), device=device),
                    "scores": torch.zeros((0,), device=device),
                    "labels": torch.zeros((0,), dtype=torch.long, device=device),
                }
            )
            continue

        all_boxes = torch.cat(per_image_boxes[b], dim=0)
        all_scores = torch.cat(per_image_scores[b], dim=0)
        all_labels = torch.cat(per_image_labels[b], dim=0)

        keep_indices: list[torch.Tensor] = []
        for cls_id in all_labels.unique().tolist():
            cls_mask = all_labels == cls_id
            cls_idx = torch.where(cls_mask)[0]
            kept = nms(all_boxes[cls_idx], all_scores[cls_idx], nms_iou_threshold)
            keep_indices.append(cls_idx[kept])

        kept_all = torch.cat(keep_indices, dim=0)
        order = torch.argsort(all_scores[kept_all], descending=True)[:max_detections]
        final_idx = kept_all[order]

        outputs.append(
            {
                "boxes_xyxy": all_boxes[final_idx],
                "scores": all_scores[final_idx],
                "labels": all_labels[final_idx],
            }
        )
    return outputs
