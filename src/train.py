"""Phase 2: Manual PyTorch training loop, custom detection loss, metrics, and TensorBoard logging."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from src.dataset import build_dataloaders
from src.model import (
    RoboticArmDetector,
    cxcywh_to_xyxy,
    decode_grid_boxes,
    decode_predictions,
)
from src.preprocessing import PreprocessConfig
from src.utils import get_device, load_config, resolve_path, set_seed, setup_logging


LOGGER = setup_logging("train", log_file="logs/training.log")


def compute_box_iou_matrix(boxes1_xyxy: torch.Tensor, boxes2_xyxy: torch.Tensor) -> torch.Tensor:
    """Compute pairwise IoU between two `[N, 4]` and `[M, 4]` `[x1, y1, x2, y2]` tensors."""
    if boxes1_xyxy.numel() == 0 or boxes2_xyxy.numel() == 0:
        return torch.zeros((boxes1_xyxy.shape[0], boxes2_xyxy.shape[0]), device=boxes1_xyxy.device)

    x1 = torch.max(boxes1_xyxy[:, None, 0], boxes2_xyxy[None, :, 0])
    y1 = torch.max(boxes1_xyxy[:, None, 1], boxes2_xyxy[None, :, 1])
    x2 = torch.min(boxes1_xyxy[:, None, 2], boxes2_xyxy[None, :, 2])
    y2 = torch.min(boxes1_xyxy[:, None, 3], boxes2_xyxy[None, :, 3])

    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    area1 = ((boxes1_xyxy[:, 2] - boxes1_xyxy[:, 0]).clamp(min=0.0)
             * (boxes1_xyxy[:, 3] - boxes1_xyxy[:, 1]).clamp(min=0.0))
    area2 = ((boxes2_xyxy[:, 2] - boxes2_xyxy[:, 0]).clamp(min=0.0)
             * (boxes2_xyxy[:, 3] - boxes2_xyxy[:, 1]).clamp(min=0.0))
    union = (area1[:, None] + area2[None, :] - inter).clamp(min=1e-7)
    return inter / union


def compute_elementwise_giou(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
    """Compute element-wise Generalized IoU (GIoU) between paired `[K, 4]` boxes."""
    x1 = torch.max(pred_xyxy[:, 0], target_xyxy[:, 0])
    y1 = torch.max(pred_xyxy[:, 1], target_xyxy[:, 1])
    x2 = torch.min(pred_xyxy[:, 2], target_xyxy[:, 2])
    y2 = torch.min(pred_xyxy[:, 3], target_xyxy[:, 3])

    inter = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)
    area_p = (pred_xyxy[:, 2] - pred_xyxy[:, 0]).clamp(min=0.0) * (pred_xyxy[:, 3] - pred_xyxy[:, 1]).clamp(min=0.0)
    area_t = (target_xyxy[:, 2] - target_xyxy[:, 0]).clamp(min=0.0) * (target_xyxy[:, 3] - target_xyxy[:, 1]).clamp(min=0.0)
    union = (area_p + area_t - inter).clamp(min=1e-7)
    iou = inter / union

    cx1 = torch.min(pred_xyxy[:, 0], target_xyxy[:, 0])
    cy1 = torch.min(pred_xyxy[:, 1], target_xyxy[:, 1])
    cx2 = torch.max(pred_xyxy[:, 2], target_xyxy[:, 2])
    cy2 = torch.max(pred_xyxy[:, 3], target_xyxy[:, 3])
    c_area = ((cx2 - cx1).clamp(min=0.0) * (cy2 - cy1).clamp(min=0.0)).clamp(min=1e-7)

    return iou - (c_area - union) / c_area


class CustomDetectionLoss(nn.Module):
    """Multi-scale detection loss combining Focal Objectness, GIoU + SmoothL1 Box Loss, and Class Cross-Entropy."""

    def __init__(
        self,
        obj_weight: float = 2.0,
        box_weight: float = 5.0,
        cls_weight: float = 1.5,
        scale_split_thresh: float = 0.35,
    ) -> None:
        super().__init__()
        self.obj_weight = obj_weight
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.scale_split_thresh = scale_split_thresh

    def _assign_targets(
        self,
        targets: list[dict[str, Any]],
        grid_shapes: list[tuple[int, int]],
        device: torch.device,
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Assign each GT box to either P3 (small/medium) or P4 (large) center grid cell."""
        batch_size = len(targets)
        assigned: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for gh, gw in grid_shapes:
            obj_t = torch.zeros((batch_size, gh, gw), dtype=torch.float32, device=device)
            box_t = torch.zeros((batch_size, gh, gw, 4), dtype=torch.float32, device=device)
            cls_t = torch.zeros((batch_size, gh, gw), dtype=torch.long, device=device)
            assigned.append((obj_t, box_t, cls_t))

        for b_idx, tgt in enumerate(targets):
            boxes = tgt["boxes_cxcywh_norm"].to(device)
            labels = tgt["labels"].to(device)
            if boxes.numel() == 0:
                continue

            for box, lbl in zip(boxes, labels):
                cx, cy, bw, bh = box.tolist()
                if bw <= 0.0 or bh <= 0.0:
                    continue
                scale_idx = 0 if max(bw, bh) < self.scale_split_thresh or len(grid_shapes) == 1 else 1
                gh, gw = grid_shapes[scale_idx]
                gx = min(max(int(cx * gw), 0), gw - 1)
                gy = min(max(int(cy * gh), 0), gh - 1)

                obj_t, box_t, cls_t = assigned[scale_idx]
                obj_t[b_idx, gy, gx] = 1.0
                box_t[b_idx, gy, gx] = box
                cls_t[b_idx, gy, gx] = lbl

        return assigned

    def forward(
        self,
        preds: list[torch.Tensor],
        targets: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = preds[0].device
        grid_shapes = [(p.shape[1], p.shape[2]) for p in preds]
        assigned = self._assign_targets(targets, grid_shapes, device)

        total_obj_loss = torch.tensor(0.0, device=device)
        total_box_loss = torch.tensor(0.0, device=device)
        total_cls_loss = torch.tensor(0.0, device=device)
        total_pos = 0

        for scale_pred, (obj_t, box_t, cls_t) in zip(preds, assigned):
            pred_boxes_norm, obj_logit, cls_logits = decode_grid_boxes(scale_pred)
            pos_mask = obj_t > 0.5
            num_pos_scale = int(pos_mask.sum().item())
            total_pos += num_pos_scale

            # Focal BCE objectness loss across all cells
            bce = F.binary_cross_entropy_with_logits(obj_logit, obj_t, reduction="none")
            prob = torch.sigmoid(obj_logit)
            pt = torch.where(pos_mask, prob, 1.0 - prob)
            alpha_t = torch.where(pos_mask, 0.75, 0.25)
            focal_mod = alpha_t * ((1.0 - pt) ** 2.0)
            norm_denom = max(float(num_pos_scale), 1.0)
            total_obj_loss = total_obj_loss + (focal_mod * bce).sum() / norm_denom

            if num_pos_scale > 0:
                pos_pred_box = pred_boxes_norm[pos_mask]
                pos_tgt_box = box_t[pos_mask]

                giou = compute_elementwise_giou(
                    cxcywh_to_xyxy(pos_pred_box),
                    cxcywh_to_xyxy(pos_tgt_box),
                )
                giou_loss = (1.0 - giou).mean()
                l1_loss = F.smooth_l1_loss(pos_pred_box, pos_tgt_box, beta=0.05)
                total_box_loss = total_box_loss + giou_loss + l1_loss

                pos_cls_logits = cls_logits[pos_mask]
                pos_cls_tgt = cls_t[pos_mask]
                total_cls_loss = total_cls_loss + F.cross_entropy(
                    pos_cls_logits, pos_cls_tgt, label_smoothing=0.05
                )

        total_loss = (
            self.obj_weight * total_obj_loss
            + self.box_weight * total_box_loss
            + self.cls_weight * total_cls_loss
        )
        breakdown = {
            "total": float(total_loss.detach().item()),
            "obj": float(total_obj_loss.detach().item()),
            "box": float(total_box_loss.detach().item()),
            "cls": float(total_cls_loss.detach().item()),
            "num_pos": total_pos,
        }
        return total_loss, breakdown


def compute_detection_metrics(
    all_preds: list[dict[str, torch.Tensor]],
    all_targets: list[dict[str, Any]],
    num_classes: int,
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Compute Precision, Recall, F1, Mean Matched IoU, and mAP@0.5 from scratch."""
    tp_records: dict[int, list[tuple[float, int]]] = defaultdict(list)
    gt_counts: dict[int, int] = defaultdict(int)
    matched_ious: list[float] = []

    total_tp = 0
    total_fp = 0
    total_gt = 0

    for pred, tgt in zip(all_preds, all_targets):
        p_boxes = pred["boxes_xyxy"].detach().cpu()
        p_scores = pred["scores"].detach().cpu()
        p_labels = pred["labels"].detach().cpu()

        gt_xywh = tgt["boxes_xywh"].detach().cpu()
        gt_labels = tgt["labels"].detach().cpu()

        if gt_xywh.numel() > 0:
            gt_xyxy = gt_xywh.clone()
            gt_xyxy[:, 2] = gt_xywh[:, 0] + gt_xywh[:, 2]
            gt_xyxy[:, 3] = gt_xywh[:, 1] + gt_xywh[:, 3]
        else:
            gt_xyxy = torch.zeros((0, 4))

        for lbl in gt_labels.tolist():
            gt_counts[lbl] += 1
            total_gt += 1

        matched_gt = set()
        order = torch.argsort(p_scores, descending=True)
        for idx in order.tolist():
            pb = p_boxes[idx : idx + 1]
            ps = float(p_scores[idx].item())
            pl = int(p_labels[idx].item())

            same_cls_indices = [gi for gi, gl in enumerate(gt_labels.tolist()) if gl == pl and gi not in matched_gt]
            if not same_cls_indices:
                total_fp += 1
                tp_records[pl].append((ps, 0))
                continue

            cand_gt = gt_xyxy[same_cls_indices]
            ious = compute_box_iou_matrix(pb, cand_gt).squeeze(0)
            best_iou_val, best_local = torch.max(ious, dim=0)
            best_iou = float(best_iou_val.item())
            if best_iou >= iou_threshold:
                matched_gt.add(same_cls_indices[int(best_local.item())])
                total_tp += 1
                matched_ious.append(best_iou)
                tp_records[pl].append((ps, 1))
            else:
                total_fp += 1
                tp_records[pl].append((ps, 0))

    aps: list[float] = []
    for cid in range(num_classes):
        n_gt = gt_counts.get(cid, 0)
        if n_gt == 0:
            continue
        recs = sorted(tp_records.get(cid, []), key=lambda x: x[0], reverse=True)
        if not recs:
            aps.append(0.0)
            continue
        tps = np.array([r[1] for r in recs], dtype=np.float32)
        fps = 1.0 - tps
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(fps)
        recalls = cum_tp / max(float(n_gt), 1e-6)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)

        # Continuous AP via monotonic precision envelope
        mrec = np.concatenate(([0.0], recalls, [1.0]))
        mpre = np.concatenate(([0.0], precisions, [0.0]))
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx_change = np.where(mrec[1:] != mrec[:-1])[0]
        ap = float(np.sum((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]))
        aps.append(ap)

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_gt, 1)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    map50 = float(np.mean(aps)) if aps else 0.0

    return {
        "mAP50": round(map50, 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "mean_iou": round(mean_iou, 4),
    }


def draw_boxes_panel(
    vis_bgr_list: list[np.ndarray],
    gt_targets: list[dict[str, Any]],
    preds: list[dict[str, torch.Tensor]] | None,
    idx_to_name: dict[int, str],
    max_panels: int = 4,
) -> np.ndarray:
    """Create a horizontal visualization grid showing GT (green) and Predicted (orange) boxes."""
    panels: list[np.ndarray] = []
    count = min(len(vis_bgr_list), max_panels)

    for i in range(count):
        canvas = vis_bgr_list[i].copy()
        gt_boxes = gt_targets[i]["boxes_xywh"].cpu().numpy()
        gt_labels = gt_targets[i]["labels"].cpu().numpy()
        for box, lbl in zip(gt_boxes, gt_labels):
            x, y, w, h = [int(round(v)) for v in box]
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 220, 60), 2)
            name = idx_to_name.get(int(lbl), f"c{lbl}")
            cv2.putText(canvas, f"GT:{name}", (x + 2, max(y - 4, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (40, 220, 60), 1, cv2.LINE_AA)

        if preds is not None:
            p_boxes = preds[i]["boxes_xyxy"].detach().cpu().numpy()
            p_scores = preds[i]["scores"].detach().cpu().numpy()
            p_labels = preds[i]["labels"].detach().cpu().numpy()
            for box, sc, lbl in zip(p_boxes[:5], p_scores[:5], p_labels[:5]):
                x1, y1, x2, y2 = [int(round(v)) for v in box]
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 140, 255), 2)
                name = idx_to_name.get(int(lbl), f"c{lbl}")
                cv2.putText(canvas, f"P:{name} {sc:.2f}", (x1 + 2, min(y2 - 4, canvas.shape[0] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1, cv2.LINE_AA)

        panels.append(canvas)

    return np.concatenate(panels, axis=1)


def save_training_curves(history: list[dict[str, Any]], out_path: Path) -> None:
    """Plot loss and detection metric curves across epochs using Matplotlib."""
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    map50 = [h["val_mAP50"] for h in history]
    mean_iou = [h["val_mean_iou"] for h in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, label="Train Loss", marker="o", linewidth=2)
    axes[0].plot(epochs, val_loss, label="Val Loss", marker="s", linewidth=2)
    axes[0].set_title("Custom CNN Detection Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, map50, label="Val mAP@0.5", marker="o", linewidth=2, color="tab:green")
    axes[1].plot(epochs, mean_iou, label="Val Mean IoU", marker="^", linewidth=2, color="tab:orange")
    axes[1].set_title("Validation Detection Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate(cfg: dict[str, Any], epochs_override: int | None = None) -> dict[str, Any]:
    """Execute full manual PyTorch training loop with TensorBoard & checkpointing."""
    seed = int(cfg["seed"])
    set_seed(seed)
    device = get_device()
    LOGGER.info("Starting Phase 2 training on device=%s", device)

    pre_cfg = PreprocessConfig.from_dict(cfg["preprocessing"])
    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    paths = cfg["paths"]

    epochs = int(epochs_override or train_cfg["epochs"])
    batch_size = int(train_cfg["batch_size"])
    lr = float(train_cfg["learning_rate"])
    min_lr = float(train_cfg["min_lr"])
    warmup_epochs = int(train_cfg.get("warmup_epochs", 3))
    patience = int(train_cfg["early_stopping_patience"])
    grad_clip = float(train_cfg["grad_clip_norm"])

    raw_dir = resolve_path(paths["raw_dir"])
    train_json = resolve_path(paths["train_split_file"])
    val_json = resolve_path(paths["val_split_file"])

    train_ds, val_ds, train_loader, val_loader = build_dataloaders(
        train_json=train_json,
        val_json=val_json,
        images_dir=raw_dir,
        preprocess_cfg=pre_cfg,
        batch_size=batch_size,
        num_workers=int(train_cfg["num_workers"]),
        seed=seed,
    )
    LOGGER.info("Loaded train (%d imgs) and val (%d imgs) | classes=%s",
                len(train_ds), len(val_ds), train_ds.idx_to_name)

    num_classes = len(train_ds.categories)
    model = RoboticArmDetector(
        in_channels=int(model_cfg["in_channels"]),
        base_channels=int(model_cfg["base_channels"]),
        num_classes=num_classes,
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    arch_summary = model.get_architecture_summary()
    LOGGER.info("Custom CNN Architecture: %s", json.dumps(arch_summary))

    loss_w = train_cfg["loss_weights"]
    criterion = CustomDetectionLoss(
        obj_weight=float(loss_w["obj"]),
        box_weight=float(loss_w["box"]),
        cls_weight=float(loss_w["cls"]),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(train_cfg["weight_decay"]),
    )

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs:
            return max(0.1, float(ep + 1) / float(max(warmup_epochs, 1)))
        progress = float(ep - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
        cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
        return max(min_lr / lr, float(cosine))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    tb_dir = resolve_path(paths["tensorboard_dir"])
    tb_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(tb_dir))

    ckpt_dir = resolve_path(paths["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    aug_dir = resolve_path(paths["augmented_images_dir"])
    aug_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = resolve_path(paths["predictions_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    early_stopped = False

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()

        train_totals = defaultdict(float)
        train_batches = 0
        sample_train_panel: np.ndarray | None = None

        for batch_idx, batch in enumerate(train_loader):
            images = batch["images"].to(device, non_blocking=True)
            targets = batch["targets"]

            optimizer.zero_grad(set_to_none=True)
            preds = model(images)
            loss, parts = criterion(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

            for k in ("total", "obj", "box", "cls"):
                train_totals[k] += parts[k]
            train_batches += 1

            if batch_idx == 0:
                sample_train_panel = draw_boxes_panel(
                    batch["vis_bgr"], targets, preds=None, idx_to_name=train_ds.idx_to_name, max_panels=4
                )

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        # Validation phase
        model.eval()
        val_totals = defaultdict(float)
        val_batches = 0
        all_val_preds: list[dict[str, torch.Tensor]] = []
        all_val_targets: list[dict[str, Any]] = []
        sample_val_panel: np.ndarray | None = None

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                images = batch["images"].to(device, non_blocking=True)
                targets = batch["targets"]
                preds = model(images)
                _, parts = criterion(preds, targets)

                for k in ("total", "obj", "box", "cls"):
                    val_totals[k] += parts[k]
                val_batches += 1

                decoded = decode_predictions(
                    preds,
                    image_size=pre_cfg.image_size,
                    conf_threshold=float(train_cfg["conf_threshold"]),
                    nms_iou_threshold=float(train_cfg["nms_iou_threshold"]),
                )
                all_val_preds.extend(decoded)
                all_val_targets.extend(targets)

                if batch_idx == 0:
                    sample_val_panel = draw_boxes_panel(
                        batch["vis_bgr"], targets, preds=decoded, idx_to_name=val_ds.idx_to_name, max_panels=4
                    )

        val_metrics = compute_detection_metrics(all_val_preds, all_val_targets, num_classes=num_classes)

        tr_loss = train_totals["total"] / max(train_batches, 1)
        va_loss = val_totals["total"] / max(val_batches, 1)

        ep_record = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(tr_loss, 5),
            "train_obj_loss": round(train_totals["obj"] / max(train_batches, 1), 5),
            "train_box_loss": round(train_totals["box"] / max(train_batches, 1), 5),
            "train_cls_loss": round(train_totals["cls"] / max(train_batches, 1), 5),
            "val_loss": round(va_loss, 5),
            "val_obj_loss": round(val_totals["obj"] / max(val_batches, 1), 5),
            "val_box_loss": round(val_totals["box"] / max(val_batches, 1), 5),
            "val_cls_loss": round(val_totals["cls"] / max(val_batches, 1), 5),
            "val_mAP50": val_metrics["mAP50"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "val_f1": val_metrics["f1"],
            "val_mean_iou": val_metrics["mean_iou"],
            "epoch_time_sec": round(time.time() - ep_start, 2),
        }
        history.append(ep_record)

        # TensorBoard scalar tracking
        writer.add_scalar("Loss/train_total", ep_record["train_loss"], epoch)
        writer.add_scalar("Loss/val_total", ep_record["val_loss"], epoch)
        writer.add_scalar("Loss/train_box", ep_record["train_box_loss"], epoch)
        writer.add_scalar("Loss/val_box", ep_record["val_box_loss"], epoch)
        writer.add_scalar("Loss/train_obj", ep_record["train_obj_loss"], epoch)
        writer.add_scalar("Loss/val_obj", ep_record["val_obj_loss"], epoch)
        writer.add_scalar("Loss/train_cls", ep_record["train_cls_loss"], epoch)
        writer.add_scalar("Loss/val_cls", ep_record["val_cls_loss"], epoch)
        writer.add_scalar("Metrics/val_mAP50", ep_record["val_mAP50"], epoch)
        writer.add_scalar("Metrics/val_mean_iou", ep_record["val_mean_iou"], epoch)
        writer.add_scalar("Metrics/val_precision", ep_record["val_precision"], epoch)
        writer.add_scalar("Metrics/val_recall", ep_record["val_recall"], epoch)
        writer.add_scalar("Train/learning_rate", current_lr, epoch)

        # Log augmented sample images and validation predictions at every epoch checkpoint
        if sample_train_panel is not None:
            rgb_panel = cv2.cvtColor(sample_train_panel, cv2.COLOR_BGR2RGB)
            writer.add_image("Augmented_Samples/train_batch", np.transpose(rgb_panel, (2, 0, 1)), epoch)
            if epoch in (1, 5, 10, 15, 20, epochs) or va_loss < best_val_loss:
                cv2.imwrite(str(aug_dir / f"augmented_epoch_{epoch:03d}.png"), sample_train_panel)

        if sample_val_panel is not None:
            rgb_val = cv2.cvtColor(sample_val_panel, cv2.COLOR_BGR2RGB)
            writer.add_image("Predictions/val_batch", np.transpose(rgb_val, (2, 0, 1)), epoch)

        LOGGER.info(
            "Epoch %02d/%02d | lr=%.6f | train_loss=%.4f | val_loss=%.4f | mAP50=%.4f | mIoU=%.4f | P=%.3f R=%.3f",
            epoch,
            epochs,
            current_lr,
            ep_record["train_loss"],
            ep_record["val_loss"],
            ep_record["val_mAP50"],
            ep_record["val_mean_iou"],
            ep_record["val_precision"],
            ep_record["val_recall"],
        )

        # Save last checkpoint
        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": ep_record["val_loss"],
            "val_metrics": val_metrics,
            "architecture": arch_summary,
            "idx_to_name": train_ds.idx_to_name,
            "preprocess_size": pre_cfg.image_size,
        }
        torch.save(ckpt_payload, ckpt_dir / "last_model.pt")

        # Best model & early stopping logic
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt_payload, ckpt_dir / "best_model.pt")
            if sample_val_panel is not None:
                cv2.imwrite(str(pred_dir / "best_val_predictions.png"), sample_val_panel)
            LOGGER.info("Saved new best checkpoint at epoch %d (val_loss=%.4f)", epoch, best_val_loss)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                early_stopped = True
                LOGGER.info("Early stopping triggered at epoch %d (patience=%d).", epoch, patience)
                break

    writer.close()
    total_time = round(time.time() - start_time, 2)

    save_training_curves(history, pred_dir / "training_curves.png")

    final_summary = {
        "device": str(device),
        "seed": seed,
        "architecture": arch_summary,
        "dataset": {
            "train_images": len(train_ds),
            "val_images": len(val_ds),
            "classes": train_ds.idx_to_name,
            "input_size": list(pre_cfg.image_size),
        },
        "training_config": {
            "max_epochs": epochs,
            "epochs_completed": len(history),
            "batch_size": batch_size,
            "initial_lr": lr,
            "early_stopping_patience": patience,
            "early_stopped": early_stopped,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 5),
            "total_training_time_sec": total_time,
        },
        "final_epoch": history[-1] if history else {},
        "best_epoch_metrics": next((h for h in history if h["epoch"] == best_epoch), {}),
        "history": history,
    }

    metrics_path = resolve_path(paths["training_metrics_file"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    LOGGER.info("Saved full training metrics to %s", metrics_path)
    return final_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Train custom CNN detector from scratch.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_and_evaluate(cfg, epochs_override=args.epochs)


if __name__ == "__main__":
    main()
