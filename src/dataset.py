"""Phase 2: Custom PyTorch Dataset and DataLoader for COCO object detection with OpenCV transforms."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.coco_utils import load_coco_json, polygons_to_mask
from src.preprocessing import OpenCVPreprocessor, PreprocessConfig


class RoboticArmCocoDataset(Dataset):
    """Custom PyTorch Dataset built from scratch for COCO JSON annotations.

    Safely handles images with zero, one, or multiple annotations, and applies
    consistent OpenCV geometric & photometric preprocessing to images, boxes, and masks.
    """

    def __init__(
        self,
        coco_json_path: str | Path,
        images_dir: str | Path,
        preprocess_config: PreprocessConfig,
        train: bool = True,
        load_masks: bool = False,
        seed: int = 42,
    ) -> None:
        self.coco_path = Path(coco_json_path)
        self.images_dir = Path(images_dir)
        self.preprocess_cfg = preprocess_config
        self.train = train
        self.load_masks = load_masks
        self.preprocessor = OpenCVPreprocessor(preprocess_config, train=train, seed=seed)

        self.coco = load_coco_json(self.coco_path)
        self.categories = sorted(self.coco["categories"], key=lambda c: int(c["id"]))
        self.cat_id_to_idx = {int(c["id"]): idx for idx, c in enumerate(self.categories)}
        self.idx_to_cat_id = {idx: int(c["id"]) for idx, c in enumerate(self.categories)}
        self.idx_to_name = {idx: str(c["name"]) for idx, c in enumerate(self.categories)}

        self.images = list(self.coco["images"])
        self.anns_by_img_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in self.coco["annotations"]:
            self.anns_by_img_id[int(ann["image_id"])].append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict[str, Any]:
        img_meta = self.images[index]
        img_id = int(img_meta["id"])
        file_name = str(img_meta["file_name"])
        img_path = self.images_dir / file_name

        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to read image with OpenCV: {img_path}")

        orig_h, orig_w = image_bgr.shape[:2]
        raw_anns = self.anns_by_img_id.get(img_id, [])

        boxes_list: list[list[float]] = []
        labels_list: list[int] = []
        masks_list: list[np.ndarray] = []

        for ann in raw_anns:
            cid = int(ann["category_id"])
            if cid not in self.cat_id_to_idx:
                continue
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 0 or bh <= 0:
                continue
            boxes_list.append([x, y, bw, bh])
            labels_list.append(self.cat_id_to_idx[cid])
            if self.load_masks:
                polys = ann.get("segmentation", [])
                if isinstance(polys, list) and polys:
                    masks_list.append(polygons_to_mask(polys, orig_h, orig_w))
                else:
                    box_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
                    x1 = max(0, int(round(x)))
                    y1 = max(0, int(round(y)))
                    x2 = min(orig_w, int(round(x + bw)))
                    y2 = min(orig_h, int(round(y + bh)))
                    if x2 > x1 and y2 > y1:
                        box_mask[y1:y2, x1:x2] = 1
                    masks_list.append(box_mask)

        boxes_np = np.array(boxes_list, dtype=np.float32) if boxes_list else np.zeros((0, 4), dtype=np.float32)
        labels_np = np.array(labels_list, dtype=np.int64) if labels_list else np.zeros((0,), dtype=np.int64)

        norm_chw, t_boxes_xywh, t_labels, t_masks, vis_bgr = self.preprocessor(
            image_bgr=image_bgr,
            boxes_xywh=boxes_np,
            labels=labels_np,
            masks=masks_list if self.load_masks else None,
        )

        target_h, target_w = self.preprocess_cfg.image_size
        if len(t_boxes_xywh) > 0:
            cx = (t_boxes_xywh[:, 0] + t_boxes_xywh[:, 2] * 0.5) / float(target_w)
            cy = (t_boxes_xywh[:, 1] + t_boxes_xywh[:, 3] * 0.5) / float(target_h)
            nw = t_boxes_xywh[:, 2] / float(target_w)
            nh = t_boxes_xywh[:, 3] / float(target_h)
            boxes_cxcywh_norm = np.stack([cx, cy, nw, nh], axis=-1).astype(np.float32)
            boxes_cxcywh_norm = np.clip(boxes_cxcywh_norm, 0.0, 1.0)
        else:
            boxes_cxcywh_norm = np.zeros((0, 4), dtype=np.float32)

        sample: dict[str, Any] = {
            "image": torch.from_numpy(norm_chw),
            "boxes_xywh": torch.from_numpy(t_boxes_xywh),
            "boxes_cxcywh_norm": torch.from_numpy(boxes_cxcywh_norm),
            "labels": torch.from_numpy(t_labels),
            "image_id": img_id,
            "file_name": file_name,
            "orig_size": (orig_h, orig_w),
            "vis_bgr": vis_bgr,
        }
        if self.load_masks:
            if t_masks:
                sample["masks"] = torch.from_numpy(np.stack(t_masks, axis=0).astype(np.uint8))
            else:
                sample["masks"] = torch.zeros((0, target_h, target_w), dtype=torch.uint8)
        return sample


def coco_detection_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Custom collate function supporting variable numbers of bounding boxes per image."""
    images = torch.stack([item["image"] for item in batch], dim=0)
    targets = [
        {
            "boxes_xywh": item["boxes_xywh"],
            "boxes_cxcywh_norm": item["boxes_cxcywh_norm"],
            "labels": item["labels"],
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "orig_size": item["orig_size"],
        }
        for item in batch
    ]
    vis_bgrs = [item["vis_bgr"] for item in batch]
    collated: dict[str, Any] = {
        "images": images,
        "targets": targets,
        "vis_bgr": vis_bgrs,
    }
    if "masks" in batch[0]:
        collated["masks"] = [item["masks"] for item in batch]
    return collated


def build_dataloaders(
    train_json: str | Path,
    val_json: str | Path,
    images_dir: str | Path,
    preprocess_cfg: PreprocessConfig,
    batch_size: int = 8,
    num_workers: int = 0,
    seed: int = 42,
    load_masks: bool = False,
) -> tuple[RoboticArmCocoDataset, RoboticArmCocoDataset, DataLoader, DataLoader]:
    """Instantiate train/val datasets and DataLoaders from COCO split files."""
    train_ds = RoboticArmCocoDataset(
        coco_json_path=train_json,
        images_dir=images_dir,
        preprocess_config=preprocess_cfg,
        train=True,
        load_masks=load_masks,
        seed=seed,
    )
    val_ds = RoboticArmCocoDataset(
        coco_json_path=val_json,
        images_dir=images_dir,
        preprocess_config=preprocess_cfg,
        train=False,
        load_masks=load_masks,
        seed=seed,
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=coco_detection_collate_fn,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=coco_detection_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
    return train_ds, val_ds, train_loader, val_loader
