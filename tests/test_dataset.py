"""Automated tests for custom PyTorch COCO Dataset and DataLoader."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from src.coco_utils import build_coco_shell, save_coco_json
from src.dataset import RoboticArmCocoDataset, build_dataloaders
from src.preprocessing import PreprocessConfig


def test_custom_dataset_handles_zero_and_multi_annotations(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for name in ("a.jpg", "b.jpg"):
        img = np.full((240, 320, 3), 100, dtype=np.uint8)
        cv2.imwrite(str(raw_dir / name), img)

    cats = [
        {"id": 1, "name": "robotic_arm", "supercategory": "industrial_equipment"},
        {"id": 2, "name": "robotic_gripper", "supercategory": "industrial_equipment"},
    ]
    coco = build_coco_shell(cats, "unit test")
    coco["images"] = [
        {"id": 1, "file_name": "a.jpg", "width": 320, "height": 240},
        {"id": 2, "file_name": "b.jpg", "width": 320, "height": 240},
    ]
    # Image 1 has 2 annotations; Image 2 has 0 annotations
    coco["annotations"] = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [40.0, 20.0, 120.0, 180.0], "area": 21600.0, "segmentation": [], "iscrowd": 0},
        {"id": 2, "image_id": 1, "category_id": 2, "bbox": [90.0, 30.0, 50.0, 50.0], "area": 2500.0, "segmentation": [], "iscrowd": 0},
    ]
    json_path = save_coco_json(coco, tmp_path / "train.json")

    pre_cfg = PreprocessConfig(image_size=(160, 160))
    ds = RoboticArmCocoDataset(json_path, raw_dir, pre_cfg, train=False, load_masks=True)
    assert len(ds) == 2

    s0 = ds[0]
    assert s0["image"].shape == (3, 160, 160)
    assert s0["boxes_cxcywh_norm"].shape == (2, 4)
    assert torch.all(s0["boxes_cxcywh_norm"] >= 0.0) and torch.all(s0["boxes_cxcywh_norm"] <= 1.0)
    assert s0["labels"].tolist() == [0, 1]
    assert s0["masks"].shape == (2, 160, 160)

    s1 = ds[1]
    assert s1["boxes_cxcywh_norm"].shape == (0, 4)
    assert s1["labels"].shape == (0,)

    _, _, train_loader, _ = build_dataloaders(
        json_path, json_path, raw_dir, pre_cfg, batch_size=2, num_workers=0, seed=42
    )
    batch = next(iter(train_loader))
    assert batch["images"].shape == (2, 3, 160, 160)
    assert len(batch["targets"]) == 2
