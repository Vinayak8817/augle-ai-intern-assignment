"""Automated tests for COCO JSON validation, polygon conversion, and leak-free splitting."""

from __future__ import annotations

import numpy as np

from src.coco_utils import (
    build_coco_shell,
    mask_to_coco_polygons,
    polygons_to_mask,
    split_coco_dataset,
    validate_coco_dataset,
)


def _sample_coco() -> dict:
    cats = [
        {"id": 1, "name": "robotic_arm", "supercategory": "industrial_equipment"},
        {"id": 2, "name": "robotic_gripper", "supercategory": "industrial_equipment"},
    ]
    coco = build_coco_shell(cats, "test")
    coco["images"] = [
        {"id": 1, "file_name": "img_1.jpg", "width": 640, "height": 480},
        {"id": 2, "file_name": "img_2.jpg", "width": 640, "height": 480},
        {"id": 3, "file_name": "img_3.jpg", "width": 640, "height": 480},
        {"id": 4, "file_name": "img_4.jpg", "width": 640, "height": 480},
        {"id": 5, "file_name": "img_5.jpg", "width": 640, "height": 480},
    ]
    coco["annotations"] = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [50.0, 40.0, 200.0, 300.0], "area": 60000.0, "segmentation": [[50.0, 40.0, 250.0, 40.0, 250.0, 340.0, 50.0, 340.0]], "iscrowd": 0},
        {"id": 2, "image_id": 2, "category_id": 1, "bbox": [60.0, 50.0, 180.0, 250.0], "area": 45000.0, "segmentation": [], "iscrowd": 0},
        {"id": 3, "image_id": 3, "category_id": 2, "bbox": [100.0, 100.0, 80.0, 80.0], "area": 6400.0, "segmentation": [], "iscrowd": 0},
        {"id": 4, "image_id": 4, "category_id": 1, "bbox": [30.0, 20.0, 120.0, 160.0], "area": 19200.0, "segmentation": [], "iscrowd": 0},
        {"id": 5, "image_id": 5, "category_id": 2, "bbox": [200.0, 150.0, 90.0, 90.0], "area": 8100.0, "segmentation": [], "iscrowd": 0},
    ]
    return coco


def test_validate_coco_valid() -> None:
    coco = _sample_coco()
    report = validate_coco_dataset(coco)
    assert report.is_valid is True
    assert report.num_images == 5
    assert report.num_annotations == 5
    assert report.num_categories == 2
    assert report.errors == []


def test_validate_coco_catches_invalid_geometry_and_refs() -> None:
    coco = _sample_coco()
    coco["annotations"].append(
        {
            "id": 99,
            "image_id": 999,  # non-existent image
            "category_id": 1,
            "bbox": [10.0, 10.0, -5.0, 20.0],
            "area": 0.0,
            "iscrowd": 0,
        }
    )
    coco["annotations"][0]["bbox"] = [600.0, 400.0, 100.0, 120.0]  # out of bounds
    report = validate_coco_dataset(coco)
    assert report.is_valid is False
    assert any("unknown image_id=999" in e for e in report.errors)
    assert any("exceeds image bounds" in e for e in report.errors)


def test_mask_polygon_roundtrip() -> None:
    mask = np.zeros((100, 120), dtype=np.uint8)
    mask[20:70, 30:90] = 1
    polys, area = mask_to_coco_polygons(mask)
    assert len(polys) >= 1
    assert area == 50 * 60
    reconstructed = polygons_to_mask(polys, 100, 120)
    iou = np.logical_and(mask > 0, reconstructed > 0).sum() / np.logical_or(mask > 0, reconstructed > 0).sum()
    assert iou > 0.95


def test_split_coco_dataset_leak_free() -> None:
    coco = _sample_coco()
    # Force images 1 and 2 into the same perceptual-hash group
    group_keys = {1: "dup_cluster_a", 2: "dup_cluster_a", 3: "u3", 4: "u4", 5: "u5"}
    train_c, val_c = split_coco_dataset(coco, train_ratio=0.8, seed=42, group_key_by_image_id=group_keys)
    train_ids = {im["id"] for im in train_c["images"]}
    val_ids = {im["id"] for im in val_c["images"]}
    assert train_ids.isdisjoint(val_ids)
    assert len(train_ids) + len(val_ids) == 5
    # Both clustered images must stay on the same side
    assert (1 in train_ids and 2 in train_ids) or (1 in val_ids and 2 in val_ids)
