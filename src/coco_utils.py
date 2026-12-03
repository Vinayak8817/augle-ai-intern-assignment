"""COCO JSON construction, schema validation, mask conversion, and leak-free splitting."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.utils import load_config, resolve_path, setup_logging


LOGGER = setup_logging("coco_utils")


@dataclass
class ValidationReport:
    """Result summary produced by `validate_coco_dataset`."""

    is_valid: bool
    num_images: int = 0
    num_annotations: int = 0
    num_categories: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    category_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "num_images": self.num_images,
            "num_annotations": self.num_annotations,
            "num_categories": self.num_categories,
            "errors": self.errors,
            "warnings": self.warnings,
            "category_counts": self.category_counts,
        }


def mask_to_coco_polygons(
    mask: np.ndarray,
    min_contour_area: float = 25.0,
    epsilon_factor: float = 0.005,
) -> tuple[list[list[float]], float]:
    """Convert a binary 2D mask (H, W) into COCO polygon lists and total pixel area."""
    binary = (mask > 0).astype(np.uint8)
    pixel_area = float(binary.sum())
    if pixel_area <= 0:
        return [], 0.0

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []

    for contour in contours:
        contour_area = cv2.contourArea(contour)
        if contour_area < min_contour_area:
            continue
        perimeter = cv2.arcLength(contour, closed=True)
        approx = cv2.approxPolyDP(contour, epsilon_factor * perimeter, closed=True)
        if len(approx) < 3:
            approx = contour
        flat = approx.reshape(-1, 2).astype(float).flatten().tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])

    return polygons, pixel_area


def polygons_to_mask(
    polygons: list[list[float]],
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize COCO polygon coordinates into a binary uint8 mask of shape (H, W)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    if not polygons:
        return mask
    for poly in polygons:
        if len(poly) < 6:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts_int = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts_int], 1)
    return mask


def build_coco_shell(categories: list[dict[str, Any]], description: str) -> dict[str, Any]:
    """Create the base COCO JSON structure."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "info": {
            "description": description,
            "version": "1.0",
            "year": datetime.now(timezone.utc).year,
            "contributor": "Augle AI Intern Pipeline",
            "date_created": now_iso,
        },
        "licenses": [
            {
                "id": 1,
                "name": "Creative Commons / Open Research Attribution",
                "url": "https://creativecommons.org/licenses/by/4.0/",
            }
        ],
        "categories": [
            {
                "id": int(cat["id"]),
                "name": str(cat["name"]),
                "supercategory": str(cat.get("supercategory", "object")),
            }
            for cat in categories
        ],
        "images": [],
        "annotations": [],
    }


def validate_coco_dataset(
    coco_data: dict[str, Any],
    images_dir: str | Path | None = None,
    geometry_tolerance: float = 1.5,
) -> ValidationReport:
    """Validate COCO JSON structure, IDs, foreign keys, geometry, and segmentations."""
    errors: list[str] = []
    warnings: list[str] = []

    for required_key in ("images", "annotations", "categories"):
        if required_key not in coco_data or not isinstance(coco_data[required_key], list):
            errors.append(f"Missing or invalid top-level list key: '{required_key}'")

    if errors:
        return ValidationReport(is_valid=False, errors=errors, warnings=warnings)

    categories = coco_data["categories"]
    images = coco_data["images"]
    annotations = coco_data["annotations"]

    cat_map: dict[int, str] = {}
    for idx, cat in enumerate(categories):
        if "id" not in cat or "name" not in cat:
            errors.append(f"Category at index {idx} missing 'id' or 'name'")
            continue
        cid = cat["id"]
        if not isinstance(cid, int) or cid <= 0:
            errors.append(f"Category '{cat.get('name')}' has non-positive integer id: {cid}")
        elif cid in cat_map:
            errors.append(f"Duplicate category_id detected: {cid}")
        else:
            cat_map[cid] = str(cat["name"])

    img_map: dict[int, dict[str, Any]] = {}
    seen_filenames: set[str] = set()
    img_root = Path(images_dir) if images_dir is not None else None

    for idx, img in enumerate(images):
        for req in ("id", "file_name", "width", "height"):
            if req not in img:
                errors.append(f"Image at index {idx} missing '{req}'")
        if "id" not in img:
            continue
        iid = img["id"]
        if not isinstance(iid, int) or iid <= 0:
            errors.append(f"Image at index {idx} has invalid id: {iid}")
            continue
        if iid in img_map:
            errors.append(f"Duplicate image_id detected: {iid}")
            continue

        w = img.get("width", 0)
        h = img.get("height", 0)
        if not isinstance(w, (int, float)) or not isinstance(h, (int, float)) or w <= 0 or h <= 0:
            errors.append(f"Image {iid} has invalid dimensions: width={w}, height={h}")

        fname = str(img.get("file_name", ""))
        if fname in seen_filenames:
            warnings.append(f"Duplicate file_name '{fname}' in images list")
        seen_filenames.add(fname)

        if img_root is not None and fname:
            full_path = img_root / fname
            if not full_path.exists():
                errors.append(f"Image {iid} references missing file: {full_path}")

        img_map[iid] = img

    seen_ann_ids: set[int] = set()
    cat_counts: Counter[str] = Counter()
    imgs_with_anns: set[int] = set()

    for idx, ann in enumerate(annotations):
        for req in ("id", "image_id", "category_id", "bbox", "area", "iscrowd"):
            if req not in ann:
                errors.append(f"Annotation at index {idx} missing required field '{req}'")
        if "id" not in ann:
            continue

        aid = ann["id"]
        if not isinstance(aid, int) or aid <= 0:
            errors.append(f"Annotation at index {idx} has invalid id: {aid}")
        elif aid in seen_ann_ids:
            errors.append(f"Duplicate annotation_id detected: {aid}")
        else:
            seen_ann_ids.add(aid)

        iid = ann.get("image_id")
        if iid not in img_map:
            errors.append(f"Annotation {aid} references unknown image_id={iid}")
            continue
        imgs_with_anns.add(iid)

        cid = ann.get("category_id")
        if cid not in cat_map:
            errors.append(f"Annotation {aid} references unknown category_id={cid}")
        else:
            cat_counts[cat_map[cid]] += 1

        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            errors.append(f"Annotation {aid} bbox must be [x, y, w, h], got {bbox}")
            continue

        try:
            x, y, bw, bh = [float(v) for v in bbox]
        except (TypeError, ValueError):
            errors.append(f"Annotation {aid} bbox contains non-numeric values: {bbox}")
            continue

        if any(math.isnan(v) or math.isinf(v) for v in (x, y, bw, bh)):
            errors.append(f"Annotation {aid} bbox contains NaN/Inf: {bbox}")
            continue

        img_w = float(img_map[iid].get("width", 0))
        img_h = float(img_map[iid].get("height", 0))

        if bw <= 0 or bh <= 0:
            errors.append(f"Annotation {aid} has non-positive bbox size: w={bw}, h={bh}")
        if x < -geometry_tolerance or y < -geometry_tolerance:
            errors.append(f"Annotation {aid} bbox top-left out of bounds: ({x}, {y})")
        if x + bw > img_w + geometry_tolerance or y + bh > img_h + geometry_tolerance:
            errors.append(
                f"Annotation {aid} bbox exceeds image bounds ({img_w}x{img_h}): "
                f"[{x}, {y}, {bw}, {bh}]"
            )

        area = ann.get("area")
        if not isinstance(area, (int, float)) or math.isnan(area) or area <= 0:
            errors.append(f"Annotation {aid} has invalid area: {area}")
        elif area > (bw * bh) * 1.05 + 1e-3:
            warnings.append(
                f"Annotation {aid} area ({area:.1f}) exceeds bbox area ({bw * bh:.1f})"
            )

        iscrowd = ann.get("iscrowd")
        if iscrowd not in (0, 1):
            errors.append(f"Annotation {aid} has invalid iscrowd={iscrowd} (must be 0 or 1)")

        if "segmentation" in ann and ann["segmentation"]:
            seg = ann["segmentation"]
            if iscrowd == 0:
                if not isinstance(seg, list):
                    errors.append(f"Annotation {aid} segmentation must be list of polygons")
                else:
                    for p_idx, poly in enumerate(seg):
                        if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                            errors.append(
                                f"Annotation {aid} polygon {p_idx} invalid length ({len(poly) if isinstance(poly, list) else type(poly)})"
                            )

    unannotated = len(img_map) - len(imgs_with_anns)
    if unannotated > 0:
        warnings.append(f"{unannotated} images have 0 annotations")

    return ValidationReport(
        is_valid=len(errors) == 0,
        num_images=len(img_map),
        num_annotations=len(annotations),
        num_categories=len(cat_map),
        errors=errors,
        warnings=warnings,
        category_counts=dict(cat_counts),
    )


def load_coco_json(path: str | Path) -> dict[str, Any]:
    """Load a COCO JSON file from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_coco_json(coco_data: dict[str, Any], path: str | Path) -> Path:
    """Write a COCO JSON dictionary cleanly to disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(coco_data, f, indent=2)
    return out_path


def split_coco_dataset(
    coco_data: dict[str, Any],
    train_ratio: float = 0.8,
    seed: int = 42,
    group_key_by_image_id: dict[int, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split a COCO dataset into train/val subsets without image or near-duplicate leakage.

    Images sharing the same `group_key_by_image_id` (e.g., perceptual hash cluster)
    are assigned together to the same split. Splits are stratified by each image's
    rarest/primary category to keep validation class coverage balanced.
    """
    rng = random.Random(seed)
    images = coco_data["images"]
    annotations = coco_data["annotations"]

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    cat_freq: Counter[int] = Counter()
    for ann in annotations:
        anns_by_img[ann["image_id"]].append(ann)
        cat_freq[ann["category_id"]] += 1

    # Group images to prevent duplicate leakage
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for img in images:
        gid = (
            group_key_by_image_id.get(img["id"], f"img_{img['id']}")
            if group_key_by_image_id
            else f"img_{img['id']}"
        )
        groups[gid].append(img)

    # Stratify groups by rarest category present in the group
    strata: dict[int, list[list[dict[str, Any]]]] = defaultdict(list)
    for grp_imgs in groups.values():
        grp_cats = [ann["category_id"] for img in grp_imgs for ann in anns_by_img[img["id"]]]
        if grp_cats:
            rarest_cat = min(grp_cats, key=lambda cid: cat_freq[cid])
        else:
            rarest_cat = -1
        strata[rarest_cat].append(grp_imgs)

    train_img_ids: set[int] = set()
    val_img_ids: set[int] = set()

    for _, grp_list in sorted(strata.items()):
        rng.shuffle(grp_list)
        total_imgs_in_stratum = sum(len(g) for g in grp_list)
        target_train = max(1, int(round(total_imgs_in_stratum * train_ratio)))
        running = 0
        for g in grp_list:
            if running < target_train or len(grp_list) == 1:
                for img in g:
                    train_img_ids.add(img["id"])
                running += len(g)
            else:
                for img in g:
                    val_img_ids.add(img["id"])

    # Ensure val has at least 1 image if dataset has >= 2 images
    if not val_img_ids and len(train_img_ids) > 1:
        moved_id = sorted(train_img_ids)[-1]
        train_img_ids.remove(moved_id)
        val_img_ids.add(moved_id)

    def _subset(selected_ids: set[int], split_name: str) -> dict[str, Any]:
        sub = copy.deepcopy(
            {
                "info": {**coco_data.get("info", {}), "split": split_name},
                "licenses": coco_data.get("licenses", []),
                "categories": coco_data["categories"],
                "images": [img for img in images if img["id"] in selected_ids],
                "annotations": [ann for ann in annotations if ann["image_id"] in selected_ids],
            }
        )
        return sub

    return _subset(train_img_ids, "train"), _subset(val_img_ids, "val")


def render_coco_sample(
    image_bgr: np.ndarray,
    annotations: list[dict[str, Any]],
    category_names: dict[int, str],
    draw_masks: bool = True,
) -> np.ndarray:
    """Draw COCO bounding boxes, labels, and optional segmentation masks on an image."""
    canvas = image_bgr.copy()
    palette = {
        1: (0, 215, 255),   # gold-yellow for robotic_arm
        2: (80, 220, 100),  # green for robotic_gripper
        3: (255, 140, 60),  # blue-orange for control_cabinet
    }
    h, w = canvas.shape[:2]

    for ann in annotations:
        cid = int(ann["category_id"])
        color = palette.get(cid, (255, 0, 255))
        label = category_names.get(cid, f"cls_{cid}")
        score = ann.get("score")
        text = f"{label} ({score:.2f})" if isinstance(score, (int, float)) else label

        if draw_masks and ann.get("segmentation"):
            mask = polygons_to_mask(ann["segmentation"], h, w)
            colored = np.zeros_like(canvas)
            colored[:, :] = color
            mask_bool = mask > 0
            canvas[mask_bool] = cv2.addWeighted(canvas, 0.65, colored, 0.35, 0)[mask_bool]

        x, y, bw, bh = [int(round(v)) for v in ann["bbox"]]
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = max(y - 6, th + 4)
        cv2.rectangle(canvas, (x, ty - th - 4), (x + tw + 6, ty + 2), color, -1)
        cv2.putText(canvas, text, (x + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate COCO JSON and optionally create train/val splits.")
    parser.add_argument("--coco", type=str, default=None, help="Path to COCO JSON file.")
    parser.add_argument("--images-dir", type=str, default=None, help="Directory containing raw images.")
    parser.add_argument("--split", action="store_true", help="Also write train/val splits.")
    args = parser.parse_args()

    cfg = load_config()
    coco_path = resolve_path(args.coco or cfg["paths"]["annotations_file"])
    images_dir = resolve_path(args.images_dir or cfg["paths"]["raw_dir"])

    coco_data = load_coco_json(coco_path)
    report = validate_coco_dataset(coco_data, images_dir=images_dir)
    LOGGER.info("Validation valid=%s | images=%d | annotations=%d | categories=%d",
                report.is_valid, report.num_images, report.num_annotations, report.num_categories)
    LOGGER.info("Category counts: %s", report.category_counts)
    for warn in report.warnings:
        LOGGER.warning("Warning: %s", warn)
    for err in report.errors:
        LOGGER.error("Error: %s", err)

    if not report.is_valid:
        raise SystemExit(1)

    if args.split:
        train_data, val_data = split_coco_dataset(
            coco_data,
            train_ratio=float(cfg["preprocessing"]["train_val_split_ratio"]),
            seed=int(cfg["seed"]),
        )
        train_path = save_coco_json(train_data, resolve_path(cfg["paths"]["train_split_file"]))
        val_path = save_coco_json(val_data, resolve_path(cfg["paths"]["val_split_file"]))
        LOGGER.info("Saved splits -> train=%s (%d imgs), val=%s (%d imgs)",
                    train_path, len(train_data["images"]), val_path, len(val_data["images"]))


if __name__ == "__main__":
    main()
