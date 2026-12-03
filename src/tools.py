"""Phase 3: Custom Python auditing tools for COCO JSON inspection and training metric analysis."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.coco_utils import load_coco_json, validate_coco_dataset
from src.utils import load_config, resolve_path


def _load_coco_and_audit(
    coco_path: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    cfg = load_config()
    c_path = resolve_path(coco_path or cfg["paths"]["annotations_file"])
    a_path = resolve_path(audit_path or cfg["paths"]["audit_metadata_file"])
    coco = load_coco_json(c_path)
    audit = json.loads(a_path.read_text(encoding="utf-8")) if a_path.exists() else None
    return coco, audit


def parse_coco_summary(coco_path: str | Path | None = None) -> dict[str, Any]:
    """Parse COCO JSON and return overall image, annotation, category, and validation counts."""
    cfg = load_config()
    c_path = resolve_path(coco_path or cfg["paths"]["annotations_file"])
    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    coco = load_coco_json(c_path)
    report = validate_coco_dataset(coco, images_dir=raw_dir if raw_dir.exists() else None)

    anns_per_img = Counter(int(a["image_id"]) for a in coco["annotations"])
    imgs_with_zero = [im["file_name"] for im in coco["images"] if anns_per_img[int(im["id"])] == 0]
    avg_anns = len(coco["annotations"]) / max(len(coco["images"]), 1)

    return {
        "coco_file": str(c_path),
        "total_images": len(coco["images"]),
        "total_annotations": len(coco["annotations"]),
        "total_categories": len(coco["categories"]),
        "categories": [c["name"] for c in coco["categories"]],
        "avg_annotations_per_image": round(avg_anns, 3),
        "images_with_zero_annotations": len(imgs_with_zero),
        "schema_valid": report.is_valid,
        "schema_errors": report.errors[:10],
        "schema_warnings": report.warnings[:10],
    }


def analyze_class_distribution(coco_path: str | Path | None = None) -> dict[str, Any]:
    """Compute per-category annotation counts, shares, and imbalance metrics."""
    coco, _ = _load_coco_and_audit(coco_path)
    cat_names = {int(c["id"]): str(c["name"]) for c in coco["categories"]}
    counts: Counter[str] = Counter({name: 0 for name in cat_names.values()})

    for ann in coco["annotations"]:
        cname = cat_names.get(int(ann["category_id"]), f"unknown_{ann['category_id']}")
        counts[cname] += 1

    total = sum(counts.values())
    sorted_counts = counts.most_common()
    highest_cat, highest_cnt = sorted_counts[0] if sorted_counts else ("none", 0)
    non_zero = [c for _, c in sorted_counts if c > 0]
    imbalance_ratio = round(highest_cnt / min(non_zero), 3) if len(non_zero) >= 2 else (1.0 if non_zero else 0.0)

    # Normalized Shannon entropy in [0, 1] (1.0 = perfectly balanced)
    entropy = 0.0
    if total > 0 and len(counts) > 1:
        for cnt in counts.values():
            if cnt > 0:
                p = cnt / total
                entropy -= p * math.log2(p)
        normalized_entropy = round(entropy / math.log2(len(counts)), 4)
    else:
        normalized_entropy = 1.0 if total > 0 else 0.0

    is_balanced = imbalance_ratio <= 2.0 and normalized_entropy >= 0.85

    distribution = [
        {
            "category": name,
            "count": cnt,
            "percentage": round((cnt / total) * 100.0, 2) if total > 0 else 0.0,
        }
        for name, cnt in sorted_counts
    ]

    return {
        "total_annotations": total,
        "highest_category": highest_cat,
        "highest_count": highest_cnt,
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "normalized_entropy": normalized_entropy,
        "is_balanced": is_balanced,
        "distribution": distribution,
    }


def compute_bbox_statistics_and_outliers(
    coco_path: str | Path | None = None,
    small_area_ratio_threshold: float | None = None,
    small_pixel_threshold: float | None = None,
) -> dict[str, Any]:
    """Compute bounding-box areas, aspect ratios, and flag suspiciously small or extreme boxes."""
    cfg = load_config()
    small_ratio = float(small_area_ratio_threshold or cfg["auditor"]["small_box_area_ratio_threshold"])
    small_px = float(small_pixel_threshold or cfg["auditor"]["small_box_pixel_threshold"])

    coco, _ = _load_coco_and_audit(coco_path)
    img_lookup = {int(im["id"]): im for im in coco["images"]}
    cat_lookup = {int(c["id"]): str(c["name"]) for c in coco["categories"]}

    areas: list[float] = []
    rel_areas: list[float] = []
    aspect_ratios: list[float] = []
    suspiciously_small: list[dict[str, Any]] = []
    suspiciously_large: list[dict[str, Any]] = []
    extreme_aspect: list[dict[str, Any]] = []

    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        im = img_lookup.get(iid, {})
        img_w = max(float(im.get("width", 1)), 1.0)
        img_h = max(float(im.get("height", 1)), 1.0)
        img_area = img_w * img_h

        x, y, bw, bh = [float(v) for v in ann["bbox"]]
        bbox_area = bw * bh
        rel_area = bbox_area / img_area
        aspect = max(bw / max(bh, 1e-6), bh / max(bw, 1e-6))

        areas.append(bbox_area)
        rel_areas.append(rel_area)
        aspect_ratios.append(aspect)

        entry = {
            "annotation_id": int(ann["id"]),
            "image_id": iid,
            "file_name": im.get("file_name", ""),
            "category": cat_lookup.get(int(ann["category_id"]), "unknown"),
            "bbox": [round(x, 1), round(y, 1), round(bw, 1), round(bh, 1)],
            "bbox_area_px": round(bbox_area, 2),
            "relative_area_pct": round(rel_area * 100.0, 4),
            "aspect_ratio": round(aspect, 2),
        }

        if bbox_area < small_px or rel_area < small_ratio:
            suspiciously_small.append(entry)
        if rel_area > 0.92:
            suspiciously_large.append(entry)
        if aspect > 8.0:
            extreme_aspect.append(entry)

    areas_sorted = sorted(areas)
    n = len(areas_sorted)

    return {
        "total_boxes": n,
        "thresholds": {
            "small_pixel_threshold": small_px,
            "small_area_ratio_threshold": small_ratio,
        },
        "area_px_stats": {
            "min": round(areas_sorted[0], 2) if n else 0.0,
            "median": round(areas_sorted[n // 2], 2) if n else 0.0,
            "mean": round(sum(areas_sorted) / n, 2) if n else 0.0,
            "max": round(areas_sorted[-1], 2) if n else 0.0,
        },
        "relative_area_pct_stats": {
            "min": round(min(rel_areas) * 100.0, 4) if n else 0.0,
            "mean": round((sum(rel_areas) / n) * 100.0, 3) if n else 0.0,
            "max": round(max(rel_areas) * 100.0, 3) if n else 0.0,
        },
        "suspiciously_small_count": len(suspiciously_small),
        "suspiciously_small_samples": sorted(suspiciously_small, key=lambda d: d["relative_area_pct"])[:10],
        "suspiciously_large_count": len(suspiciously_large),
        "suspiciously_large_samples": suspiciously_large[:10],
        "extreme_aspect_ratio_count": len(extreme_aspect),
        "extreme_aspect_ratio_samples": extreme_aspect[:10],
    }


def _box_iou_xywh(b1: list[float], b2: list[float]) -> float:
    x1_a, y1_a, w_a, h_a = b1
    x2_a, y2_a = x1_a + w_a, y1_a + h_a
    x1_b, y1_b, w_b, h_b = b2
    x2_b, y2_b = x1_b + w_b, y1_b + h_b

    ix1 = max(x1_a, x1_b)
    iy1 = max(y1_a, y1_b)
    ix2 = min(x2_a, x2_b)
    iy2 = min(y2_a, y2_b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = max(w_a * h_a + w_b * h_b - inter, 1e-6)
    return inter / union


def audit_annotation_quality(
    coco_path: str | Path | None = None,
    audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Audit COCO annotations for potential errors: duplicate overlaps, low confidence, zero-box images, geometry."""
    cfg = load_config()
    dup_iou = float(cfg["auditor"]["duplicate_iou_threshold"])
    low_conf_thresh = float(cfg["auditor"]["low_confidence_threshold"])

    coco, audit = _load_coco_and_audit(coco_path, audit_path)
    img_lookup = {int(im["id"]): im for im in coco["images"]}
    cat_lookup = {int(c["id"]): str(c["name"]) for c in coco["categories"]}

    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    low_conf_anns: list[dict[str, Any]] = []
    missing_seg_count = 0

    for ann in coco["annotations"]:
        iid = int(ann["image_id"])
        anns_by_img[iid].append(ann)
        if not ann.get("segmentation"):
            missing_seg_count += 1
        score = ann.get("score")
        if isinstance(score, (int, float)) and float(score) < low_conf_thresh:
            low_conf_anns.append(
                {
                    "annotation_id": int(ann["id"]),
                    "file_name": img_lookup.get(iid, {}).get("file_name", ""),
                    "category": cat_lookup.get(int(ann["category_id"]), "unknown"),
                    "confidence": round(float(score), 4),
                }
            )

    overlapping_duplicates: list[dict[str, Any]] = []
    for iid, img_anns in anns_by_img.items():
        for i in range(len(img_anns)):
            for j in range(i + 1, len(img_anns)):
                a1, a2 = img_anns[i], img_anns[j]
                if a1["category_id"] == a2["category_id"]:
                    iou = _box_iou_xywh(a1["bbox"], a2["bbox"])
                    if iou >= dup_iou:
                        overlapping_duplicates.append(
                            {
                                "image_id": iid,
                                "file_name": img_lookup.get(iid, {}).get("file_name", ""),
                                "ann_id_1": int(a1["id"]),
                                "ann_id_2": int(a2["id"]),
                                "category": cat_lookup.get(int(a1["category_id"]), "unknown"),
                                "iou": round(iou, 3),
                            }
                        )

    bbox_audit = compute_bbox_statistics_and_outliers(coco_path)
    images_without_anns = [im["file_name"] for im in coco["images"] if len(anns_by_img[int(im["id"])]) == 0]

    return {
        "total_images": len(coco["images"]),
        "total_annotations": len(coco["annotations"]),
        "images_with_zero_annotations": len(images_without_anns),
        "missing_segmentation_count": missing_seg_count,
        "low_confidence_threshold": low_conf_thresh,
        "low_confidence_count": len(low_conf_anns),
        "low_confidence_samples": sorted(low_conf_anns, key=lambda d: d["confidence"])[:10],
        "duplicate_overlap_count": len(overlapping_duplicates),
        "duplicate_overlap_samples": overlapping_duplicates[:10],
        "suspiciously_small_count": bbox_audit["suspiciously_small_count"],
        "suspiciously_large_count": bbox_audit["suspiciously_large_count"],
        "extreme_aspect_ratio_count": bbox_audit["extreme_aspect_ratio_count"],
        "auto_annotation_model": audit.get("grounding_dino_model") if audit else "unknown",
    }


def analyze_training_metrics(metrics_path: str | Path | None = None) -> dict[str, Any]:
    """Analyze Phase 2 training history JSON: final epoch losses, best epoch, convergence, overfitting."""
    cfg = load_config()
    m_path = resolve_path(metrics_path or cfg["paths"]["training_metrics_file"])
    if not m_path.exists():
        return {"error": f"Training metrics file not found at {m_path}"}

    data = json.loads(m_path.read_text(encoding="utf-8"))
    history = data.get("history", [])
    if not history:
        return {"error": "Training history is empty."}

    first_ep = history[0]
    final_ep = history[-1]
    best_ep = data.get("best_epoch_metrics", {})
    tcfg = data.get("training_config", {})

    train_drop = round(first_ep["train_loss"] - final_ep["train_loss"], 4)
    val_drop = round(first_ep["val_loss"] - final_ep["val_loss"], 4)
    generalization_gap = round(final_ep["val_loss"] - final_ep["train_loss"], 4)

    return {
        "device": data.get("device"),
        "architecture": data.get("architecture", {}),
        "epochs_completed": tcfg.get("epochs_completed", len(history)),
        "early_stopped": tcfg.get("early_stopped", False),
        "best_epoch": tcfg.get("best_epoch"),
        "best_val_loss": tcfg.get("best_val_loss"),
        "final_epoch_metrics": final_ep,
        "best_epoch_metrics": best_ep,
        "train_loss_reduction": train_drop,
        "val_loss_reduction": val_drop,
        "final_generalization_gap": generalization_gap,
        "total_training_time_sec": tcfg.get("total_training_time_sec"),
    }


# Registry and OpenAI/Gemini compatible JSON schemas for LLM function calling
TOOL_REGISTRY = {
    "parse_coco_summary": parse_coco_summary,
    "analyze_class_distribution": analyze_class_distribution,
    "compute_bbox_statistics_and_outliers": compute_bbox_statistics_and_outliers,
    "audit_annotation_quality": audit_annotation_quality,
    "analyze_training_metrics": analyze_training_metrics,
}

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "parse_coco_summary",
            "description": "Parse the COCO JSON dataset to get exact image count, annotation count, categories, and schema validation status.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_class_distribution",
            "description": "Compute exact category annotation counts, percentages, highest-count class, imbalance ratio, and Shannon entropy balance check.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compute_bbox_statistics_and_outliers",
            "description": "Compute COCO bounding-box areas, relative image area percentages, and detect suspiciously small, suspiciously large, or extreme aspect-ratio bounding boxes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "small_area_ratio_threshold": {
                        "type": "number",
                        "description": "Optional relative image area threshold (e.g. 0.005 for 0.5%) below which boxes are flagged as suspiciously small.",
                    },
                    "small_pixel_threshold": {
                        "type": "number",
                        "description": "Optional pixel area threshold (e.g. 400.0) below which boxes are flagged as suspiciously small.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_annotation_quality",
            "description": "Audit annotation health for potential errors including duplicate overlapping boxes, low-confidence auto-annotations, missing segmentations, and geometry outliers.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_training_metrics",
            "description": "Analyze Phase 2 PyTorch training logs and metrics JSON including final epoch training/validation loss, best checkpoint epoch, mAP@0.5, mean IoU, and convergence.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def execute_tool_call(tool_name: str, arguments: dict[str, Any] | None = None) -> str:
    """Safely dispatch a named Python auditing tool and return JSON-serialized output."""
    if tool_name not in TOOL_REGISTRY:
        return json.dumps({"error": f"Unknown tool '{tool_name}'"})
    fn = TOOL_REGISTRY[tool_name]
    kwargs = arguments or {}
    try:
        result = fn(**kwargs)
        return json.dumps(result, indent=2)
    except Exception as exc:
        return json.dumps({"error": f"Tool '{tool_name}' failed: {exc}"})
