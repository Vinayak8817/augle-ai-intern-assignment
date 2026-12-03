"""Automated tests for Phase 3 Python auditing tools and FAISS RAG retrieval/tool calling."""

from __future__ import annotations

import json
from pathlib import Path

from src.coco_utils import build_coco_shell, save_coco_json
from src.llm_auditor import AgenticDataAuditor
from src.tools import (
    analyze_class_distribution,
    analyze_training_metrics,
    audit_annotation_quality,
    compute_bbox_statistics_and_outliers,
    execute_tool_call,
    parse_coco_summary,
)


def _setup_synthetic_project(tmp_path: Path) -> dict:
    cats = [
        {"id": 1, "name": "robotic_arm", "supercategory": "industrial_equipment"},
        {"id": 2, "name": "robotic_gripper", "supercategory": "industrial_equipment"},
    ]
    coco = build_coco_shell(cats, "audit test")
    coco["images"] = [
        {"id": 1, "file_name": "img_1.jpg", "width": 1000, "height": 1000},
        {"id": 2, "file_name": "img_2.jpg", "width": 1000, "height": 1000},
    ]
    coco["annotations"] = [
        {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100, 100, 500, 600], "area": 300000, "segmentation": [], "iscrowd": 0, "score": 0.88},
        {"id": 2, "image_id": 1, "category_id": 1, "bbox": [105, 105, 495, 595], "area": 294525, "segmentation": [], "iscrowd": 0, "score": 0.30},
        {"id": 3, "image_id": 2, "category_id": 2, "bbox": [10, 10, 15, 15], "area": 225, "segmentation": [], "iscrowd": 0, "score": 0.65},
    ]
    coco_path = save_coco_json(coco, tmp_path / "instances.json")
    split_path = save_coco_json(coco, tmp_path / "split.json")

    metrics = {
        "device": "cpu",
        "architecture": {"model_name": "RoboticArmDetector", "total_parameters": 12345},
        "training_config": {"epochs_completed": 5, "early_stopped": False, "best_epoch": 4, "best_val_loss": 1.25, "total_training_time_sec": 12.0},
        "best_epoch_metrics": {"epoch": 4, "val_loss": 1.25, "val_mAP50": 0.62, "val_mean_iou": 0.58},
        "final_epoch_metrics": {"epoch": 5, "train_loss": 0.98, "val_loss": 1.30, "val_mAP50": 0.60, "val_mean_iou": 0.56, "lr": 0.0001},
        "history": [
            {"epoch": 1, "train_loss": 2.5, "val_loss": 2.4, "val_mAP50": 0.1, "val_mean_iou": 0.2, "lr": 0.001},
            {"epoch": 5, "train_loss": 0.98, "val_loss": 1.30, "val_mAP50": 0.60, "val_mean_iou": 0.56, "lr": 0.0001},
        ],
    }
    metrics_path = tmp_path / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    return {
        "seed": 42,
        "paths": {
            "raw_dir": str(tmp_path / "missing_raw"),
            "annotations_file": str(coco_path),
            "audit_metadata_file": str(tmp_path / "missing_audit.json"),
            "train_split_file": str(split_path),
            "val_split_file": str(split_path),
            "training_metrics_file": str(metrics_path),
            "vector_store_dir": str(tmp_path / "vector_store"),
        },
        "auditor": {
            "embedding_model": "hashing-fallback",
            "top_k_retrieval": 4,
            "small_box_area_ratio_threshold": 0.005,
            "small_box_pixel_threshold": 400.0,
            "duplicate_iou_threshold": 0.75,
            "low_confidence_threshold": 0.35,
        },
    }


def test_python_auditing_tools(tmp_path: Path) -> None:
    cfg = _setup_synthetic_project(tmp_path)
    coco_path = cfg["paths"]["annotations_file"]

    summary = parse_coco_summary(coco_path)
    assert summary["total_images"] == 2
    assert summary["total_annotations"] == 3

    dist = analyze_class_distribution(coco_path)
    assert dist["highest_category"] == "robotic_arm"
    assert dist["highest_count"] == 2

    bbox_stats = compute_bbox_statistics_and_outliers(coco_path, small_area_ratio_threshold=0.005, small_pixel_threshold=400.0)
    assert bbox_stats["suspiciously_small_count"] == 1
    assert bbox_stats["suspiciously_small_samples"][0]["annotation_id"] == 3

    qual = audit_annotation_quality(coco_path)
    assert qual["duplicate_overlap_count"] == 1
    assert qual["low_confidence_count"] == 1

    tm = analyze_training_metrics(cfg["paths"]["training_metrics_file"])
    assert tm["final_epoch_metrics"]["train_loss"] == 0.98

    raw_json = execute_tool_call("unknown_tool", {})
    assert "error" in json.loads(raw_json)


def test_rag_auditor_retrieval_and_tool_calling(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    cfg = _setup_synthetic_project(tmp_path)
    auditor = AgenticDataAuditor(cfg=cfg, rebuild_index=True)

    res1 = auditor.ask("How many images are present in the dataset?")
    assert "parse_coco_summary" in [t["tool"] for t in res1["tool_calls"]]
    assert "2 images" in res1["answer"]
    assert len(res1["retrieved_chunks"]) > 0

    res2 = auditor.ask("What was the training loss during the final epoch?")
    assert "analyze_training_metrics" in [t["tool"] for t in res2["tool_calls"]]
    assert "0.98" in res2["answer"]
