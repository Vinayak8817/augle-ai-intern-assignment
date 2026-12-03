"""OpenCV geometric and photometric preprocessing with mathematically consistent box & mask transforms."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    """Configuration for deterministic and stochastic OpenCV preprocessing."""

    image_size: tuple[int, int] = (320, 320)  # (height, width)
    normalize_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    rotation_degrees: float = 15.0
    translate_fraction: float = 0.08
    scale_range: tuple[float, float] = (0.9, 1.1)
    shear_degrees: float = 5.0
    horizontal_flip_prob: float = 0.5
    brightness_delta: float = 0.15
    contrast_range: tuple[float, float] = (0.85, 1.15)
    min_box_visibility: float = 0.25
    min_box_side_px: float = 4.0

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "PreprocessConfig":
        aug = cfg.get("augmentation", {})
        img_sz = tuple(cfg.get("image_size", [320, 320]))
        return cls(
            image_size=(int(img_sz[0]), int(img_sz[1])),
            normalize_mean=tuple(float(v) for v in cfg.get("normalize_mean", [0.485, 0.456, 0.406])),
            normalize_std=tuple(float(v) for v in cfg.get("normalize_std", [0.229, 0.224, 0.225])),
            rotation_degrees=float(aug.get("rotation_degrees", 15.0)),
            translate_fraction=float(aug.get("translate_fraction", 0.08)),
            scale_range=tuple(float(v) for v in aug.get("scale_range", [0.9, 1.1])),
            shear_degrees=float(aug.get("shear_degrees", 5.0)),
            horizontal_flip_prob=float(aug.get("horizontal_flip_prob", 0.5)),
            brightness_delta=float(aug.get("brightness_delta", 0.15)),
            contrast_range=tuple(float(v) for v in aug.get("contrast_range", [0.85, 1.15])),
            min_box_visibility=float(aug.get("min_box_visibility", 0.25)),
            min_box_side_px=float(aug.get("min_box_side_px", 4.0)),
        )


@dataclass
class SampleAnnotations:
    """Container holding bounding boxes (COCO xywh), class labels, and optional binary masks."""

    boxes: np.ndarray  # shape (N, 4), float32, [x, y, w, h]
    labels: np.ndarray  # shape (N,), int64
    masks: list[np.ndarray] = field(default_factory=list)  # list of (H, W) uint8 arrays


def resize_with_letterbox(
    image_bgr: np.ndarray,
    boxes_xywh: np.ndarray,
    labels: np.ndarray,
    target_size: tuple[int, int],
    masks: list[np.ndarray] | None = None,
    pad_value: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], dict[str, float]]:
    """Resize an image while preserving aspect ratio via symmetric padding.

    Updates COCO bounding boxes `[x, y, w, h]` and optional binary masks identically.
    """
    orig_h, orig_w = image_bgr.shape[:2]
    target_h, target_w = int(target_size[0]), int(target_size[1])

    scale = min(target_w / max(orig_w, 1), target_h / max(orig_h, 1))
    resized_w = int(round(orig_w * scale))
    resized_h = int(round(orig_h * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_img = cv2.resize(image_bgr, (resized_w, resized_h), interpolation=interp)

    pad_w = target_w - resized_w
    pad_h = target_h - resized_h
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top

    canvas = cv2.copyMakeBorder(
        resized_img,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=pad_value,
    )

    out_boxes = boxes_xywh.astype(np.float32).copy()
    if len(out_boxes) > 0:
        out_boxes[:, 0] = out_boxes[:, 0] * scale + pad_left
        out_boxes[:, 1] = out_boxes[:, 1] * scale + pad_top
        out_boxes[:, 2] = out_boxes[:, 2] * scale
        out_boxes[:, 3] = out_boxes[:, 3] * scale

    out_masks: list[np.ndarray] = []
    if masks:
        for m in masks:
            m_resized = cv2.resize(m.astype(np.uint8), (resized_w, resized_h), interpolation=cv2.INTER_NEAREST)
            m_padded = cv2.copyMakeBorder(
                m_resized,
                pad_top,
                pad_bottom,
                pad_left,
                pad_right,
                borderType=cv2.BORDER_CONSTANT,
                value=0,
            )
            out_masks.append(m_padded)

    meta = {
        "scale": float(scale),
        "pad_left": float(pad_left),
        "pad_top": float(pad_top),
        "orig_w": float(orig_w),
        "orig_h": float(orig_h),
    }
    return canvas, out_boxes, labels.copy(), out_masks, meta


def build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    translate_xy: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    shear_deg: float = 0.0,
) -> np.ndarray:
    """Construct a 2x3 OpenCV affine matrix centered at (width/2, height/2)."""
    cx = width / 2.0
    cy = height / 2.0
    tx, ty = float(translate_xy[0]), float(translate_xy[1])

    t_to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    rad = math.radians(angle_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    rot_scale = np.array(
        [[scale * cos_a, -scale * sin_a, 0.0], [scale * sin_a, scale * cos_a, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    shear_tan = math.tan(math.radians(shear_deg))
    shear_mat = np.array([[1.0, shear_tan, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    t_back = np.array([[1.0, 0.0, cx + tx], [0.0, 1.0, cy + ty], [0.0, 0.0, 1.0]], dtype=np.float64)

    full = t_back @ rot_scale @ shear_mat @ t_to_origin
    return full[:2, :].astype(np.float32)


def transform_boxes_affine(
    boxes_xywh: np.ndarray,
    affine_matrix: np.ndarray,
    out_width: int,
    out_height: int,
    labels: np.ndarray,
    warped_masks: list[np.ndarray] | None = None,
    min_visibility: float = 0.25,
    min_side_px: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Transform COCO `[x, y, w, h]` boxes by an affine matrix and filter clipped boxes.

    Transforms all 4 corners of every bounding box using the exact 2x3 matrix `M`.
    When corresponding warped masks are supplied and remain non-empty, tight mask bounds
    are intersected with the corner-projected bounds to prevent diagonal box inflation.
    """
    if len(boxes_xywh) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64), []

    mat = affine_matrix.astype(np.float64)
    linear_det = abs(float(np.linalg.det(mat[:, :2])))

    kept_boxes: list[list[float]] = []
    kept_labels: list[int] = []
    kept_masks: list[np.ndarray] = []

    for idx, box in enumerate(boxes_xywh):
        x, y, bw, bh = [float(v) for v in box]
        if bw <= 0 or bh <= 0:
            continue

        corners = np.array(
            [
                [x, y, 1.0],
                [x + bw, y, 1.0],
                [x, y + bh, 1.0],
                [x + bw, y + bh, 1.0],
            ],
            dtype=np.float64,
        )
        warped = (mat @ corners.T).T  # shape (4, 2)
        min_x = float(np.clip(warped[:, 0].min(), 0.0, float(out_width)))
        min_y = float(np.clip(warped[:, 1].min(), 0.0, float(out_height)))
        max_x = float(np.clip(warped[:, 0].max(), 0.0, float(out_width)))
        max_y = float(np.clip(warped[:, 1].max(), 0.0, float(out_height)))

        if warped_masks and idx < len(warped_masks):
            ys, xs = np.where(warped_masks[idx] > 0)
            if len(xs) > 0 and len(ys) > 0:
                m_min_x = float(max(min_x, float(xs.min())))
                m_min_y = float(max(min_y, float(ys.min())))
                m_max_x = float(min(max_x, float(xs.max() + 1)))
                m_max_y = float(min(max_y, float(ys.max() + 1)))
                if m_max_x > m_min_x and m_max_y > m_min_y:
                    min_x, min_y, max_x, max_y = m_min_x, m_min_y, m_max_x, m_max_y

        new_w = max_x - min_x
        new_h = max_y - min_y
        if new_w < min_side_px or new_h < min_side_px:
            continue

        expected_area = max(bw * bh * max(linear_det, 1e-4), 1e-6)
        visibility = (new_w * new_h) / expected_area
        if visibility < min_visibility:
            continue

        kept_boxes.append([min_x, min_y, new_w, new_h])
        kept_labels.append(int(labels[idx]))
        if warped_masks and idx < len(warped_masks):
            kept_masks.append(warped_masks[idx])

    if not kept_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64), []

    return (
        np.array(kept_boxes, dtype=np.float32),
        np.array(kept_labels, dtype=np.int64),
        kept_masks,
    )


def apply_affine_transform(
    image_bgr: np.ndarray,
    boxes_xywh: np.ndarray,
    labels: np.ndarray,
    angle_deg: float = 0.0,
    translate_xy: tuple[float, float] = (0.0, 0.0),
    scale: float = 1.0,
    shear_deg: float = 0.0,
    masks: list[np.ndarray] | None = None,
    min_visibility: float = 0.25,
    min_side_px: float = 4.0,
    border_value: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    """Warp image, bounding boxes, and optional masks jointly with an affine transform."""
    h, w = image_bgr.shape[:2]
    mat = build_affine_matrix(
        width=w,
        height=h,
        angle_deg=angle_deg,
        translate_xy=translate_xy,
        scale=scale,
        shear_deg=shear_deg,
    )

    warped_img = cv2.warpAffine(
        image_bgr,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )

    warped_masks: list[np.ndarray] = []
    if masks:
        for m in masks:
            wm = cv2.warpAffine(
                m.astype(np.uint8),
                mat,
                (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            warped_masks.append(wm)

    new_boxes, new_labels, kept_masks = transform_boxes_affine(
        boxes_xywh=boxes_xywh,
        affine_matrix=mat,
        out_width=w,
        out_height=h,
        labels=labels,
        warped_masks=warped_masks if masks else None,
        min_visibility=min_visibility,
        min_side_px=min_side_px,
    )
    return warped_img, new_boxes, new_labels, kept_masks, mat


def apply_horizontal_flip(
    image_bgr: np.ndarray,
    boxes_xywh: np.ndarray,
    labels: np.ndarray,
    masks: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Horizontally flip image, COCO bounding boxes, and optional masks."""
    _, w = image_bgr.shape[:2]
    flipped_img = cv2.flip(image_bgr, 1)
    out_boxes = boxes_xywh.astype(np.float32).copy()
    if len(out_boxes) > 0:
        out_boxes[:, 0] = float(w) - (out_boxes[:, 0] + out_boxes[:, 2])
        out_boxes[:, 0] = np.clip(out_boxes[:, 0], 0.0, float(w))

    out_masks = [cv2.flip(m, 1) for m in masks] if masks else []
    return flipped_img, out_boxes, labels.copy(), out_masks


def apply_photometric_jitter(
    image_bgr: np.ndarray,
    brightness_delta: float = 0.15,
    contrast_range: tuple[float, float] = (0.85, 1.15),
    rng: random.Random | None = None,
) -> np.ndarray:
    """Apply random brightness/contrast adjustment in uint8 BGR space."""
    gen = rng or random
    alpha = gen.uniform(contrast_range[0], contrast_range[1])
    beta = gen.uniform(-brightness_delta, brightness_delta) * 255.0
    adjusted = cv2.convertScaleAbs(image_bgr, alpha=alpha, beta=beta)
    return adjusted


def normalize_image(
    image_bgr: np.ndarray,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert BGR uint8 image (H, W, 3) to normalized RGB float32 CHW array (3, H, W)."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    norm = (rgb - mean_arr) / std_arr
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def denormalize_image(
    tensor_chw: np.ndarray,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert normalized CHW float32 RGB image back to uint8 BGR (H, W, 3) for visualization."""
    hwc = np.transpose(tensor_chw, (1, 2, 0)).astype(np.float32)
    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip((hwc * std_arr + mean_arr) * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class OpenCVPreprocessor:
    """End-to-end OpenCV preprocessing & augmentation pipeline for COCO detection samples."""

    def __init__(self, config: PreprocessConfig, train: bool = True, seed: int | None = None) -> None:
        self.cfg = config
        self.train = train
        self.rng = random.Random(seed) if seed is not None else random.Random()

    def __call__(
        self,
        image_bgr: np.ndarray,
        boxes_xywh: np.ndarray,
        labels: np.ndarray,
        masks: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
        """Run deterministic resize/letterbox, optional train augmentations, and normalization.

        Returns:
            normalized_chw: float32 (3, H, W) RGB normalized tensor ready for PyTorch.
            boxes_xywh: float32 (N, 4) transformed COCO boxes in resized pixel coordinates.
            labels: int64 (N,) category IDs.
            masks: list of (H, W) uint8 transformed binary masks (if input masks supplied).
            vis_bgr: uint8 (H, W, 3) preprocessed BGR image for visual verification/logging.
        """
        img, boxes, lbls, mks, _ = resize_with_letterbox(
            image_bgr=image_bgr,
            boxes_xywh=boxes_xywh,
            labels=labels,
            target_size=self.cfg.image_size,
            masks=masks,
        )

        target_h, target_w = self.cfg.image_size

        if self.train:
            if self.rng.random() < self.cfg.horizontal_flip_prob:
                img, boxes, lbls, mks = apply_horizontal_flip(img, boxes, lbls, mks if masks else None)

            angle = self.rng.uniform(-self.cfg.rotation_degrees, self.cfg.rotation_degrees)
            tx = self.rng.uniform(-self.cfg.translate_fraction, self.cfg.translate_fraction) * target_w
            ty = self.rng.uniform(-self.cfg.translate_fraction, self.cfg.translate_fraction) * target_h
            scale = self.rng.uniform(self.cfg.scale_range[0], self.cfg.scale_range[1])
            shear = self.rng.uniform(-self.cfg.shear_degrees, self.cfg.shear_degrees)

            img, boxes, lbls, mks, _ = apply_affine_transform(
                image_bgr=img,
                boxes_xywh=boxes,
                labels=lbls,
                angle_deg=angle,
                translate_xy=(tx, ty),
                scale=scale,
                shear_deg=shear,
                masks=mks if masks else None,
                min_visibility=self.cfg.min_box_visibility,
                min_side_px=self.cfg.min_box_side_px,
            )

            img = apply_photometric_jitter(
                img,
                brightness_delta=self.cfg.brightness_delta,
                contrast_range=self.cfg.contrast_range,
                rng=self.rng,
            )

        normalized = normalize_image(img, mean=self.cfg.normalize_mean, std=self.cfg.normalize_std)
        return normalized, boxes, lbls, mks, img
