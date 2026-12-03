"""Automated tests for OpenCV geometric preprocessing and bounding-box/mask consistency."""

from __future__ import annotations

import numpy as np

from src.preprocessing import (
    OpenCVPreprocessor,
    PreprocessConfig,
    apply_affine_transform,
    apply_horizontal_flip,
    denormalize_image,
    resize_with_letterbox,
)


def test_resize_with_letterbox_preserves_box_and_mask() -> None:
    img = np.zeros((200, 400, 3), dtype=np.uint8)
    boxes = np.array([[100.0, 50.0, 200.0, 100.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)
    mask = np.zeros((200, 400), dtype=np.uint8)
    mask[50:150, 100:300] = 1

    out_img, out_boxes, out_labels, out_masks, meta = resize_with_letterbox(
        img, boxes, labels, target_size=(320, 320), masks=[mask]
    )
    assert out_img.shape == (320, 320, 3)
    assert meta["scale"] == 320.0 / 400.0
    # x: 100 * 0.8 + 0 = 80, y: 50 * 0.8 + 80 = 120, w: 160, h: 80
    np.testing.assert_allclose(out_boxes[0], [80.0, 120.0, 160.0, 80.0], atol=1e-3)
    assert out_masks[0].shape == (320, 320)
    ys, xs = np.where(out_masks[0] > 0)
    assert abs(xs.min() - 80) <= 1 and abs(ys.min() - 120) <= 1


def test_horizontal_flip_updates_box_and_mask() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    boxes = np.array([[20.0, 10.0, 40.0, 50.0]], dtype=np.float32)
    labels = np.array([1], dtype=np.int64)
    mask = np.zeros((100, 200), dtype=np.uint8)
    mask[10:60, 20:60] = 1

    f_img, f_boxes, f_labels, f_masks = apply_horizontal_flip(img, boxes, labels, [mask])
    assert f_img.shape == (100, 200, 3)
    # x_new = 200 - (20 + 40) = 140
    np.testing.assert_allclose(f_boxes[0], [140.0, 10.0, 40.0, 50.0], atol=1e-4)
    ys, xs = np.where(f_masks[0] > 0)
    assert xs.min() == 140 and xs.max() == 179


def test_affine_translation_and_rotation_matches_mask_bounds() -> None:
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    boxes = np.array([[60.0, 60.0, 80.0, 80.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[60:140, 60:140] = 1

    # Pure translation (+20, -10)
    _, t_boxes, _, t_masks, _ = apply_affine_transform(
        img, boxes, labels, angle_deg=0.0, translate_xy=(20.0, -10.0), scale=1.0, masks=[mask]
    )
    np.testing.assert_allclose(t_boxes[0], [80.0, 50.0, 80.0, 80.0], atol=1.5)
    ys, xs = np.where(t_masks[0] > 0)
    assert abs(xs.min() - 80) <= 1 and abs(ys.min() - 50) <= 1

    # Rotation +15 deg keeps box tightly bounding warped mask
    _, r_boxes, _, r_masks, _ = apply_affine_transform(
        img, boxes, labels, angle_deg=15.0, translate_xy=(0.0, 0.0), scale=1.0, masks=[mask]
    )
    assert len(r_boxes) == 1
    ry, rx = np.where(r_masks[0] > 0)
    bx, by, bw, bh = r_boxes[0]
    assert rx.min() >= bx - 1.0 and rx.max() <= bx + bw + 1.0
    assert ry.min() >= by - 1.0 and ry.max() <= by + bh + 1.0


def test_preprocessor_normalization_and_denormalization() -> None:
    cfg = PreprocessConfig(image_size=(160, 160))
    pre = OpenCVPreprocessor(cfg, train=False)
    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    boxes = np.array([[20.0, 20.0, 50.0, 40.0]], dtype=np.float32)
    labels = np.array([0], dtype=np.int64)

    norm, out_boxes, out_labels, _, _ = pre(img, boxes, labels)
    assert norm.shape == (3, 160, 160)
    assert norm.dtype == np.float32
    assert len(out_boxes) == 1 and len(out_labels) == 1
    restored = denormalize_image(norm)
    assert restored.shape == (160, 160, 3)
    assert restored.dtype == np.uint8
