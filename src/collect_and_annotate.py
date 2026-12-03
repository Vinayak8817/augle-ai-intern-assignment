"""Phase 1: Playwright web image collection and Grounding DINO + SAM zero-shot COCO annotation."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import cv2
import imagehash
import numpy as np
import requests
import torch
from PIL import Image, UnidentifiedImageError
from playwright.sync_api import sync_playwright
from torchvision.ops import nms
from tqdm import tqdm

from src.coco_utils import (
    build_coco_shell,
    mask_to_coco_polygons,
    render_coco_sample,
    save_coco_json,
    split_coco_dataset,
    validate_coco_dataset,
)
from src.utils import get_device, load_config, resolve_path, set_seed, setup_logging


LOGGER = setup_logging("collect_and_annotate", log_file="logs/phase1_collection.log")


WIKIMEDIA_CATEGORIES = [
    "Category:Industrial_robots",
    "Category:KUKA_robots",
    "Category:ABB_robots",
    "Category:FANUC_robots",
    "Category:Robotic_arms",
    "Category:Welding_robots",
    "Category:Universal_Robots",
    "Category:Yaskawa_Motoman_robots",
    "Category:Articulated_robots",
    "Category:Palletizing_robots",
    "Category:SCARA_robots",
    "Category:Delta_robots",
    "Category:Collaborative_robots",
    "Category:Robot_hands",
    "Category:Robots_in_automobile_manufacturing",
    "Category:Automated_manufacturing",
]

WIKIMEDIA_SEARCH_TERMS = [
    "industrial robotic arm",
    "kuka robot arm factory",
    "abb industrial robot",
    "fanuc robot arm",
    "welding robot arm",
    "assembly line robotic arm",
    "6 axis robot arm",
    "robotic arm gripper manufacturing",
    "factory automation robot arm",
]


def check_robots_allowed(base_url: str, target_url: str, user_agent: str) -> bool:
    """Check robots.txt policy for a target URL before crawling."""
    parsed = urlparse(base_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    try:
        resp = requests.get(robots_url, headers={"User-Agent": user_agent}, timeout=10)
        if resp.status_code == 200:
            rp.parse(resp.text.splitlines())
            return rp.can_fetch(user_agent, target_url)
    except Exception as exc:
        LOGGER.warning("Could not fetch robots.txt from %s (%s); proceeding cautiously.", robots_url, exc)
    return True


def is_valid_image_bytes(
    data: bytes,
    min_width: int,
    min_height: int,
) -> tuple[bool, int, int, Image.Image | None, str]:
    """Validate raw downloaded bytes using both PIL and OpenCV decoding."""
    if not data or len(data) < 8192:
        return False, 0, 0, None, "file_too_small"

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            rgb_img = img.convert("RGB")
            w, h = rgb_img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, 0, 0, None, f"pil_decode_error:{exc}"

    if w < min_width or h < min_height:
        return False, w, h, None, f"low_resolution:{w}x{h}"

    arr = np.frombuffer(data, dtype=np.uint8)
    cv_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if cv_img is None or cv_img.size == 0:
        return False, w, h, None, "cv2_decode_error"

    return True, w, h, rgb_img, "ok"


def _is_near_duplicate(phash_obj: imagehash.ImageHash, seen_phashes: list[imagehash.ImageHash], max_dist: int = 4) -> bool:
    return any((phash_obj - existing) <= max_dist for existing in seen_phashes)


def scrape_wikimedia_commons_with_playwright(
    target_count: int,
    raw_dir: Path,
    min_width: int,
    min_height: int,
    delay_sec: float,
    timeout_ms: int,
    user_agent: str,
) -> list[dict[str, Any]]:
    """Use Playwright browser automation to discover and download licensed industrial robot images."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    base_url = "https://commons.wikimedia.org"

    if not check_robots_allowed(base_url, f"{base_url}/wiki/Category:Industrial_robots", user_agent):
        LOGGER.warning("robots.txt disallowed Wikimedia category path; aborting Wikimedia crawl.")
        return []

    candidate_pages: list[tuple[str, str]] = []
    seen_page_urls: set[str] = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=user_agent,
            viewport={"width": 1440, "height": 900},
        )
        page = context.new_page()
        page.set_default_timeout(timeout_ms)

        # 1. Discover File: pages across Wikimedia Commons Categories (and up to 1 next-page)
        for cat in WIKIMEDIA_CATEGORIES:
            if len(candidate_pages) >= target_count * 3:
                break
            cat_url = f"{base_url}/wiki/{quote(cat)}"
            for page_step in range(2):
                LOGGER.info("Playwright visiting category: %s", cat_url)
                try:
                    page.goto(cat_url, wait_until="domcontentloaded")
                    page.wait_for_timeout(400)
                    links = page.eval_on_selector_all(
                        "#mw-category-media a[href*='/wiki/File:']",
                        "els => els.map(e => e.getAttribute('href')).filter(Boolean)",
                    )
                    for href in links:
                        if "/wiki/File:" not in href:
                            continue
                        lower = href.lower()
                        if any(lower.endswith(ext) for ext in (".svg", ".pdf", ".ogg", ".webm", ".gif", ".tif", ".tiff")):
                            continue
                        full = urljoin(base_url, href)
                        if full not in seen_page_urls:
                            seen_page_urls.add(full)
                            candidate_pages.append((full, cat))
                    LOGGER.info("Discovered %d candidate file pages so far.", len(candidate_pages))
                    next_href = page.eval_on_selector(
                        "#mw-category-media a:has-text('next page')",
                        "el => el ? el.getAttribute('href') : null",
                    ) if page.query_selector("#mw-category-media a:has-text('next page')") else None
                    if next_href and page_step == 0:
                        cat_url = urljoin(base_url, next_href)
                        time.sleep(delay_sec)
                    else:
                        break
                except Exception as exc:
                    LOGGER.warning("Failed browsing category %s: %s", cat_url, exc)
                    break
            time.sleep(delay_sec)

        # 2. Supplement via Special:Search / MediaSearch in Playwright if needed
        for query in WIKIMEDIA_SEARCH_TERMS:
            if len(candidate_pages) >= target_count * 2:
                break
            search_url = (
                f"{base_url}/w/index.php?search={quote(query)}&title=Special:MediaSearch&go=Go&type=image"
            )
            LOGGER.info("Playwright searching Wikimedia MediaSearch: %s", query)
            try:
                page.goto(search_url, wait_until="networkidle")
                for _ in range(3):
                    page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                    page.wait_for_timeout(700)
                links = page.eval_on_selector_all(
                    "a.sdms-image-result, a[href*='/wiki/File:']",
                    "els => els.map(e => e.getAttribute('href')).filter(Boolean)",
                )
                for href in links:
                    if "/wiki/File:" not in href:
                        continue
                    lower = href.lower()
                    if any(lower.endswith(ext) for ext in (".svg", ".pdf", ".ogg", ".webm", ".gif", ".tif", ".tiff")):
                        continue
                    full = urljoin(base_url, href)
                    if full not in seen_page_urls:
                        seen_page_urls.add(full)
                        candidate_pages.append((full, f"search:{query}"))
                LOGGER.info("Total candidate pages after '%s': %d", query, len(candidate_pages))
            except Exception as exc:
                LOGGER.warning("MediaSearch failed for '%s': %s", query, exc)
            time.sleep(delay_sec)

        # 3. Visit candidate File: pages via Playwright, extract original high-res URL & license/attribution, download
        manifest: list[dict[str, Any]] = []
        seen_sha256: set[str] = set()
        seen_phashes: list[imagehash.ImageHash] = []

        # Load already downloaded valid images if resuming
        existing_manifest_path = raw_dir / "collection_manifest.json"
        if existing_manifest_path.exists():
            try:
                existing = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
                for item in existing:
                    fpath = raw_dir / item["file_name"]
                    if fpath.exists():
                        manifest.append(item)
                        seen_sha256.add(item["sha256"])
                        seen_phashes.append(imagehash.hex_to_hash(item["phash"]))
                        seen_page_urls.add(item.get("page_url", ""))
                LOGGER.info("Resumed %d existing validated images from manifest.", len(manifest))
            except Exception as exc:
                LOGGER.warning("Could not resume existing manifest: %s", exc)

        existing_page_urls = {m.get("page_url") for m in manifest}
        http_session = requests.Session()
        http_session.headers.update({"User-Agent": user_agent, "Referer": "https://commons.wikimedia.org/"})

        for page_url, source_tag in candidate_pages:
            if len(manifest) >= target_count:
                break
            if page_url in existing_page_urls:
                continue

            try:
                page.goto(page_url, wait_until="domcontentloaded")
                page.wait_for_timeout(200)

                meta = page.evaluate(
                    """() => {
                        const thumbs = Array.from(document.querySelectorAll('a.mw-thumbnail-link'));
                        let chosenHref = null;
                        for (const pref of ['1,280', '1,024', '800', '2,560']) {
                            const match = thumbs.find(a => a.innerText && a.innerText.includes(pref));
                            if (match) { chosenHref = match.getAttribute('href'); break; }
                        }
                        if (!chosenHref) {
                            const previewImg = document.querySelector('#file a img');
                            if (previewImg && previewImg.getAttribute('src')) {
                                chosenHref = previewImg.getAttribute('src');
                            }
                        }
                        if (!chosenHref) {
                            const origLink = document.querySelector('.fullMedia a.internal, #file a');
                            chosenHref = origLink ? origLink.getAttribute('href') : null;
                        }
                        const licShort = document.querySelector('.licensetpl_short')?.innerText?.trim() || 'Wikimedia Commons License';
                        const authorCell = document.querySelector('#fileinfotpl_aut')?.parentElement?.querySelector('td:nth-child(2)');
                        const author = authorCell ? authorCell.innerText.trim().slice(0, 200) : 'Wikimedia Commons Contributor';
                        const titleEl = document.querySelector('#firstHeading');
                        const title = titleEl ? titleEl.innerText.trim() : '';
                        return { origHref: chosenHref, licShort, author, title };
                    }"""
                )

                orig_href = meta.get("origHref")
                if not orig_href:
                    continue
                img_url = urljoin(base_url, orig_href)
                title_lower = (meta.get("title") or "").lower()
                # Skip obvious non-robot diagrams/logos
                if any(bad in title_lower for bad in ("logo", "icon", "diagram", "schematic", "patent", "chart")):
                    continue

                resp = http_session.get(img_url, timeout=15, stream=True)
                if resp.status_code == 429:
                    time.sleep(2.5)
                    resp = http_session.get(img_url, timeout=15, stream=True)
                if resp.status_code != 200:
                    continue

                chunks = []
                total_bytes = 0
                too_large = False
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        total_bytes += len(chunk)
                        if total_bytes > 10 * 1024 * 1024:
                            too_large = True
                            break
                        chunks.append(chunk)
                resp.close()
                if too_large:
                    continue
                raw_bytes = b"".join(chunks)

                ok, w, h, rgb_img, reason = is_valid_image_bytes(raw_bytes, min_width, min_height)
                if not ok or rgb_img is None:
                    LOGGER.debug("Rejected %s (%s)", img_url, reason)
                    continue

                sha = hashlib.sha256(raw_bytes).hexdigest()
                if sha in seen_sha256:
                    continue

                phash_val = imagehash.phash(rgb_img)
                if _is_near_duplicate(phash_val, seen_phashes, max_dist=4):
                    continue

                # Cap ultra-high resolution images to max 1600px side (retaining high resolution >= 512px)
                if max(w, h) > 1600:
                    rgb_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                    w, h = rgb_img.size

                idx = len(manifest) + 1
                file_name = f"robarm_{idx:04d}.jpg"
                out_path = raw_dir / file_name
                rgb_img.save(out_path, format="JPEG", quality=92)

                seen_sha256.add(sha)
                seen_phashes.append(phash_val)
                existing_page_urls.add(page_url)

                record = {
                    "id": idx,
                    "file_name": file_name,
                    "title": re.sub(r"\s+", " ", meta.get("title", "")).strip(),
                    "source_url": img_url,
                    "page_url": page_url,
                    "source_domain": "commons.wikimedia.org",
                    "license": re.sub(r"\s+", " ", meta.get("licShort", "Wikimedia Commons")).strip(),
                    "attribution": re.sub(r"\s+", " ", meta.get("author", "Wikimedia Commons Contributor")).strip(),
                    "query_source": source_tag,
                    "width": int(w),
                    "height": int(h),
                    "sha256": sha,
                    "phash": str(phash_val),
                }
                manifest.append(record)
                if len(manifest) % 5 == 0:
                    (raw_dir / "collection_manifest.json").write_text(
                        json.dumps(manifest, indent=2), encoding="utf-8"
                    )
                if len(manifest) % 10 == 0 or len(manifest) == target_count:
                    LOGGER.info("Collected %d / %d valid high-res images.", len(manifest), target_count)
            except Exception as exc:
                LOGGER.debug("Skipping candidate %s due to error: %s", page_url, exc)

            time.sleep(delay_sec)

        context.close()
        browser.close()

    manifest_path = raw_dir / "collection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Saved collection manifest (%d images) to %s", len(manifest), manifest_path)
    return manifest


def clean_raw_images(raw_dir: Path, manifest: list[dict[str, Any]], min_width: int, min_height: int) -> list[dict[str, Any]]:
    """Verify every image in raw_dir decodes cleanly and remove any corrupted/orphan files."""
    valid_records: list[dict[str, Any]] = []
    valid_names: set[str] = set()

    for rec in manifest:
        fpath = raw_dir / rec["file_name"]
        if not fpath.exists():
            continue
        data = fpath.read_bytes()
        ok, w, h, _, reason = is_valid_image_bytes(data, min_width=min_width, min_height=min_height)
        if not ok:
            LOGGER.warning("Removing corrupted/invalid file %s (%s)", fpath.name, reason)
            fpath.unlink(missing_ok=True)
            continue
        rec["width"] = w
        rec["height"] = h
        valid_records.append(rec)
        valid_names.add(rec["file_name"])

    for p in raw_dir.iterdir():
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.name not in valid_names:
            LOGGER.warning("Removing unreferenced raw image file %s", p.name)
            p.unlink(missing_ok=True)

    return valid_records


def _map_phrase_to_category(label_text: str, prompt_to_cat: dict[str, int]) -> int | None:
    norm = label_text.strip().lower()
    if not norm:
        return None
    if "arm" in norm or "robot" in norm:
        for prompt, cid in prompt_to_cat.items():
            if "arm" in prompt:
                return cid
    if "gripper" in norm or "claw" in norm or "effector" in norm:
        for prompt, cid in prompt_to_cat.items():
            if "gripper" in prompt or "claw" in prompt:
                return cid
    if "cabinet" in norm or "electrical" in norm or "controller" in norm:
        for prompt, cid in prompt_to_cat.items():
            if "cabinet" in prompt or "electrical" in prompt:
                return cid
    for prompt, cid in prompt_to_cat.items():
        if prompt in norm or norm in prompt:
            return cid
    return None


def auto_annotate_dataset(
    manifest: list[dict[str, Any]],
    raw_dir: Path,
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Grounding DINO zero-shot detection + optional SAM segmentation to produce COCO JSON."""
    from transformers import (
        AutoModelForZeroShotObjectDetection,
        AutoProcessor,
        SamModel,
        SamProcessor,
    )

    ann_cfg = cfg["annotation"]
    categories = ann_cfg["categories"]
    prompt_to_cat = {c["prompt"].lower(): int(c["id"]) for c in categories}
    cat_id_to_name = {int(c["id"]): c["name"] for c in categories}
    text_prompt = ". ".join(c["prompt"].lower() for c in categories) + "."

    device = get_device()
    LOGGER.info("Loading Grounding DINO (%s) on device=%s...", ann_cfg["grounding_dino_model"], device)
    gd_processor = AutoProcessor.from_pretrained(ann_cfg["grounding_dino_model"])
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(ann_cfg["grounding_dino_model"]).to(device)
    gd_model.eval()

    use_sam = bool(ann_cfg.get("use_sam", True))
    sam_processor = None
    sam_model = None
    if use_sam:
        LOGGER.info("Loading SAM (%s) on device=%s...", ann_cfg["sam_model"], device)
        sam_processor = SamProcessor.from_pretrained(ann_cfg["sam_model"])
        sam_model = SamModel.from_pretrained(ann_cfg["sam_model"]).to(device)
        sam_model.eval()

    coco = build_coco_shell(
        categories=categories,
        description="Industrial Robotic Arms Zero-Shot Grounding DINO + SAM Dataset",
    )
    audit_records: list[dict[str, Any]] = []

    box_thresh = float(ann_cfg["box_threshold"])
    text_thresh = float(ann_cfg["text_threshold"])
    nms_iou = float(ann_cfg["nms_iou_threshold"])
    min_area_px = float(ann_cfg["min_box_area_px"])
    min_rel_area = float(ann_cfg["min_relative_area"])

    ann_id_counter = 1
    img_id_counter = 1
    skipped_unannotated = 0

    for rec in tqdm(manifest, desc="Auto-annotating images"):
        img_path = raw_dir / rec["file_name"]
        if not img_path.exists():
            continue

        pil_img = Image.open(img_path).convert("RGB")
        img_w, img_h = pil_img.size
        img_area = float(img_w * img_h)

        inputs = gd_processor(images=pil_img, text=text_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = gd_model(**inputs)

        results = gd_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_thresh,
            text_threshold=text_thresh,
            target_sizes=[(img_h, img_w)],
        )[0]

        raw_boxes = results["boxes"].detach().cpu()
        raw_scores = results["scores"].detach().cpu()
        raw_labels = results.get("text_labels", results.get("labels", []))

        # Map labels and pre-filter geometry
        cand_boxes: list[list[float]] = []
        cand_scores: list[float] = []
        cand_cids: list[int] = []

        for box_t, score_t, lbl in zip(raw_boxes, raw_scores, raw_labels):
            cid = _map_phrase_to_category(str(lbl), prompt_to_cat)
            if cid is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box_t.tolist()]
            x1 = max(0.0, min(x1, float(img_w)))
            y1 = max(0.0, min(y1, float(img_h)))
            x2 = max(0.0, min(x2, float(img_w)))
            y2 = max(0.0, min(y2, float(img_h)))
            bw, bh = x2 - x1, y2 - y1
            if bw <= 2.0 or bh <= 2.0:
                continue
            area_px = bw * bh
            if area_px < min_area_px or (area_px / img_area) < min_rel_area:
                continue
            # Reject near-full-frame background detections
            rel_area = area_px / img_area
            if rel_area > 0.94 and float(score_t) < 0.50:
                continue
            if cid != 1 and rel_area > 0.75:
                continue
            cand_boxes.append([x1, y1, x2, y2])
            cand_scores.append(float(score_t))
            cand_cids.append(cid)

        if not cand_boxes:
            skipped_unannotated += 1
            continue

        # Class-aware NMS
        boxes_tensor = torch.tensor(cand_boxes, dtype=torch.float32)
        scores_tensor = torch.tensor(cand_scores, dtype=torch.float32)
        cids_tensor = torch.tensor(cand_cids, dtype=torch.int64)

        final_indices: list[int] = []
        for cid in cids_tensor.unique().tolist():
            cls_mask = cids_tensor == cid
            cls_idx = torch.where(cls_mask)[0]
            kept_local = nms(boxes_tensor[cls_idx], scores_tensor[cls_idx], nms_iou)
            final_indices.extend(cls_idx[kept_local].tolist())

        # Ensure primary robotic_arm class exists or at least 1 valid object remains
        if not final_indices:
            skipped_unannotated += 1
            continue

        final_boxes_xyxy = [cand_boxes[i] for i in final_indices]
        final_scores = [cand_scores[i] for i in final_indices]
        final_cids = [cand_cids[i] for i in final_indices]

        # Run SAM segmentation for surviving bounding boxes
        sam_masks: list[np.ndarray | None] = [None] * len(final_boxes_xyxy)
        if use_sam and sam_processor is not None and sam_model is not None:
            try:
                sam_inputs = sam_processor(
                    pil_img,
                    input_boxes=[final_boxes_xyxy],
                    return_tensors="pt",
                ).to(device)
                with torch.no_grad():
                    sam_out = sam_model(**sam_inputs)
                masks_batch = sam_processor.image_processor.post_process_masks(
                    sam_out.pred_masks.cpu(),
                    sam_inputs["original_sizes"].cpu(),
                    sam_inputs["reshaped_input_sizes"].cpu(),
                )[0]
                iou_scores = sam_out.iou_scores.cpu()[0]
                for b_idx in range(len(final_boxes_xyxy)):
                    best_m_idx = int(torch.argmax(iou_scores[b_idx]).item())
                    sam_masks[b_idx] = masks_batch[b_idx, best_m_idx].numpy().astype(np.uint8)
            except Exception as exc:
                LOGGER.warning("SAM segmentation failed on %s: %s", rec["file_name"], exc)

        current_img_id = img_id_counter
        img_id_counter += 1

        coco["images"].append(
            {
                "id": current_img_id,
                "file_name": rec["file_name"],
                "width": int(img_w),
                "height": int(img_h),
                "license": 1,
                "coco_url": rec.get("source_url", ""),
                "source_page": rec.get("page_url", ""),
                "attribution": rec.get("attribution", ""),
                "license_name": rec.get("license", ""),
                "phash": rec.get("phash", ""),
            }
        )

        for box_xyxy, score, cid, mask in zip(final_boxes_xyxy, final_scores, final_cids, sam_masks):
            x1, y1, x2, y2 = box_xyxy
            bw = round(x2 - x1, 2)
            bh = round(y2 - y1, 2)
            bx = round(x1, 2)
            by = round(y1, 2)

            polygons: list[list[float]] = []
            area = round(bw * bh, 2)
            if mask is not None:
                polys, mask_area = mask_to_coco_polygons(mask)
                if polys and mask_area > 0:
                    polygons = polys
                    area = round(min(mask_area, bw * bh), 2)

            ann_entry = {
                "id": ann_id_counter,
                "image_id": current_img_id,
                "category_id": int(cid),
                "bbox": [bx, by, bw, bh],
                "area": float(max(area, 1.0)),
                "segmentation": polygons,
                "iscrowd": 0,
                "score": round(float(score), 4),
            }
            coco["annotations"].append(ann_entry)
            audit_records.append(
                {
                    "annotation_id": ann_id_counter,
                    "image_id": current_img_id,
                    "file_name": rec["file_name"],
                    "category_id": int(cid),
                    "category_name": cat_id_to_name[int(cid)],
                    "confidence": round(float(score), 4),
                    "bbox_area": round(bw * bh, 2),
                    "relative_area": round((bw * bh) / img_area, 5),
                    "has_segmentation": bool(polygons),
                }
            )
            ann_id_counter += 1

    LOGGER.info(
        "Auto-annotation complete: %d annotated images (%d skipped with 0 valid detections), %d annotations.",
        len(coco["images"]),
        skipped_unannotated,
        len(coco["annotations"]),
    )

    audit_summary = {
        "grounding_dino_model": ann_cfg["grounding_dino_model"],
        "sam_model": ann_cfg["sam_model"] if use_sam else None,
        "box_threshold": box_thresh,
        "text_threshold": text_thresh,
        "total_collected_raw": len(manifest),
        "annotated_images": len(coco["images"]),
        "skipped_unannotated": skipped_unannotated,
        "total_annotations": len(coco["annotations"]),
        "records": audit_records,
    }
    return coco, audit_summary


def save_sample_visualizations(
    coco: dict[str, Any],
    raw_dir: Path,
    out_dir: Path,
    max_samples: int = 12,
) -> list[Path]:
    """Render sample annotated images (with masks and bboxes) for visual inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cat_names = {int(c["id"]): c["name"] for c in coco["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    saved_paths: list[Path] = []
    # Pick diverse samples (some with multiple detections)
    sorted_imgs = sorted(coco["images"], key=lambda im: len(anns_by_img[im["id"]]), reverse=True)
    selected = sorted_imgs[: max_samples // 2] + coco["images"][: max_samples - max_samples // 2]
    seen_ids: set[int] = set()

    for img_rec in selected:
        if img_rec["id"] in seen_ids or len(saved_paths) >= max_samples:
            continue
        seen_ids.add(img_rec["id"])
        img_bgr = cv2.imread(str(raw_dir / img_rec["file_name"]))
        if img_bgr is None:
            continue
        vis = render_coco_sample(img_bgr, anns_by_img[img_rec["id"]], cat_names, draw_masks=True)
        out_path = out_dir / f"annotated_{img_rec['file_name']}"
        cv2.imwrite(str(out_path), vis)
        saved_paths.append(out_path)

    LOGGER.info("Saved %d sample annotation visualizations to %s", len(saved_paths), out_dir)
    return saved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: Playwright scraping + Grounding DINO/SAM annotation.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--skip-scrape", action="store_true", help="Annotate existing manifest without scraping.")
    parser.add_argument("--target-count", type=int, default=None, help="Override target image count.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))

    raw_dir = resolve_path(cfg["paths"]["raw_dir"])
    col_cfg = cfg["collection"]
    target_count = int(args.target_count or col_cfg["target_count"])
    min_w = int(col_cfg["min_width"])
    min_h = int(col_cfg["min_height"])

    if args.skip_scrape and (raw_dir / "collection_manifest.json").exists():
        manifest = json.loads((raw_dir / "collection_manifest.json").read_text(encoding="utf-8"))
        LOGGER.info("Loaded existing manifest with %d images.", len(manifest))
    else:
        manifest = scrape_wikimedia_commons_with_playwright(
            target_count=target_count,
            raw_dir=raw_dir,
            min_width=min_w,
            min_height=min_h,
            delay_sec=float(col_cfg["request_delay_sec"]),
            timeout_ms=int(col_cfg["timeout_ms"]),
            user_agent=str(col_cfg["user_agent"]),
        )

    manifest = clean_raw_images(raw_dir, manifest, min_width=min_w, min_height=min_h)
    save_coco_json(manifest, resolve_path(cfg["paths"]["collection_manifest_file"]))
    LOGGER.info("Verified %d valid high-resolution images in %s", len(manifest), raw_dir)

    coco, audit_summary = auto_annotate_dataset(manifest, raw_dir, cfg)

    ann_path = save_coco_json(coco, resolve_path(cfg["paths"]["annotations_file"]))
    audit_path = save_coco_json(audit_summary, resolve_path(cfg["paths"]["audit_metadata_file"]))
    LOGGER.info("Saved COCO JSON to %s and audit metadata to %s", ann_path, audit_path)

    report = validate_coco_dataset(coco, images_dir=raw_dir)
    LOGGER.info(
        "COCO Validation: valid=%s | images=%d | annotations=%d | categories=%s",
        report.is_valid,
        report.num_images,
        report.num_annotations,
        report.category_counts,
    )
    if not report.is_valid:
        for err in report.errors[:20]:
            LOGGER.error("COCO Error: %s", err)
        raise SystemExit("COCO validation failed! Aborting before split.")

    group_keys = {
        int(im["id"]): str(im.get("phash", im["id"]))[:12]
        for im in coco["images"]
    }
    train_coco, val_coco = split_coco_dataset(
        coco,
        train_ratio=float(cfg["preprocessing"]["train_val_split_ratio"]),
        seed=int(cfg["seed"]),
        group_key_by_image_id=group_keys,
    )
    train_path = save_coco_json(train_coco, resolve_path(cfg["paths"]["train_split_file"]))
    val_path = save_coco_json(val_coco, resolve_path(cfg["paths"]["val_split_file"]))
    LOGGER.info(
        "Leak-free split created -> train: %d imgs / %d anns (%s), val: %d imgs / %d anns (%s)",
        len(train_coco["images"]),
        len(train_coco["annotations"]),
        train_path,
        len(val_coco["images"]),
        len(val_coco["annotations"]),
        val_path,
    )

    save_sample_visualizations(
        coco,
        raw_dir=raw_dir,
        out_dir=resolve_path(cfg["paths"]["sample_annotations_dir"]),
        max_samples=12,
    )


if __name__ == "__main__":
    main()
