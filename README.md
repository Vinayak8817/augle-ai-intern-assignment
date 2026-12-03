# Automated Curation, Vision Training & LLM Data Auditing

**Augle AI Intern Assignment — AI / ML Engineering Track**  
**Target Domain:** Industrial Robotic Arms (`robotic_arm`, `robotic_gripper`, `control_cabinet`)

---

## 1. Project Overview

This repository implements an end-to-end, reproducible AI/ML engineering pipeline spanning automated web image curation, zero-shot foundation-model annotation, mathematically consistent OpenCV geometric augmentation, from-scratch PyTorch object detection training with TensorBoard tracking, and an agentic Retrieval-Augmented Generation (RAG) + Python tool-calling data auditor.

Every phase was executed end-to-end on local hardware (`NVIDIA GeForce RTX 4050 Laptop GPU`, 6 GB VRAM) with real collected data, real GPU training logs, and real auditing outputs.

---

## 2. Assignment Objectives

- **Phase 1 — Automated Collection & Zero-Shot Annotation:** Scrape $\ge 150$ high-resolution images of industrial robotic arms using Playwright while respecting robots policies, rate limits, licensing, and deduplication; auto-annotate with Grounding DINO + SAM; export and validate strict COCO JSON; build an OpenCV preprocessing pipeline that transforms bounding boxes and masks consistently; create a leak-free train/validation split.
- **Phase 2 — Custom PyTorch Training & Tracking:** Implement a PyTorch `Dataset`/`DataLoader` from scratch; design and train a custom multi-scale CNN object detector entirely from scratch (no pretrained backbones); implement a manual training loop with custom detection loss, LR warmup + cosine scheduler, and early stopping; track metrics and per-epoch augmented images in TensorBoard.
- **Phase 3 — Agentic RAG Data Auditor:** Ingest COCO annotations and training logs into a FAISS vector store using dense embeddings; build a natural-language RAG interface backed by custom Python auditing tools with native LLM function calling (OpenAI / Gemini) and a transparent grounded fallback when no external API key is configured.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph P1["Phase 1: Automated Collection & Zero-Shot Annotation"]
        A["Playwright Chromium Crawler<br/>(Wikimedia Commons + robots.txt check)"] --> B["Image Validation & Deduplication<br/>(PIL/OpenCV + SHA256 + pHash)"]
        B --> C["Grounding DINO (tiny)<br/>Zero-Shot BBox Detection + NMS"]
        C --> D["SAM (vit-base)<br/>Segmentation Mask -> COCO Polygons"]
        D --> E["COCO JSON + Schema Validator<br/>(182 images, 476 annotations)"]
        E --> F["Leak-Free Stratified Split<br/>(145 train / 37 val)"]
    end

    subgraph P2["Phase 2: Custom PyTorch Training & Tracking"]
        F --> G["RoboticArmCocoDataset<br/>+ OpenCV Letterbox / Affine / Flip"]
        G --> H["Custom RoboticArmDetector CNN<br/>(Residual-SE Backbone + 2-Scale FPN)"]
        H --> I["Manual Training Loop<br/>(Focal BCE + GIoU + SmoothL1 + CE Loss)"]
        I --> J["TensorBoard + Checkpoints<br/>(best_model.pt + Epoch Visuals)"]
        I --> K["logs/training_metrics.json"]
    end

    subgraph P3["Phase 3: Agentic RAG Data Auditor"]
        E --> L["Semantic Chunker + MiniLM Embeddings"]
        K --> L
        L --> M["FAISS Vector Index (33 chunks, 384-d)"]
        N["User Natural-Language Query"] --> O["AgenticDataAuditor"]
        M --> O
        O <--> P["Custom Python Auditing Tools<br/>(COCO Stats, BBox Outliers, Quality, Metrics)"]
        O --> Q["Grounded Audit Response + Tool Trace"]
    end
```

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Browser Automation & Curation** | `playwright==1.65.3`, `requests==2.34.2`, `imagehash==4.3.2`, `pillow==13.0.0` |
| **Zero-Shot Foundation Models** | `transformers==5.25.1` (`IDEA-Research/grounding-dino-tiny`, `facebook/sam-vit-base`) |
| **Computer Vision & Geometry** | `opencv-python==5.1.0.95`, `numpy==2.5.4`, `matplotlib==3.11.2` |
| **Deep Learning & Tracking** | `torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `tensorboard==2.22.0` |
| **Agentic RAG & Vector DB** | `sentence-transformers==6.3.0`, `faiss-cpu==1.16.0`, `openai==3.63.0`, `google-genai==3.7.0` |
| **Quality, Config & Testing** | `pytest==9.2.0`, `ruff==0.17.6`, `pyyaml==6.0.4`, `python-dotenv==1.2.4` |

---

## 5. Project Folder Structure

```text
augle-ai-intern-assignment/
├── configs/
│   └── config.yaml                 # Centralized pipeline hyperparameters & paths
├── data/
│   ├── raw/                        # Validated high-res images + collection_manifest.json
│   ├── processed/
│   │   └── vector_store/           # Persisted FAISS index (index.faiss, chunks.json)
│   ├── annotations/
│   │   ├── instances_robarm.json   # Master COCO JSON (182 images, 476 annotations)
│   │   └── annotation_audit.json   # Confidence scores & zero-shot audit metadata
│   └── splits/
│       ├── train.json              # Leak-free training split (145 images, 378 annotations)
│       └── val.json                # Leak-free validation split (37 images, 98 annotations)
├── logs/
│   ├── tensorboard/                # TensorBoard scalar + per-epoch image event logs
│   ├── training.log                # Phase 2 training stdout/file log
│   ├── training_metrics.json       # Structured epoch-by-epoch metrics for RAG
│   └── auditor_demo_output.json    # Executed Phase 3 demo & tool-calling transcript
├── models/
│   └── checkpoints/                # Saved best_model.pt and last_model.pt weights
├── notebooks/
│   └── pipeline_walkthrough.ipynb  # Interactive inspection notebook
├── outputs/
│   ├── sample_annotations/         # Grounding DINO + SAM overlay visualizations
│   ├── augmented_images/           # Per-epoch OpenCV augmented batch snapshots
│   └── predictions/                # training_curves.png & best_val_predictions.png
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Config loader, deterministic seeding, device/logging helpers
│   ├── coco_utils.py               # COCO builder, schema validator, polygon rasterizer, splitter
│   ├── preprocessing.py            # OpenCV letterbox, affine, flip, box & mask transforms
│   ├── collect_and_annotate.py     # Phase 1: Playwright scraper + Grounding DINO + SAM
│   ├── dataset.py                  # Phase 2: From-scratch PyTorch Dataset & collate_fn
│   ├── model.py                    # Phase 2: From-scratch RoboticArmDetector CNN + NMS decoder
│   ├── train.py                    # Phase 2: Manual training loop, GIoU/Focal loss, TensorBoard
│   ├── tools.py                    # Phase 3: Custom Python auditing tools & JSON schemas
│   └── llm_auditor.py              # Phase 3: FAISS RAG + OpenAI/Gemini/Fallback tool-calling agent
├── tests/
│   ├── test_coco_utils.py
│   ├── test_preprocessing.py
│   ├── test_dataset.py
│   ├── test_model_and_loss.py
│   └── test_auditor_and_tools.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 6. Installation Instructions

1. **Create and activate a Python 3.12 virtual environment:**
   ```powershell
   uv venv --python 3.12 .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install exact pinned dependencies:**
   ```powershell
   uv pip install --python .venv\Scripts\python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
   ```
3. **Install Playwright Chromium browser binary:**
   ```powershell
   .venv\Scripts\playwright.exe install chromium
   ```

---

## 7. Environment Configuration

Copy `.env.example` to `.env` and configure any optional credentials:

```powershell
Copy-Item .env.example .env
```

- `OPENAI_API_KEY`: Enables native OpenAI function calling (`gpt-4o-mini` by default).
- `GEMINI_API_KEY`: Enables native Google Gemini function calling (`gemini-2.5-flash` by default).
- `LLM_PROVIDER=auto`: Uses OpenAI if `OPENAI_API_KEY` is set, else Gemini if `GEMINI_API_KEY` is set, else falls back transparently to `grounded-tool-router-fallback`, which executes the exact same FAISS retrieval and Python auditing tools without fabricating numbers.
- **Security:** `.env` is excluded in `.gitignore`. No API keys or secrets are hardcoded or committed.

---

## 8. Dataset Collection Instructions

`src/collect_and_annotate.py` uses Playwright Chromium to browse Wikimedia Commons robotics categories (`Category:Industrial_robots`, `Category:KUKA_robots`, `Category:ABB_robots`, `Category:FANUC_robots`, `Category:Welding_robots`, etc.) and MediaSearch:

- Verifies `robots.txt` before crawling and enforces a polite request delay (`0.25s`) with custom `User-Agent`.
- Prefers `1280px`/`1024px` high-resolution images (`min_width=512`, `min_height=384`) and caps maximum dimension to `1600px`.
- Validates every file with both `PIL.Image.verify()` and `cv2.imdecode`, automatically discarding corrupted or undersized files.
- Deduplicates using both exact `SHA-256` hashes and perceptual `pHash` (Hamming distance $\le 4$).
- Stores source URL, page URL, license, and contributor attribution in `data/raw/collection_manifest.json`.

**Collected Dataset Summary:** **185** valid high-resolution images collected; **182** images retained after zero-shot annotation filtering ($\ge 150$ required).

---

## 9. Annotation Methodology

Zero-shot labeling uses two open-source foundation models via HuggingFace `transformers` on CUDA:

1. **Detection (`IDEA-Research/grounding-dino-tiny`):** Prompted with non-overlapping noun phrases `"robotic arm . gripper claw . electrical cabinet ."` (`box_threshold=0.28`, `text_threshold=0.25`). Non-overlapping prompts avoid token-overlap confusion between `"robotic arm"` and `"robotic gripper"`.
2. **Post-Processing:** Class-aware NMS (`IoU=0.55`), minimum box area filtering (`>= 100 px^2` and `>= 0.1%` image area), and background-span suppression (`>94%` full-frame low-confidence rejection).
3. **Segmentation (`facebook/sam-vit-base`):** Every surviving bounding box prompts SAM to predict binary masks, which are converted to COCO polygons via `cv2.findContours` + `cv2.approxPolyDP`.
4. **Confidence Auditing:** Every detection confidence score is preserved both in the COCO annotation (`score`) and in `data/annotations/annotation_audit.json`.

---

## 10. COCO JSON Explanation

The master dataset (`data/annotations/instances_robarm.json`) strictly follows the COCO format:
- `info` & `licenses`: provenance and open research attribution metadata.
- `categories`: `1: robotic_arm`, `2: robotic_gripper`, `3: control_cabinet`.
- `images`: `id`, `file_name`, `width`, `height`, `coco_url`, `source_page`, `attribution`, `phash`.
- `annotations`: `id`, `image_id`, `category_id`, `bbox` (`[x, y, width, height]`), `area`, `segmentation` (polygon coordinates), `iscrowd` (`0`), `score`.

`src/coco_utils.py` validates top-level keys, unique IDs, foreign-key references (`image_id`, `category_id`), positive dimensions, in-bounds `[x, y, w, h]` geometry, valid polygon vertex parity, and performs stratified, leak-free splitting grouped by perceptual hash prefix (`train.json`: **145 images / 378 annotations**; `val.json`: **37 images / 98 annotations**).

---

## 11. OpenCV Preprocessing Methodology

Implemented in `src/preprocessing.py`:
1. **Aspect-Ratio Preserving Letterbox (`resize_with_letterbox`):** Uniformly scales images to `(320, 320)` with symmetric `(114, 114, 114)` padding (`pad_left`, `pad_top`) and applies identical scale + offset to `[x, y, w, h]` boxes and `INTER_NEAREST` binary masks.
2. **Joint Affine Augmentations (`apply_affine_transform`):** Builds a single composite $2 \times 3$ affine matrix $M$ around the image center combining rotation ($\pm 15^\circ$), translation ($\pm 8\%$), isotropic scale ($[0.9, 1.1]$), and shear ($\pm 5^\circ$).
   - **Mathematical Box & Mask Consistency:** All 4 corners $(x, y), (x+w, y), (x, y+h), (x+w, y+h)$ are projected via $M \cdot [x, y, 1]^T$ and clipped to $[0, W] \times [0, H]$. When binary masks are loaded, `cv2.warpAffine(..., INTER_NEAREST)` warps each mask and tight mask bounds are intersected with the corner-projected bounds to prevent diagonal inflation on rotated objects. Boxes falling below `min_box_visibility=0.25` or `min_box_side_px=4.0` are safely pruned.
3. **Horizontal Flip & Photometric Jitter:** Mirrors pixels, masks, and `x_new = W - (x + w)`, followed by brightness/contrast jitter and ImageNet-style float32 CHW normalization.

---

## 12. CNN Architecture Explanation

`RoboticArmDetector` (`src/model.py`) is built **100% from scratch** using `torch.nn` primitives (no pretrained backbones):

| Stage | Output Size ($320\times 320$ input) | Channels | Blocks & Kernel Sizes | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Stem** | $160 \times 160$ (`stride 2`) | `3 -> 32` | $3\times 3$ (`s=2`) + $3\times 3$ (`s=1`) `ConvBNAct` | High-res edge & joint extraction |
| **Stage 1** | $80 \times 80$ (`stride 4`) | `32 -> 64` | $3\times 3$ (`s=2`) + 2 `CustomResidualBlock` | Local link & contour motifs |
| **Stage 2** | $40 \times 40$ (`stride 8`) | `64 -> 128` | $3\times 3$ (`s=2`) + 2 `CustomResidualBlock` | Mid-scale structural assemblies |
| **Stage 3** | $20 \times 20$ (`stride 16`) | `128 -> 192` | $3\times 3$ (`s=2`) + 3 `CustomResidualBlock` | Multi-joint arm & gripper context |
| **Stage 4** | $10 \times 10$ (`stride 32`) | `192 -> 256` | $3\times 3$ (`s=2`) + 2 `CustomResidualBlock` | Global robot/cabinet semantics |
| **2-Scale FPN** | `20x20` (`P3`) & `10x10` (`P4`) | `128` | $1\times 1$ lateral + bilinear upsample + $3\times 3$ refine | Multi-scale small & large object fusion |
| **Decoupled Heads** | `(20,20,8)` & `(10,10,8)` | `128 -> 5 + 3` | Parallel $3\times 3 \to 1\times 1$ box/obj & class branches | Separates localization from classification |

- **Total Parameters:** `7,245,088` (`56` `Conv2d` layers, `9` `CustomResidualBlock`s with Squeeze-and-Excitation channel attention and identity skip connections).
- **Design Decisions:** Residual skip connections prevent gradient vanishing across 56 layers when training from random initialization on 145 images; Squeeze-Excitation reweights metallic/mechanical channel responses; `P3` (`20x20`) captures small grippers (`max(w,h) < 0.35`), while `P4` (`10x10`) captures large robotic arms and cabinets (`max(w,h) >= 0.35`).

---

## 13. Training Methodology and Loss Function

- **Optimizer & Schedule:** `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), 3-epoch linear warmup + cosine annealing down to `1e-5`, gradient norm clipping (`5.0`), and early stopping (`patience=8` on validation loss).
- **Custom Multi-Scale Loss (`CustomDetectionLoss`):**
  $$\mathcal{L} = 2.0\,\mathcal{L}_{\text{obj}}^{\text{Focal}} + 5.0\,\left(\mathcal{L}_{\text{GIoU}} + \mathcal{L}_{\text{SmoothL1}}\right) + 1.5\,\mathcal{L}_{\text{cls}}^{\text{CE}}$$
  - **Objectness:** Focal BCE ($\alpha_t = 0.75$ for positives, $0.25$ for negatives, $\gamma=2.0$) normalized by positive count to counter ~400:1 grid background imbalance.
  - **Localization:** Element-wise Generalized IoU ($1 - \text{GIoU}$) + Smooth L1 ($\beta=0.05$) on decoded normalized `[cx, cy, w, h]` coordinates for positive cells.
  - **Classification:** Label-smoothed Cross-Entropy (`0.05`) on positive cells.

---

## 14. Experiment Tracking

TensorBoard (`SummaryWriter`) writes event files to `logs/tensorboard/`, logging per epoch:
- `Loss/train_total`, `Loss/val_total` plus `obj`, `box`, and `cls` sub-losses
- `Metrics/val_mAP50`, `Metrics/val_mean_iou`, `Metrics/val_precision`, `Metrics/val_recall`
- `Train/learning_rate`
- `Augmented_Samples/train_batch` and `Predictions/val_batch` rendered images at every epoch checkpoint

Launch TensorBoard locally:
```powershell
.venv\Scripts\tensorboard.exe --logdir logs/tensorboard
```

---

## 15. RAG Architecture

`src/llm_auditor.py` implements an end-to-end RAG pipeline:
1. **Ingestion (`build_audit_chunks`):** Parses `instances_robarm.json`, `train.json`, `val.json`, `annotation_audit.json`, and `training_metrics.json` into **33 structured chunks** (global overview, class balance, bbox outlier diagnostics, annotation quality audit, 10-image batches, and 5-epoch training windows).
2. **Embeddings & Vector Store:** Encodes all chunks using `sentence-transformers/all-MiniLM-L6-v2` (384-d L2-normalized vectors) and persists a `faiss.IndexFlatIP` cosine similarity index under `data/processed/vector_store/`.
3. **Grounded Synthesis:** Retrieves top-6 chunks per query and combines them with live Python tool outputs.

---

## 16. Python Tool-Calling Explanation

`src/tools.py` exposes 5 JSON-schema-documented Python tools to the LLM (`TOOL_SCHEMAS` + `TOOL_REGISTRY`):
1. `parse_coco_summary`: exact image/annotation/category counts and schema validation status.
2. `analyze_class_distribution`: per-category counts, percentages, imbalance ratio, and Shannon entropy balance check.
3. `compute_bbox_statistics_and_outliers`: pixel & relative area statistics, suspiciously small (`<400 px^2` or `<0.5%` image area), large (`>92%`), and extreme aspect-ratio (`>8:1`) detection.
4. `audit_annotation_quality`: overlapping duplicate boxes (`IoU >= 0.75`), low-confidence auto-annotations (`<0.35`), missing segmentations, and zero-annotation checks.
5. `analyze_training_metrics`: final epoch losses, best checkpoint metrics, mAP@0.5, mean IoU, and early stopping summary.

---

## 17. Execution Commands

```powershell
# Phase 1: Scrape >=150 images with Playwright & auto-annotate with Grounding DINO + SAM
.venv\Scripts\python.exe -m src.collect_and_annotate

# Validate COCO JSON and splits independently
.venv\Scripts\python.exe -m src.coco_utils --coco data/annotations/instances_robarm.json --split

# Phase 2: Train custom CNN from scratch on GPU/CPU with TensorBoard logging
.venv\Scripts\python.exe -m src.train

# Phase 3: Build FAISS index and run benchmark auditor queries + tool-calling demos
.venv\Scripts\python.exe -m src.llm_auditor --rebuild-index --demo

# Interactive Phase 3 query session
.venv\Scripts\python.exe -m src.llm_auditor
```

---

## 18. Testing Instructions

Run the automated `pytest` suite (`tests/`) and `ruff` PEP-8 linter:

```powershell
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\ruff.exe check src tests --select E,F,W --ignore E501
```

**Verified Test Run:** `13 passed in 8.16s` covering COCO validation, polygon mask roundtrips, leak-free duplicate-grouped splitting, OpenCV letterbox/flip/affine geometry consistency, `RoboticArmCocoDataset` zero/multi-annotation loading, custom CNN forward/backward gradient flow, custom detection loss/mAP math, Python auditing tools, and FAISS RAG retrieval + tool execution.

---

## 19. Actual Training Results

Executed on `NVIDIA GeForce RTX 4050 Laptop GPU` (`seed=42`, `batch_size=8`, `320x320` input, `136.41s` total training time):

| Metric | Epoch 1 | Best Val Loss (Epoch 24) | Final Epoch (Epoch 32, Early Stopped) |
| :--- | :---: | :---: | :---: |
| **Learning Rate** | `0.000333` | `0.000309` | `0.000038` |
| **Train Loss** | `70.7562` | `10.9411` | `10.5712` |
| **Val Loss** | `15.8442` | **`11.5629`** | `11.9485` |
| **Val Mean IoU** | `0.5556` | `0.6633` | **`0.6801`** |
| **Val mAP@0.5** | `0.0024` | `0.0604` | `0.0932` (peak `0.0998` at ep 26) |
| **Val Precision / Recall** | `0.083 / 0.010` | `0.333 / 0.143` | `0.319 / 0.153` |

### Training Curves & Visual Evidence

![Training Curves](outputs/predictions/training_curves.png)

![Validation Predictions at Best Checkpoint](outputs/predictions/best_val_predictions.png)

![Augmented Training Samples at Epoch 24](outputs/augmented_images/augmented_epoch_024.png)

![Sample Grounding DINO + SAM Annotation](outputs/sample_annotations/annotated_robarm_0001.jpg)

---

## 20. Sample Auditor Questions and Responses

All outputs below are directly from `logs/auditor_demo_output.json` (`provider: grounded-tool-router-fallback` with `sentence-transformers/all-MiniLM-L6-v2` FAISS retrieval and real Python tool execution):

1. **Q:** *How many images are present in the dataset?*  
   **Tools:** `parse_coco_summary` | **Chunks:** `dataset_splits`, `dataset_overview`, `image_batch_19`  
   **Answer:** 182 images, 476 annotations across 3 categories (`robotic_arm`, `robotic_gripper`, `control_cabinet`), avg `2.615` annotations/image, `schema_valid=True`.

2. **Q:** *Which category has the highest number of annotations?*  
   **Tools:** `analyze_class_distribution` | **Chunks:** `dataset_overview`, `class_distribution`, `dataset_splits`  
   **Answer:** `robotic_arm` has the highest count (**226** annotations, `47.48%`), followed by `control_cabinet` (`145`, `30.46%`) and `robotic_gripper` (`105`, `22.06%`).

3. **Q:** *Are there suspiciously small bounding boxes?*  
   **Tools:** `compute_bbox_statistics_and_outliers` | **Chunks:** `bbox_geometry_outliers`, `small_bbox_samples`, `annotation_quality_audit`  
   **Answer:** Yes — **10** boxes fall below `<400 px^2` or `<0.50%` relative image area (e.g., `ann#113` in `robarm_0041.jpg`, `robotic_gripper`, `2163.83 px^2`, `0.1241%`; `ann#99` in `robarm_0034.jpg`, `robotic_gripper`, `1578.67 px^2`, `0.1444%`).

4. **Q:** *Is the dataset class distribution balanced?*  
   **Tools:** `analyze_class_distribution` | **Chunks:** `class_distribution`, `dataset_splits`, `dataset_overview`  
   **Answer:** **No** (`is_balanced=False`). Max-to-min imbalance ratio is `2.152` (`226 / 105`), though normalized Shannon entropy is high (`0.955`).

5. **Q:** *What was the training loss during the final epoch?*  
   **Tools:** `analyze_training_metrics` | **Chunks:** `training_epochs_31_to_32`, `training_epochs_26_to_30`, `training_epochs_21_to_25`  
   **Answer:** Final epoch (**Epoch 32**, early-stopped): `train_loss=10.5712`, `val_loss=11.94853`, `val_mAP50=0.0932`, `val_mean_iou=0.6801`. Best checkpoint was Epoch 24 (`val_loss=11.5629`).

6. **Q:** *Are there any potential annotation errors?*  
   **Tools:** `audit_annotation_quality` | **Chunks:** `annotation_quality_audit`, `dataset_overview`, `dataset_splits`  
   **Answer:** Zero duplicate overlapping boxes (`IoU>=0.75`), zero missing segmentations, and zero unannotated images, **but 223 annotations have zero-shot confidence `<0.35`**, 10 are suspiciously small (`<0.5%`), and 2 exceed `92%` image area.

### Two Distinct Multi-Tool Call Scenarios

- **Scenario 1 — Bounding-Box Geometry & Small-Object Outlier Audit:**  
  - *Query:* `"Identify any suspiciously small bounding boxes under 0.5% image area and compute bbox area statistics."`  
  - *Tool Executed:* `compute_bbox_statistics_and_outliers()`  
  - *Result:* Returned min (`1578.67 px^2`), median (`149432.44 px^2`), mean (`230449.41 px^2`), max (`1309992.01 px^2`) across 476 boxes, and enumerated all 10 small-area outliers with exact pixel coordinates.
- **Scenario 2 — Class Imbalance & Training Convergence Cross-Audit:**  
  - *Query:* `"Check if the dataset class distribution is balanced and audit whether final training loss converged without errors."`  
  - *Tools Executed:* `analyze_class_distribution()`, `audit_annotation_quality()`, `analyze_training_metrics()`  
  - *Result:* Cross-referenced class imbalance (`ratio=2.152`), zero-shot confidence warnings (`223 < 0.35`), and Phase 2 convergence (`train_loss` reduced by `60.185`, `val_loss` reduced by `3.8957`, final generalization gap `1.3773`).

---

## 21. Limitations and Future Improvements

- **From-Scratch Dataset Scale:** Training a 7.2M-parameter detector from random initialization on 145 images limits `mAP@0.5` (`0.0932`) compared to larger datasets; collecting 1,000+ images, adding mosaic/mixup augmentations, and multi-anchor/CIoU assignment would substantially boost recall.
- **Zero-Shot Label Noise:** As surfaced by the Phase 3 auditor, 223 Grounding DINO boxes have confidence in `[0.28, 0.35)` and occasional industrial-cell CAD diagrams appear in Wikimedia categories. Integrating human-in-the-loop active filtering or raising confidence thresholds with multi-prompt ensembling would tighten ground-truth purity.
- **Cloud LLM Execution:** Because no `OPENAI_API_KEY` or `GEMINI_API_KEY` was configured in the execution environment, Phase 3 ran via the transparent `grounded-tool-router-fallback`. Supplying either key in `.env` immediately activates native LLM tool calling over the exact same `TOOL_SCHEMAS`.
