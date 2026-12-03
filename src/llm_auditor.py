"""Phase 3: Agentic RAG Data Auditor with FAISS vector store and Python tool calling."""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.coco_utils import load_coco_json
from src.tools import (
    TOOL_REGISTRY,
    TOOL_SCHEMAS,
    analyze_class_distribution,
    analyze_training_metrics,
    audit_annotation_quality,
    compute_bbox_statistics_and_outliers,
    execute_tool_call,
    parse_coco_summary,
)
from src.utils import load_config, resolve_path, setup_logging


LOGGER = setup_logging("llm_auditor", log_file="logs/auditor.log")


@dataclass
class DocumentChunk:
    """Single text chunk stored in the FAISS vector index."""

    chunk_id: str
    source: str
    text: str


class EmbeddingBackend:
    """Dense sentence-transformer embedder with deterministic fallback if offline."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._st_model = None
        if model_name in {"hashing", "hashing-fallback", "offline"}:
            self.mode = "hashing-fallback"
            return

        self.mode = "sentence-transformers"
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(model_name)
            LOGGER.info("Loaded SentenceTransformer embedding model: %s", model_name)
        except Exception as exc:
            self.mode = "hashing-fallback"
            LOGGER.warning("Falling back to deterministic hashing embeddings (%s)", exc)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._st_model is not None:
            emb = self._st_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return emb.astype(np.float32)

        # Deterministic 384-d signed token-trigram projection fallback
        dim = 384
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-z0-9_]+", text.lower())
            for tok in tokens:
                idx = hash(tok) % dim
                vecs[row_idx, idx] += 1.0
            norm = float(np.linalg.norm(vecs[row_idx]))
            if norm > 0:
                vecs[row_idx] /= norm
        return vecs


def build_audit_chunks(cfg: dict[str, Any]) -> list[DocumentChunk]:
    """Ingest COCO JSON, splits, audit metadata, and training metrics into semantic chunks."""
    paths = cfg["paths"]
    coco_path = resolve_path(paths["annotations_file"])
    train_split_path = resolve_path(paths["train_split_file"])
    val_split_path = resolve_path(paths["val_split_file"])
    metrics_path = resolve_path(paths["training_metrics_file"])

    chunks: list[DocumentChunk] = []

    if coco_path.exists():
        coco = load_coco_json(coco_path)
        summary = parse_coco_summary(coco_path)
        dist = analyze_class_distribution(coco_path)
        bbox_stats = compute_bbox_statistics_and_outliers(coco_path)
        quality = audit_annotation_quality(coco_path)

        chunks.append(
            DocumentChunk(
                chunk_id="dataset_overview",
                source=str(coco_path),
                text=(
                    f"Dataset Overview: {summary['total_images']} images, "
                    f"{summary['total_annotations']} annotations across {summary['total_categories']} categories "
                    f"({', '.join(summary['categories'])}). Average annotations per image: "
                    f"{summary['avg_annotations_per_image']}. Schema valid: {summary['schema_valid']}. "
                    f"Images with zero annotations: {summary['images_with_zero_annotations']}."
                ),
            )
        )

        dist_lines = [
            f"{d['category']}: {d['count']} ({d['percentage']}%)" for d in dist["distribution"]
        ]
        chunks.append(
            DocumentChunk(
                chunk_id="class_distribution",
                source=str(coco_path),
                text=(
                    f"Category Class Distribution: {'; '.join(dist_lines)}. "
                    f"Highest annotation category: {dist['highest_category']} ({dist['highest_count']}). "
                    f"Imbalance ratio (max/min): {dist['imbalance_ratio_max_to_min']}. "
                    f"Normalized entropy: {dist['normalized_entropy']}. "
                    f"Balanced: {dist['is_balanced']}."
                ),
            )
        )

        chunks.append(
            DocumentChunk(
                chunk_id="bbox_geometry_outliers",
                source=str(coco_path),
                text=(
                    f"Bounding Box Statistics: total boxes={bbox_stats['total_boxes']}, "
                    f"pixel area min={bbox_stats['area_px_stats']['min']}, "
                    f"median={bbox_stats['area_px_stats']['median']}, "
                    f"mean={bbox_stats['area_px_stats']['mean']}, "
                    f"max={bbox_stats['area_px_stats']['max']}. "
                    f"Suspiciously small boxes (<{bbox_stats['thresholds']['small_pixel_threshold']} px or "
                    f"<{bbox_stats['thresholds']['small_area_ratio_threshold']*100:.2f}% area): "
                    f"{bbox_stats['suspiciously_small_count']}. "
                    f"Suspiciously large boxes (>92% image): {bbox_stats['suspiciously_large_count']}. "
                    f"Extreme aspect ratio (>8:1): {bbox_stats['extreme_aspect_ratio_count']}."
                ),
            )
        )

        if bbox_stats["suspiciously_small_samples"]:
            small_desc = "; ".join(
                f"ann_id={s['annotation_id']} ({s['file_name']}, {s['category']}, "
                f"area={s['bbox_area_px']}px, {s['relative_area_pct']}%)"
                for s in bbox_stats["suspiciously_small_samples"]
            )
            chunks.append(
                DocumentChunk(
                    chunk_id="small_bbox_samples",
                    source=str(coco_path),
                    text=f"Suspiciously Small Bounding Box Samples: {small_desc}.",
                )
            )

        chunks.append(
            DocumentChunk(
                chunk_id="annotation_quality_audit",
                source=str(coco_path),
                text=(
                    f"Annotation Quality Audit (model={quality['auto_annotation_model']}): "
                    f"duplicate overlapping boxes (IoU>=0.75)={quality['duplicate_overlap_count']}, "
                    f"low confidence annotations (<{quality['low_confidence_threshold']})={quality['low_confidence_count']}, "
                    f"missing segmentations={quality['missing_segmentation_count']}, "
                    f"zero-annotation images={quality['images_with_zero_annotations']}."
                ),
            )
        )

        # Group per-image records into compact chunks of 10 images each
        cat_lookup = {int(c["id"]): c["name"] for c in coco["categories"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in coco["annotations"]:
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        imgs = coco["images"]
        for start in range(0, len(imgs), 10):
            batch_imgs = imgs[start : start + 10]
            lines = []
            for im in batch_imgs:
                iid = int(im["id"])
                ians = anns_by_img.get(iid, [])
                cats = [cat_lookup.get(int(a["category_id"]), "?") for a in ians]
                scores = [round(float(a.get("score", 0.0)), 2) for a in ians if "score" in a]
                lines.append(
                    f"img_id={iid} {im['file_name']} ({im['width']}x{im['height']}): "
                    f"{len(ians)} anns {cats}, scores={scores}"
                )
            chunks.append(
                DocumentChunk(
                    chunk_id=f"image_batch_{start // 10 + 1}",
                    source=str(coco_path),
                    text="Image Annotation Batch: " + " | ".join(lines),
                )
            )

    if train_split_path.exists() and val_split_path.exists():
        tr = load_coco_json(train_split_path)
        va = load_coco_json(val_split_path)
        chunks.append(
            DocumentChunk(
                chunk_id="dataset_splits",
                source=f"{train_split_path} | {val_split_path}",
                text=(
                    f"Dataset Train/Val Splits: train={len(tr['images'])} images / "
                    f"{len(tr['annotations'])} annotations; val={len(va['images'])} images / "
                    f"{len(va['annotations'])} annotations."
                ),
            )
        )

    if metrics_path.exists():
        tm = analyze_training_metrics(metrics_path)
        if "error" not in tm:
            arch = tm.get("architecture", {})
            fin = tm.get("final_epoch_metrics", {})
            best = tm.get("best_epoch_metrics", {})
            chunks.append(
                DocumentChunk(
                    chunk_id="training_summary",
                    source=str(metrics_path),
                    text=(
                        f"Phase 2 Training Summary: model={arch.get('model_name')}, "
                        f"params={arch.get('total_parameters')}, device={tm.get('device')}, "
                        f"epochs_completed={tm.get('epochs_completed')}, early_stopped={tm.get('early_stopped')}, "
                        f"best_epoch={tm.get('best_epoch')} (val_loss={tm.get('best_val_loss')}, "
                        f"mAP50={best.get('val_mAP50')}, mean_iou={best.get('val_mean_iou')}). "
                        f"Final epoch ({fin.get('epoch')}): train_loss={fin.get('train_loss')}, "
                        f"val_loss={fin.get('val_loss')}, val_mAP50={fin.get('val_mAP50')}, "
                        f"val_mean_iou={fin.get('val_mean_iou')}, lr={fin.get('lr')}."
                    ),
                )
            )

            raw_m = json.loads(metrics_path.read_text(encoding="utf-8"))
            hist = raw_m.get("history", [])
            for start in range(0, len(hist), 5):
                sub = hist[start : start + 5]
                ep_lines = [
                    f"ep{h['epoch']}: tr_loss={h['train_loss']}, val_loss={h['val_loss']}, "
                    f"mAP50={h['val_mAP50']}, mIoU={h['val_mean_iou']}, lr={h['lr']}"
                    for h in sub
                ]
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"training_epochs_{sub[0]['epoch']}_to_{sub[-1]['epoch']}",
                        source=str(metrics_path),
                        text="Training Epoch History: " + " | ".join(ep_lines),
                    )
                )

    return chunks


class AgenticDataAuditor:
    """RAG + Python Function-Calling Data Auditor for COCO datasets and training metrics."""

    def __init__(self, cfg: dict[str, Any] | None = None, rebuild_index: bool = False) -> None:
        self.cfg = cfg or load_config()
        self.store_dir = resolve_path(self.cfg["paths"]["vector_store_dir"])
        self.embedder = EmbeddingBackend(self.cfg["auditor"]["embedding_model"])
        self.chunks: list[DocumentChunk] = []
        self.index: faiss.IndexFlatIP | None = None

        if rebuild_index or not (self.store_dir / "index.faiss").exists():
            self.build_and_save_index()
        else:
            self.load_index()

    def build_and_save_index(self) -> None:
        """Ingest project data, compute embeddings, and persist FAISS vector index."""
        self.chunks = build_audit_chunks(self.cfg)
        if not self.chunks:
            raise RuntimeError("No data chunks available to index. Run Phase 1/2 first.")

        texts = [c.text for c in self.chunks]
        embeddings = self.embedder.encode(texts)
        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        self.store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.store_dir / "index.faiss"))
        chunks_payload = [
            {"chunk_id": c.chunk_id, "source": c.source, "text": c.text} for c in self.chunks
        ]
        (self.store_dir / "chunks.json").write_text(json.dumps(chunks_payload, indent=2), encoding="utf-8")
        LOGGER.info("Built FAISS index with %d chunks (dim=%d) at %s", len(self.chunks), dim, self.store_dir)

    def load_index(self) -> None:
        """Load persisted FAISS index and chunk metadata from disk."""
        self.index = faiss.read_index(str(self.store_dir / "index.faiss"))
        raw_chunks = json.loads((self.store_dir / "chunks.json").read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk(**c) for c in raw_chunks]
        LOGGER.info("Loaded FAISS index (%d chunks) from %s", len(self.chunks), self.store_dir)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        """Retrieve top-K semantically similar chunks from FAISS."""
        if self.index is None or not self.chunks:
            self.build_and_save_index()
        assert self.index is not None
        k = min(int(top_k or self.cfg["auditor"]["top_k_retrieval"]), len(self.chunks))
        q_emb = self.embedder.encode([query])
        scores, indices = self.index.search(q_emb, k)
        results: list[dict[str, Any]] = []
        for sc, idx in zip(scores[0].tolist(), indices[0].tolist()):
            if idx < 0 or idx >= len(self.chunks):
                continue
            ch = self.chunks[idx]
            results.append(
                {
                    "chunk_id": ch.chunk_id,
                    "source": ch.source,
                    "score": round(float(sc), 4),
                    "text": ch.text,
                }
            )
        return results

    def _run_tool(self, tool_name: str, tool_args: dict[str, Any] | None = None) -> str:
        """Execute a Python tool with default file paths bound to `self.cfg`."""
        args = dict(tool_args or {})
        paths = self.cfg["paths"]
        if tool_name in {
            "parse_coco_summary",
            "analyze_class_distribution",
            "compute_bbox_statistics_and_outliers",
        } and "coco_path" not in args:
            args["coco_path"] = paths["annotations_file"]
        elif tool_name == "audit_annotation_quality":
            args.setdefault("coco_path", paths["annotations_file"])
            args.setdefault("audit_path", paths["audit_metadata_file"])
        elif tool_name == "analyze_training_metrics" and "metrics_path" not in args:
            args["metrics_path"] = paths["training_metrics_file"]
        return execute_tool_call(tool_name, args)

    def _select_tools_heuristic(self, query: str) -> list[tuple[str, dict[str, Any]]]:
        """Deterministic intent-to-tool router used when no cloud LLM API key is active."""
        q = query.lower()
        selected: list[tuple[str, dict[str, Any]]] = []

        if re.search(r"\b(how many|count|number of images|overview|total)\b", q):
            selected.append(("parse_coco_summary", {}))
        if re.search(r"\b(category|class|balanced|imbalance|highest|distribution)\b", q):
            selected.append(("analyze_class_distribution", {}))
        if re.search(r"\b(small|bbox|bounding box|area|aspect|size|outlier)\b", q) or "bounding boxes" in q:
            selected.append(("compute_bbox_statistics_and_outliers", {}))
        if re.search(r"\b(error|errors|quality|duplicate|confidence|audit|issue|wrong)\b", q):
            selected.append(("audit_annotation_quality", {}))
        if re.search(r"\b(loss|epoch|train|training|val|validation|map|iou|learning rate|metric|converged)\b", q):
            selected.append(("analyze_training_metrics", {}))

        if not selected:
            selected.append(("parse_coco_summary", {}))
            selected.append(("analyze_training_metrics", {}))
        return selected

    def _query_openai(self, query: str, retrieved: list[dict[str, Any]]) -> dict[str, Any]:
        from openai import OpenAI

        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        context_block = "\n".join(f"[{r['chunk_id']}] {r['text']}" for r in retrieved)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an AI Data Auditing Engineer. Answer questions strictly using the retrieved "
                    "RAG context and the outputs of the Python auditing tools. Never invent numbers. "
                    "Always call the appropriate tool(s) to verify exact statistics before answering."
                ),
            },
            {
                "role": "user",
                "content": f"Retrieved Context:\n{context_block}\n\nQuestion: {query}",
            },
        ]

        tool_calls_log: list[dict[str, Any]] = []
        for _ in range(4):
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOL_SCHEMAS,
                tool_choice="auto",
                temperature=0.0,
            )
            msg = resp.choices[0].message
            if not msg.tool_calls:
                return {
                    "provider": f"openai:{model}",
                    "answer": msg.content or "",
                    "tool_calls": tool_calls_log,
                    "retrieved_chunks": retrieved,
                }

            messages.append(msg.model_dump())
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments or "{}")
                out_str = self._run_tool(fn_name, fn_args)
                tool_calls_log.append({"tool": fn_name, "arguments": fn_args, "output": json.loads(out_str)})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": out_str,
                    }
                )

        return {
            "provider": f"openai:{model}",
            "answer": "Reached maximum tool-calling iterations.",
            "tool_calls": tool_calls_log,
            "retrieved_chunks": retrieved,
        }

    def _query_gemini(self, query: str, retrieved: list[dict[str, Any]]) -> dict[str, Any]:
        from google import genai
        from google.genai import types

        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        client = genai.Client(api_key=api_key)
        model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        context_block = "\n".join(f"[{r['chunk_id']}] {r['text']}" for r in retrieved)

        tool_funcs = list(TOOL_REGISTRY.values())
        tool_calls_log: list[dict[str, Any]] = []
        system_instruction = (
            "You are an AI Data Auditing Engineer for the Industrial Robotic Arms dataset and PyTorch training pipeline. "
            "Whenever the user asks about the dataset, bounding boxes, categories, annotation quality, or training metrics, "
            "you MUST call the appropriate Python auditing tool(s) first to compute live exact statistics rather than relying "
            "only on retrieved text summaries. Never invent numbers. If the question is unrelated to the dataset or training, "
            "briefly state that you are a dataset/training auditor and decline off-topic queries."
        )
        prompt = f"Retrieved RAG Context:\n{context_block}\n\nUser Question: {query}"

        # Manual tool loop with automatic function execution disabled so we capture full tool call traces
        contents: list[Any] = [prompt]
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=tool_funcs,
            temperature=0.0,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        for _ in range(4):
            resp = client.models.generate_content(model=model, contents=contents, config=config)
            fcalls = resp.function_calls
            if not fcalls:
                return {
                    "provider": f"gemini:{model}",
                    "answer": resp.text or "",
                    "tool_calls": tool_calls_log,
                    "retrieved_chunks": retrieved,
                }

            contents.append(resp.candidates[0].content)
            fn_parts = []
            for fc in fcalls:
                fn_args = dict(fc.args) if fc.args else {}
                out_str = self._run_tool(fc.name, fn_args)
                out_obj = json.loads(out_str)
                tool_calls_log.append({"tool": fc.name, "arguments": fn_args, "output": out_obj})
                fn_parts.append(
                    types.Part.from_function_response(name=fc.name, response={"result": out_obj})
                )
            contents.append(types.Content(role="user", parts=fn_parts))

        return {
            "provider": f"gemini:{model}",
            "answer": "Reached maximum tool-calling iterations.",
            "tool_calls": tool_calls_log,
            "retrieved_chunks": retrieved,
        }

    def _synthesize_grounded_fallback(
        self,
        query: str,
        retrieved: list[dict[str, Any]],
        tool_calls_log: list[dict[str, Any]],
    ) -> str:
        """Synthesize a concise, strictly grounded answer directly from tool outputs and RAG chunks."""
        lines: list[str] = [
            "Mode: Grounded Tool-Router + FAISS RAG Fallback (no external LLM API key configured).",
            f"Retrieved FAISS chunks: {', '.join(r['chunk_id'] for r in retrieved[:3])}.",
        ]

        for tc in tool_calls_log:
            name = tc["tool"]
            out = tc["output"]
            if "error" in out:
                lines.append(f"- Tool `{name}` error: {out['error']}")
                continue

            if name == "parse_coco_summary":
                lines.append(
                    f"- Dataset Summary (`parse_coco_summary`): {out['total_images']} images, "
                    f"{out['total_annotations']} annotations across {out['total_categories']} categories "
                    f"({', '.join(out['categories'])}), avg {out['avg_annotations_per_image']} annotations/image, "
                    f"schema_valid={out['schema_valid']}."
                )
            elif name == "analyze_class_distribution":
                dist_str = ", ".join(
                    f"{d['category']}: {d['count']} ({d['percentage']}%)" for d in out["distribution"]
                )
                lines.append(
                    f"- Class Distribution (`analyze_class_distribution`): {dist_str}. "
                    f"Highest category is `{out['highest_category']}` ({out['highest_count']} annotations). "
                    f"Imbalance ratio={out['imbalance_ratio_max_to_min']}, "
                    f"normalized_entropy={out['normalized_entropy']}, balanced={out['is_balanced']}."
                )
            elif name == "compute_bbox_statistics_and_outliers":
                st = out["area_px_stats"]
                lines.append(
                    f"- Bounding Box Stats (`compute_bbox_statistics_and_outliers`): {out['total_boxes']} boxes; "
                    f"area(px^2) min={st['min']}, median={st['median']}, mean={st['mean']}, max={st['max']}. "
                    f"Suspiciously small boxes: {out['suspiciously_small_count']} "
                    f"(thresh: <{out['thresholds']['small_pixel_threshold']} px^2 or "
                    f"<{out['thresholds']['small_area_ratio_threshold']*100:.2f}% of image); "
                    f"suspiciously large (>92%): {out['suspiciously_large_count']}; "
                    f"extreme aspect ratio (>8:1): {out['extreme_aspect_ratio_count']}."
                )
                if out["suspiciously_small_samples"]:
                    top = out["suspiciously_small_samples"][:3]
                    s_txt = "; ".join(
                        f"ann#{s['annotation_id']} ({s['file_name']}, {s['category']}, "
                        f"{s['bbox_area_px']}px^2, {s['relative_area_pct']}%)"
                        for s in top
                    )
                    lines.append(f"  Smallest examples: {s_txt}.")
            elif name == "audit_annotation_quality":
                lines.append(
                    f"- Annotation Quality (`audit_annotation_quality`): "
                    f"duplicate_overlaps(IoU>=0.75)={out['duplicate_overlap_count']}, "
                    f"low_confidence(<{out['low_confidence_threshold']})={out['low_confidence_count']}, "
                    f"suspiciously_small={out['suspiciously_small_count']}, "
                    f"suspiciously_large={out['suspiciously_large_count']}, "
                    f"missing_segmentations={out['missing_segmentation_count']}, "
                    f"zero_annotation_images={out['images_with_zero_annotations']}."
                )
            elif name == "analyze_training_metrics":
                fin = out.get("final_epoch_metrics", {})
                best = out.get("best_epoch_metrics", {})
                lines.append(
                    f"- Training Metrics (`analyze_training_metrics`): completed {out.get('epochs_completed')} epochs "
                    f"(early_stopped={out.get('early_stopped')}). "
                    f"Final epoch ({fin.get('epoch')}): train_loss={fin.get('train_loss')}, "
                    f"val_loss={fin.get('val_loss')}, val_mAP50={fin.get('val_mAP50')}, "
                    f"val_mean_iou={fin.get('val_mean_iou')}. "
                    f"Best checkpoint at epoch {out.get('best_epoch')}: val_loss={out.get('best_val_loss')}, "
                    f"val_mAP50={best.get('val_mAP50')}."
                )

        return "\n".join(lines)

    def ask(self, query: str) -> dict[str, Any]:
        """Answer a natural-language auditing question using FAISS RAG + Python tool calling."""
        retrieved = self.retrieve(query)
        provider_pref = os.environ.get("LLM_PROVIDER", "auto").lower()

        if provider_pref in ("auto", "openai") and os.environ.get("OPENAI_API_KEY"):
            try:
                return self._query_openai(query, retrieved)
            except Exception as exc:
                LOGGER.warning("OpenAI tool-calling failed (%s); falling back.", exc)

        if provider_pref in ("auto", "gemini") and (
            os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        ):
            try:
                return self._query_gemini(query, retrieved)
            except Exception as exc:
                LOGGER.warning("Gemini tool-calling failed (%s); falling back.", exc)

        # Transparent grounded fallback executing real Python tools + FAISS retrieval
        selected_tools = self._select_tools_heuristic(query)
        tool_calls_log: list[dict[str, Any]] = []
        for tool_name, tool_args in selected_tools:
            out_str = self._run_tool(tool_name, tool_args)
            tool_calls_log.append(
                {
                    "tool": tool_name,
                    "arguments": tool_args,
                    "output": json.loads(out_str),
                }
            )

        answer = self._synthesize_grounded_fallback(query, retrieved, tool_calls_log)
        return {
            "provider": "grounded-tool-router-fallback",
            "answer": answer,
            "tool_calls": tool_calls_log,
            "retrieved_chunks": retrieved,
        }


DEMO_QUESTIONS = [
    "How many images are present in the dataset?",
    "Which category has the highest number of annotations?",
    "Are there suspiciously small bounding boxes?",
    "Is the dataset class distribution balanced?",
    "What was the training loss during the final epoch?",
    "Are there any potential annotation errors?",
]


def run_demo(auditor: AgenticDataAuditor, out_dir: Path) -> dict[str, Any]:
    """Run all 6 benchmark auditing queries plus 2 explicit multi-tool scenarios."""
    out_dir.mkdir(parents=True, exist_ok=True)
    qa_results: list[dict[str, Any]] = []

    for q in DEMO_QUESTIONS:
        res = auditor.ask(q)
        qa_results.append({"question": q, **res})
        LOGGER.info("Q: %s\nProvider: %s\nTools called: %s\nAnswer:\n%s\n%s",
                    q,
                    res["provider"],
                    [tc["tool"] for tc in res["tool_calls"]],
                    res["answer"],
                    "-" * 70)

    # Explicit 2 distinct tool-calling scenarios
    scenario_1 = auditor.ask(
        "Identify any suspiciously small bounding boxes under 0.5% image area and compute bbox area statistics."
    )
    scenario_2 = auditor.ask(
        "Check if the dataset class distribution is balanced and audit whether final training loss converged without errors."
    )

    payload = {
        "benchmark_queries": qa_results,
        "tool_call_scenario_1": {
            "title": "Scenario 1: Bounding-Box Geometry & Small-Object Outlier Audit",
            "query": "Identify any suspiciously small bounding boxes under 0.5% image area and compute bbox area statistics.",
            **scenario_1,
        },
        "tool_call_scenario_2": {
            "title": "Scenario 2: Class Imbalance & Training Convergence Cross-Audit",
            "query": "Check if the dataset class distribution is balanced and audit whether final training loss converged without errors.",
            **scenario_2,
        },
    }

    json_out = out_dir / "auditor_demo_output.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Saved Phase 3 auditor demo results to %s", json_out)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Agentic RAG Data Auditor CLI.")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild FAISS vector store.")
    parser.add_argument("--demo", action="store_true", help="Run benchmark queries and tool-call demos.")
    parser.add_argument("--query", type=str, default=None, help="Ask a single natural-language question.")
    args = parser.parse_args()

    cfg = load_config()
    auditor = AgenticDataAuditor(cfg=cfg, rebuild_index=args.rebuild_index)

    if args.query:
        res = auditor.ask(args.query)
        print(json.dumps(res, indent=2))
        return

    if args.demo:
        run_demo(auditor, resolve_path(cfg["paths"]["logs_dir"]))
        return

    # Interactive REPL
    print("Augle AI Agentic Data Auditor (type 'exit' to quit)")
    while True:
        try:
            q = input("\nAudit Query> ").strip()
        except EOFError:
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        res = auditor.ask(q)
        print(f"\n[Provider: {res['provider']} | Tools: {[t['tool'] for t in res['tool_calls']]}]")
        print(res["answer"])


if __name__ == "__main__":
    main()
