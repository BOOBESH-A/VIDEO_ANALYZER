"""Dense 1 fps frame sampling and CLIP ViT-B/32 FAISS index (Layer B, uncaptioned)."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np

from app.config import resolve_media_binary, settings
from app.gpu import has_cuda, release_gpu_memory
from app.schemas import ClipFrameEntry, ClipIndexMeta, VisualSegment
from app.storage import JsonStore
from app.visual.ocr import run_change_triggered_ocr, run_readable_ocr

DenseFrame = Tuple[float, float, Path]
DenseSamplerFn = Callable[[str | Path, str | Path, float, Optional[float]], List[DenseFrame]]
ClipImageEncoderFn = Callable[[List[Path]], np.ndarray]
ClipTextEncoderFn = Callable[[str], np.ndarray]


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def sample_dense_frames(
    video_path: str | Path,
    out_dir: str | Path,
    fps: float = settings.clip_fps,
    duration: Optional[float] = None,
) -> List[DenseFrame]:
    """Sample frames across the whole video at `fps` (default 1 fps) with [start, end] spans."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    pattern = str(dest / "dense_%06d.jpg")

    try:
        subprocess.run(
            [
                resolve_media_binary("ffmpeg"),
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"fps={fps}",
                "-q:v",
                "4",
                pattern,
            ],
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg not found; install FFmpeg") from e
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"ffmpeg dense sampling failed: {e}") from e

    step = 1.0 / fps
    files = sorted(dest.glob("dense_*.jpg"))
    frames: List[DenseFrame] = []
    for i, path in enumerate(files):
        start = i * step
        end = (i + 1) * step
        if duration is not None:
            if start >= duration:
                break
            end = min(end, float(duration))
        frames.append((start, max(start, end), path))
    return frames


class CLIPViTEmbedder:
    """Lazy-loading CLIP ViT-B/32 embedder (fp16 on T4 CUDA, float32 on CPU)."""

    def __init__(self, model_name: str = settings.clip_model_name) -> None:
        self.model_name = model_name
        self._model = None
        self._processor = None
        self._device = "cuda" if has_cuda() else "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._processor = CLIPProcessor.from_pretrained(self.model_name)
        self._model = CLIPModel.from_pretrained(self.model_name, torch_dtype=dtype).to(self._device)
        self._model.eval()

    def encode_images(self, paths: List[Path], batch_size: int = 32) -> np.ndarray:
        """Embed image frames in batches and return L2-normalized float32 vectors."""
        if not paths:
            return np.zeros((0, 512), dtype=np.float32)
        self._ensure_loaded()
        import torch
        from PIL import Image

        all_vecs: List[np.ndarray] = []
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            imgs = []
            for p in batch_paths:
                with Image.open(p) as raw:
                    imgs.append(raw.convert("RGB"))
            inputs = self._processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            if self._device == "cuda" and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].half()
            with torch.no_grad():
                feats = self._model.get_image_features(**inputs)
                tensor = feats.pooler_output if hasattr(feats, "pooler_output") else feats
            all_vecs.append(tensor.detach().float().cpu().numpy())
        return _l2_normalize(np.vstack(all_vecs))

    def encode_text(self, query: str) -> np.ndarray:
        """Embed a text query into the CLIP space (L2-normalized float32)."""
        self._ensure_loaded()
        import torch

        inputs = self._processor(text=[query], return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = self._model.get_text_features(**inputs)
            tensor = feats.pooler_output if hasattr(feats, "pooler_output") else feats
        return _l2_normalize(tensor.detach().float().cpu().numpy())[0]

    def unload(self) -> None:
        m, p = self._model, self._processor
        self._model = None
        self._processor = None
        release_gpu_memory(m, p)


class ClipFrameIndex:
    """Per-video dense 1 fps CLIP FAISS index with Drive-resumable JSON + .faiss storage."""

    def __init__(
        self,
        meta: ClipIndexMeta,
        index: Optional[faiss.IndexFlatIP],
    ) -> None:
        self.meta = meta
        self.index = index

    @staticmethod
    def _faiss_path(store: JsonStore, video_id: str) -> Path:
        return store.root / "clip_index" / f"{video_id}.faiss"

    @classmethod
    def exists_in_store(cls, video_id: str, store: JsonStore) -> bool:
        return store._path("clip_index", video_id).exists() and cls._faiss_path(store, video_id).exists()

    @classmethod
    def load(cls, video_id: str, store: JsonStore) -> Optional["ClipFrameIndex"]:
        meta = store.load("clip_index", video_id, ClipIndexMeta)
        if meta is None:
            return None
        fpath = cls._faiss_path(store, video_id)
        index = faiss.read_index(str(fpath)) if (meta.frame_count > 0 and fpath.exists()) else None
        return cls(meta=meta, index=index)

    def save(self, store: JsonStore) -> None:
        store.save("clip_index", self.meta.video_id, self.meta)
        if self.index is not None:
            fpath = self._faiss_path(store, self.meta.video_id)
            fpath.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self.index, str(fpath))

    def search_vector(self, query_vec: np.ndarray, top_k: int = 5) -> List[Tuple[ClipFrameEntry, float]]:
        if self.index is None or self.meta.frame_count == 0:
            return []
        q = _l2_normalize(query_vec)
        k = min(top_k, self.meta.frame_count)
        scores, indices = self.index.search(q, k)
        out: List[Tuple[ClipFrameEntry, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.meta.frames):
                continue
            out.append((self.meta.frames[int(idx)], float(score)))
        return out


def build_dense_clip_index(
    video_id: str,
    video_path: str | Path,
    work_dir: str | Path,
    store: JsonStore,
    duration: Optional[float] = None,
    fps: float = settings.clip_fps,
    model_name: str = settings.clip_model_name,
    sampler: DenseSamplerFn = sample_dense_frames,
    image_encoder: Optional[ClipImageEncoderFn] = None,
    run_dense_ocr: bool = False,
    ocr_fn: Optional[Callable[[Path], str]] = None,
    cleanup_frames: bool = True,
) -> ClipFrameIndex:
    """Build or load cached dense 1 fps CLIP index (embedded only, NOT captioned).

    When `run_dense_ocr=True`, also runs change-triggered OCR on the native-resolution
    1 fps frames before cleanup (CLIP still receives resized copies internally) and saves
    merged [start, end] OCR spans to `<data_dir>/ocr/<video_id>.json`.
    """
    ocr_already_saved = store._path("ocr", video_id).exists()
    if ClipFrameIndex.exists_in_store(video_id, store) and (not run_dense_ocr or ocr_already_saved):
        cached = ClipFrameIndex.load(video_id, store)
        if cached is not None:
            return cached

    dense_dir = Path(work_dir) / f"{video_id}_dense"
    embedder: Optional[CLIPViTEmbedder] = None
    try:
        dense_frames = sampler(video_path, dense_dir, fps, duration)
        frame_entries = [
            ClipFrameEntry(video_id=video_id, start=s, end=e) for s, e, _ in dense_frames
        ]
        paths = [p for _, _, p in dense_frames]

        if run_dense_ocr and not ocr_already_saved:
            ocr_spans: List[VisualSegment] = run_change_triggered_ocr(
                video_id=video_id,
                dense_frames=dense_frames,
                ocr_fn=ocr_fn or run_readable_ocr,
            )
            store.save("ocr", video_id, ocr_spans)

        if ClipFrameIndex.exists_in_store(video_id, store):
            cached = ClipFrameIndex.load(video_id, store)
            if cached is not None:
                return cached

        if not paths:
            meta = ClipIndexMeta(
                video_id=video_id,
                model_name=model_name,
                fps=fps,
                frame_count=0,
                dim=0,
                frames=[],
            )
            idx_obj = ClipFrameIndex(meta=meta, index=None)
            idx_obj.save(store)
            return idx_obj

        if image_encoder is not None:
            vecs = _l2_normalize(image_encoder(paths))
        else:
            embedder = CLIPViTEmbedder(model_name=model_name)
            vecs = embedder.encode_images(paths)

        dim = int(vecs.shape[1])
        faiss_idx = faiss.IndexFlatIP(dim)
        faiss_idx.add(vecs)

        meta = ClipIndexMeta(
            video_id=video_id,
            model_name=model_name,
            fps=fps,
            frame_count=len(frame_entries),
            dim=dim,
            frames=frame_entries,
        )
        idx_obj = ClipFrameIndex(meta=meta, index=faiss_idx)
        idx_obj.save(store)
        return idx_obj
    finally:
        if embedder is not None:
            embedder.unload()
        if cleanup_frames and dense_dir.exists():
            shutil.rmtree(dense_dir, ignore_errors=True)


def search_clip_frames(
    video_ids: List[str],
    query: str,
    store: JsonStore,
    top_k: int = 6,
    text_encoder: Optional[ClipTextEncoderFn] = None,
    model_name: str = settings.clip_model_name,
) -> List[Tuple[ClipFrameEntry, float]]:
    """Search dense 1 fps CLIP indexes across `video_ids` for frames matching `query`."""
    if not video_ids or not query.strip():
        return []

    loaded_indexes = [(vid, ClipFrameIndex.load(vid, store)) for vid in video_ids]
    valid_indexes = [idx for _, idx in loaded_indexes if idx is not None and idx.meta.frame_count > 0]
    if not valid_indexes:
        return []

    embedder: Optional[CLIPViTEmbedder] = None
    try:
        if text_encoder is not None:
            q_vec = text_encoder(query)
        else:
            embedder = CLIPViTEmbedder(model_name=model_name)
            q_vec = embedder.encode_text(query)

        hits: List[Tuple[ClipFrameEntry, float]] = []
        for clip_idx in valid_indexes:
            hits.extend(clip_idx.search_vector(q_vec, top_k=top_k))
        hits.sort(key=lambda x: -x[1])
        return hits[:top_k]
    finally:
        if embedder is not None:
            embedder.unload()
