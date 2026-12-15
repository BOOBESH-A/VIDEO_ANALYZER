"""FAISS-backed vector search and Drive persistence over timestamped AudioSegment and VisualSegment windows."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np

from app.config import settings
from app.relations.service import EmbedderFn, SentenceTransformerEmbedder
from app.schemas import AudioSegment, Source, VisualSegment, WindowEntry, WindowIndexMeta
from app.storage import JsonStore


@dataclass(frozen=True)
class IndexedSegment:
    """A searchable segment with a stable reference ID and exact timestamped Source."""

    ref_id: str
    text: str
    source: Source


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def build_window_entries(
    video_ids: List[str],
    audio_by_video: Dict[str, List[AudioSegment]],
    visual_by_video: Dict[str, List[VisualSegment]],
) -> List[IndexedSegment]:
    """Collect searchable audio windows and visual caption/OCR segments for `video_ids`."""
    entries: List[IndexedSegment] = []
    for vid in video_ids:
        for i, seg in enumerate(audio_by_video.get(vid, [])):
            txt = seg.text.strip()
            if not txt:
                continue
            entries.append(
                IndexedSegment(
                    ref_id=f"{vid}_A{i}",
                    text=txt,
                    source=Source(
                        video_id=vid,
                        start=seg.start,
                        end=seg.end,
                        modality="audio",
                    ),
                )
            )
        for j, seg in enumerate(visual_by_video.get(vid, [])):
            parts = []
            if seg.caption.strip():
                parts.append(seg.caption.strip())
            if seg.ocr_text.strip():
                parts.append(f"OCR: {seg.ocr_text.strip()}")
            txt = " | ".join(parts)
            if not txt:
                continue
            entries.append(
                IndexedSegment(
                    ref_id=f"{vid}_V{j}",
                    text=txt,
                    source=Source(
                        video_id=vid,
                        start=seg.start,
                        end=seg.end,
                        modality="visual",
                    ),
                )
            )
    return entries


class SegmentIndex:
    """FAISS inner-product (cosine) index over multi-video windows with JSON+FAISS persistence."""

    def __init__(
        self,
        segments: List[IndexedSegment],
        embedder: Optional[EmbedderFn] = None,
        faiss_index: Optional[faiss.IndexFlatIP] = None,
        dim: int = 0,
    ) -> None:
        self._segments = list(segments)
        self._by_ref: Dict[str, IndexedSegment] = {s.ref_id: s for s in self._segments}
        self._embedder = embedder
        self._index: Optional[faiss.IndexFlatIP] = faiss_index
        self._dim: int = dim

        if self._segments and self._index is None:
            use_embedder = self._embedder or SentenceTransformerEmbedder()
            self._embedder = use_embedder
            vecs = _l2_normalize(use_embedder([s.text for s in self._segments]))
            self._dim = int(vecs.shape[1])
            self._index = faiss.IndexFlatIP(self._dim)
            self._index.add(vecs)

    @classmethod
    def from_group_segments(
        cls,
        video_ids: List[str],
        audio_by_video: Dict[str, List[AudioSegment]],
        visual_by_video: Dict[str, List[VisualSegment]],
        embedder: Optional[EmbedderFn] = None,
    ) -> "SegmentIndex":
        """Build a FAISS index from all audio and visual segments belonging to `video_ids`."""
        entries = build_window_entries(video_ids, audio_by_video, visual_by_video)
        return cls(entries, embedder=embedder)

    @staticmethod
    def _faiss_path(store: JsonStore, scope_id: str) -> Path:
        return store.root / "window_index" / f"{scope_id}.faiss"

    @classmethod
    def exists_in_store(cls, scope_id: str, store: JsonStore) -> bool:
        return store._path("window_index", scope_id).exists()

    def save(
        self,
        scope_id: str,
        store: JsonStore,
        model_name: str = settings.embedding_model,
    ) -> None:
        meta = WindowIndexMeta(
            scope_id=scope_id,
            model_name=model_name,
            window_count=len(self._segments),
            dim=self._dim,
            windows=[
                WindowEntry(ref_id=s.ref_id, text=s.text, source=s.source)
                for s in self._segments
            ],
        )
        store.save("window_index", scope_id, meta)
        if self._index is not None:
            fpath = self._faiss_path(store, scope_id)
            fpath.parent.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(fpath))

    @classmethod
    def load(
        cls,
        scope_id: str,
        store: JsonStore,
        embedder: Optional[EmbedderFn] = None,
    ) -> Optional["SegmentIndex"]:
        meta = store.load("window_index", scope_id, WindowIndexMeta)
        if meta is None:
            return None
        segs = [IndexedSegment(ref_id=w.ref_id, text=w.text, source=w.source) for w in meta.windows]
        fpath = cls._faiss_path(store, scope_id)
        fidx = faiss.read_index(str(fpath)) if (meta.window_count > 0 and fpath.exists()) else None
        return cls(segs, embedder=embedder, faiss_index=fidx, dim=meta.dim)

    def all_segments(self) -> List[IndexedSegment]:
        return list(self._segments)

    def get(self, ref_id: str) -> Optional[IndexedSegment]:
        return self._by_ref.get(ref_id)

    def search(
        self,
        query: str,
        top_k: int = 8,
        video_ids: Optional[Set[str]] = None,
    ) -> List[Tuple[IndexedSegment, float]]:
        """Return up to `top_k` segments ranked by cosine similarity."""
        if not self._segments or self._index is None or not query.strip():
            return []
        use_embedder = self._embedder or SentenceTransformerEmbedder()
        self._embedder = use_embedder
        q_vec = _l2_normalize(use_embedder([query]))
        k = min(len(self._segments), max(top_k * 3, top_k) if video_ids else top_k)
        scores, indices = self._index.search(q_vec, k)

        results: List[Tuple[IndexedSegment, float]] = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0:
                continue
            seg = self._segments[int(idx)]
            if video_ids is not None and seg.source.video_id not in video_ids:
                continue
            results.append((seg, float(score)))
            if len(results) >= top_k:
                break
        return results


def ensure_video_window_index(
    video_id: str,
    audio_segments: List[AudioSegment],
    visual_segments: List[VisualSegment],
    store: JsonStore,
    embedder: Optional[EmbedderFn] = None,
) -> SegmentIndex:
    """Load persisted per-video window index from Drive/store, or build and save it."""
    if SegmentIndex.exists_in_store(video_id, store):
        cached = SegmentIndex.load(video_id, store, embedder=embedder)
        if cached is not None:
            return cached
    idx = SegmentIndex.from_group_segments(
        [video_id], {video_id: audio_segments}, {video_id: visual_segments}, embedder=embedder
    )
    idx.save(video_id, store)
    return idx
