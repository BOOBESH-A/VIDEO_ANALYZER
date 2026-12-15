"""Hybrid three-way retrieval (BM25 + rapidfuzz + MiniLM) and query-aware Reciprocal Rank Fusion."""
from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz

from app.explain.retriever import IndexedSegment, SegmentIndex
from app.relations.service import EmbedderFn
from app.schemas import AudioSegment, Source, VisualSegment
from app.storage import JsonStore
from app.visual.clip_index import ClipTextEncoderFn, search_clip_frames

_TOK_RE = re.compile(r"[a-z0-9_.\-]+")
_TEXT_CUE_RE = re.compile(
    r'["\'\u201c\u201d]|\b(says|say|said|label|button|text|title|code|error|written|read|screen|menu|tab)\b|[0-9]+',
    re.IGNORECASE,
)
_VISUAL_CUE_RE = re.compile(
    r"\b(diagram|red|blue|green|yellow|orange|purple|chart|graph|arrow|person|wearing|color|looks like|shown|picture|icon)\b",
    re.IGNORECASE,
)


def classify_query_weights(question: str) -> Dict[str, float]:
    """Route queries by boosting OCR for text/quote/number queries and CLIP for visual queries."""
    w_transcript = 1.0
    w_ocr = 1.0
    w_clip = 0.9

    if _TEXT_CUE_RE.search(question):
        w_ocr = 2.0
    if _VISUAL_CUE_RE.search(question):
        w_clip = 2.0

    return {"transcript": w_transcript, "ocr": w_ocr, "clip": w_clip}


def _tokenize(text: str) -> List[str]:
    return _TOK_RE.findall(text.lower())


def _bm25_scores(segments: List[IndexedSegment], query: str) -> List[float]:
    if not segments:
        return []
    q_toks = _tokenize(query)
    if not q_toks:
        return [0.0] * len(segments)
    corpus = [_tokenize(s.text) or ["_empty_"] for s in segments]
    bm25 = BM25Okapi(corpus)
    return [float(x) for x in bm25.get_scores(q_toks)]


def _fuzzy_scores(segments: List[IndexedSegment], query: str) -> List[float]:
    if not segments or not query.strip():
        return [0.0] * len(segments)
    q_low = query.lower().strip()
    scores: List[float] = []
    for s in segments:
        t_low = s.text.lower()
        p_ratio = fuzz.partial_ratio(q_low, t_low)
        ts_ratio = fuzz.token_set_ratio(q_low, t_low)
        scores.append(max(p_ratio, ts_ratio) / 100.0)
    return scores


def _rank_text_and_fuzzy(
    segments: List[IndexedSegment],
    query: str,
    embedder: EmbedderFn,
    include_fuzzy: bool,
    top_n: int = 12,
) -> List[Tuple[IndexedSegment, float]]:
    """Rank segments using BM25 + MiniLM (+ rapidfuzz fuzzy match for OCR)."""
    if not segments:
        return []

    bm25 = _bm25_scores(segments, query)
    max_bm = max(bm25) if bm25 else 1.0
    bm_norm = [b / max_bm if max_bm > 0 else 0.0 for b in bm25]

    idx = SegmentIndex(segments, embedder=embedder)
    sem_hits = {seg.ref_id: max(0.0, sc) for seg, sc in idx.search(query, top_k=len(segments))}

    fz = _fuzzy_scores(segments, query) if include_fuzzy else [0.0] * len(segments)

    scored: List[Tuple[IndexedSegment, float]] = []
    for i, seg in enumerate(segments):
        sem = sem_hits.get(seg.ref_id, 0.0)
        if include_fuzzy:
            combined = 0.35 * bm_norm[i] + 0.40 * fz[i] + 0.25 * sem
        else:
            combined = 0.40 * bm_norm[i] + 0.60 * sem
        scored.append((seg, combined))

    scored.sort(key=lambda x: -x[1])
    return scored[:top_n]


def fused_retrieve(
    query: str,
    video_ids: List[str],
    store: JsonStore,
    embedder: EmbedderFn,
    clip_text_encoder: Optional[ClipTextEncoderFn] = None,
    top_k: int = 8,
    rrf_k: int = 60,
) -> List[Tuple[IndexedSegment, float]]:
    """Fuse Transcript (BM25+MiniLM), OCR (BM25+rapidfuzz+MiniLM), and CLIP via RRF with per-video quota."""
    if not video_ids:
        return []

    transcript_segs: List[IndexedSegment] = []
    ocr_segs: List[IndexedSegment] = []

    for vid in video_ids:
        for i, a in enumerate(store.load_list("audio", vid, AudioSegment)):
            if a.text.strip():
                transcript_segs.append(
                    IndexedSegment(
                        ref_id=f"{vid}_A{i}",
                        text=a.text.strip(),
                        source=Source(video_id=vid, start=a.start, end=a.end, modality="audio"),
                    )
                )

        # Combine sparse visual captions/OCR + dense change-triggered OCR spans
        dense_ocr = store.load_list("ocr", vid, VisualSegment)
        sparse_vis = store.load_list("visual", vid, VisualSegment)
        for j, v in enumerate(sparse_vis):
            parts = [p for p in [v.caption.strip(), f"OCR: {v.ocr_text.strip()}" if v.ocr_text.strip() else ""] if p]
            if parts:
                ocr_segs.append(
                    IndexedSegment(
                        ref_id=f"{vid}_V{j}",
                        text=" | ".join(parts),
                        source=Source(video_id=vid, start=v.start, end=v.end, modality="visual"),
                    )
                )
        for m, dv in enumerate(dense_ocr):
            if dv.ocr_text.strip():
                ocr_segs.append(
                    IndexedSegment(
                        ref_id=f"{vid}_OCR{m}",
                        text=dv.ocr_text.strip(),
                        source=Source(video_id=vid, start=dv.start, end=dv.end, modality="visual"),
                    )
                )

    weights = classify_query_weights(query)
    t_ranked = _rank_text_and_fuzzy(transcript_segs, query, embedder, include_fuzzy=False, top_n=top_k * 2)
    o_ranked = _rank_text_and_fuzzy(ocr_segs, query, embedder, include_fuzzy=True, top_n=top_k * 2)

    clip_hits = search_clip_frames(
        video_ids, query, store=store, top_k=top_k, text_encoder=clip_text_encoder
    )
    c_ranked: List[Tuple[IndexedSegment, float]] = [
        (
            IndexedSegment(
                ref_id=f"{cf.video_id}_CLIP{i}",
                text=f"Visual frame match at {cf.start:.1f}-{cf.end:.1f}s (CLIP sim={sc:.2f})",
                source=Source(video_id=cf.video_id, start=cf.start, end=cf.end, modality="visual"),
            ),
            sc,
        )
        for i, (cf, sc) in enumerate(clip_hits)
    ]

    rrf_scores: Dict[str, float] = {}
    seg_by_ref: Dict[str, IndexedSegment] = {}
    pos_vids = {
        seg.source.video_id
        for ranked_list in (t_ranked, o_ranked, c_ranked)
        for seg, raw_sc in ranked_list
        if raw_sc > 0.0
    }

    for list_name, ranked_list in (("transcript", t_ranked), ("ocr", o_ranked), ("clip", c_ranked)):
        w = weights[list_name]
        for rank, (seg, raw_sc) in enumerate(ranked_list, start=1):
            if raw_sc <= 0.0 and list_name != "clip" and seg.source.video_id in pos_vids:
                continue
            seg_by_ref[seg.ref_id] = seg
            score_add = (w / (rrf_k + rank)) if raw_sc > 0.0 or list_name == "clip" else 1e-6
            rrf_scores[seg.ref_id] = rrf_scores.get(seg.ref_id, 0.0) + score_add

    if not rrf_scores:
        # Fall back to semantic search over whatever segments exist.
        all_segs = transcript_segs + ocr_segs
        return _rank_text_and_fuzzy(all_segs, query, embedder, include_fuzzy=True, top_n=top_k)

    # Enforce per-video quota so one video cannot crowd out others.
    k = max(1, top_k)
    by_vid: Dict[str, List[Tuple[IndexedSegment, float]]] = {}
    for ref_id, sc in rrf_scores.items():
        seg = seg_by_ref[ref_id]
        by_vid.setdefault(seg.source.video_id, []).append((seg, sc))
    for vid in by_vid:
        by_vid[vid].sort(key=lambda x: -x[1])

    selected: Dict[str, Tuple[IndexedSegment, float]] = {}
    quota = max(1, math.ceil(k / max(1, len(video_ids)))) if len(video_ids) > 1 else k
    for vid in video_ids:
        for seg, sc in by_vid.get(vid, [])[:quota]:
            selected[seg.ref_id] = (seg, sc)

    if len(selected) > k:
        trimmed: Dict[str, Tuple[IndexedSegment, float]] = {}
        for vid in video_ids:
            if by_vid.get(vid):
                seg, sc = by_vid[vid][0]
                trimmed[seg.ref_id] = (seg, sc)
        rest = sorted(
            [it for it in selected.values() if it[0].ref_id not in trimmed],
            key=lambda x: -x[1],
        )
        for seg, sc in rest:
            if len(trimmed) >= k:
                break
            trimmed[seg.ref_id] = (seg, sc)
        return sorted(trimmed.values(), key=lambda x: -x[1])

    if len(selected) < k:
        all_sorted = sorted(
            [(seg_by_ref[r], s) for r, s in rrf_scores.items()],
            key=lambda x: -x[1],
        )
        for seg, sc in all_sorted:
            if seg.ref_id not in selected:
                selected[seg.ref_id] = (seg, sc)
            if len(selected) >= k:
                break

    return sorted(selected.values(), key=lambda x: -x[1])
