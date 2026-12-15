"""Relationship detection across videos.

Two-stage design:
1. Local deterministic scoring: sentence embeddings + FAISS/cosine matching,
   entity/topic Jaccard overlap, window-level duplicate rule, and regex continuity cues.
2. Judge LLM ONLY for ambiguous candidate pairs that are neither clear duplicates
   nor clearly unrelated. Outputs 'uncertain' below threshold.
"""
from __future__ import annotations

import re
from itertools import combinations
from typing import Callable, Dict, List, Literal, Optional, Set, Tuple

import faiss
import numpy as np
from pydantic import BaseModel, Field

from app.config import settings
from app.gpu import release_gpu_memory
from app.llm.client import LLMClient
from app.schemas import (
    AudioSegment,
    Relationship,
    RelationType,
    Source,
    VideoContext,
    VisualSegment,
)
from app.storage import JsonStore

EmbedderFn = Callable[[List[str]], np.ndarray]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CONTINUITY_CUE_RE = re.compile(
    r"\b(part\s*[0-9]+|episode\s*[0-9]+|ep\s*[0-9]+|step\s*[0-9]+|"
    r"last time|previously|earlier|recap|continued|next part)\b",
    re.IGNORECASE,
)


class _JudgeRelationship(BaseModel):
    type: Literal[
        "sequential",
        "complementary",
        "same_topic_independent",
        "duplicate",
        "unrelated",
        "uncertain",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_refs: List[str] = Field(default_factory=list)
    rationale: str = ""


class SentenceTransformerEmbedder:
    """Lazy-loading sentence-transformers embedder returning L2-normalized vectors."""

    def __init__(self, model_name: str = settings.embedding_model) -> None:
        self.model_name = model_name
        self._model = None

    def __call__(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        vecs = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vecs, dtype=np.float32)

    def unload(self) -> None:
        m = self._model
        self._model = None
        release_gpu_memory(m)


def _normalize_vecs(vecs: np.ndarray) -> np.ndarray:
    if vecs.size == 0:
        return vecs
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vecs / norms


def _context_text(ctx: VideoContext) -> str:
    item_str = "; ".join(f"{it.type}: {it.text}" for it in ctx.items)
    return f"{ctx.summary}\n{item_str}".strip()


def _entity_topic_tokens(ctx: VideoContext) -> Set[str]:
    tokens: Set[str] = set()
    for it in ctx.items:
        if it.type in ("topic", "entity"):
            norm = " ".join(_TOKEN_RE.findall(it.text.lower()))
            if norm:
                tokens.add(norm)
                for w in norm.split():
                    if len(w) >= 3:
                        tokens.add(w)
    return tokens


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _segment_entries(
    vid: str,
    audio: List[AudioSegment],
    visual: List[VisualSegment],
) -> List[Tuple[str, Source]]:
    entries: List[Tuple[str, Source]] = []
    for seg in audio:
        if seg.text.strip():
            entries.append(
                (seg.text.strip(), Source(video_id=vid, start=seg.start, end=seg.end, modality="audio"))
            )
    for seg in visual:
        txt = " ".join(p for p in [seg.caption.strip(), seg.ocr_text.strip()] if p)
        if txt:
            entries.append(
                (txt, Source(video_id=vid, start=seg.start, end=seg.end, modality="visual"))
            )
    return entries


def _faiss_window_matches(
    entries_a: List[Tuple[str, Source]],
    vecs_a: np.ndarray,
    entries_b: List[Tuple[str, Source]],
    vecs_b: np.ndarray,
    dup_window_sim: float = 0.90,
) -> Tuple[float, float, List[Tuple[int, int, float]]]:
    """Use FAISS to find best window matches between two videos.

    Returns (mean_symmetric_sim, high_sim_fraction, top_matched_pairs).
    """
    if not entries_a or not entries_b or vecs_a.size == 0 or vecs_b.size == 0:
        return 0.0, 0.0, []

    va = np.ascontiguousarray(vecs_a, dtype=np.float32)
    vb = np.ascontiguousarray(vecs_b, dtype=np.float32)
    dim = va.shape[1]

    idx_b = faiss.IndexFlatIP(dim)
    idx_b.add(vb)
    scores_ab, ids_ab = idx_b.search(va, 1)

    idx_a = faiss.IndexFlatIP(dim)
    idx_a.add(va)
    scores_ba, _ = idx_a.search(vb, 1)

    best_ab = np.clip(scores_ab[:, 0], 0.0, 1.0)
    best_ba = np.clip(scores_ba[:, 0], 0.0, 1.0)
    mean_sim = float(0.5 * (best_ab.mean() + best_ba.mean()))
    high_frac = float(
        0.5 * ((best_ab >= dup_window_sim).mean() + (best_ba >= dup_window_sim).mean())
    )

    pairs = [(i, int(ids_ab[i, 0]), float(best_ab[i])) for i in range(len(entries_a)) if ids_ab[i, 0] >= 0]
    pairs.sort(key=lambda x: -x[2])
    return mean_sim, high_frac, pairs[:4]


def _collect_judge_windows(
    ctx_a: VideoContext,
    ctx_b: VideoContext,
    entries_a: List[Tuple[str, Source]],
    entries_b: List[Tuple[str, Source]],
    matched_pairs: List[Tuple[int, int, float]],
) -> Tuple[str, Dict[str, Source]]:
    ref_map: Dict[str, Source] = {}
    lines: List[str] = [
        f"Video {ctx_a.video_id} summary: {ctx_a.summary}",
        f"Video {ctx_b.video_id} summary: {ctx_b.summary}",
        "",
        "Best-matching windows:",
    ]

    seen_a, seen_b = set(), set()
    for ia, ib, sim in matched_pairs:
        if ia not in seen_a:
            seen_a.add(ia)
            txt_a, src_a = entries_a[ia]
            ra = f"A_W{ia}"
            ref_map[ra] = src_a
            lines.append(f"  [{ra}] {src_a.tag()} {txt_a[:180]}")
        if ib not in seen_b:
            seen_b.add(ib)
            txt_b, src_b = entries_b[ib]
            rb = f"B_W{ib}"
            ref_map[rb] = src_b
            lines.append(f"  [{rb}] {src_b.tag()} {txt_b[:180]} (pair sim={sim:.2f})")

    # Ensure at least one item source per video if no window pairs existed.
    if not matched_pairs:
        for i, it in enumerate(ctx_a.items[:3]):
            r = f"A_I{i}"
            ref_map[r] = it.sources[0]
            lines.append(f"  [{r}] {it.sources[0].tag()} {it.text}")
        for i, it in enumerate(ctx_b.items[:3]):
            r = f"B_I{i}"
            ref_map[r] = it.sources[0]
            lines.append(f"  [{r}] {it.sources[0].tag()} {it.text}")

    return "\n".join(lines), ref_map


def detect_relationships(
    contexts: List[VideoContext],
    audio_by_video: Dict[str, List[AudioSegment]],
    visual_by_video: Dict[str, List[VisualSegment]],
    store: Optional[JsonStore] = None,
    llm: Optional[LLMClient] = None,
    embedder: Optional[EmbedderFn] = None,
    duplicate_threshold: float = settings.duplicate_similarity_threshold,
    uncertain_threshold: float = settings.relation_uncertain_threshold,
    candidate_cutoff: float = 0.20,
) -> List[Relationship]:
    """Detect pairwise relationships using local filters first and Judge LLM only on candidate pairs."""
    if len(contexts) < 2:
        if store is not None:
            store.save("relations", "all", [])
        return []

    use_embedder = embedder or SentenceTransformerEmbedder()
    doc_vecs = _normalize_vecs(use_embedder([_context_text(c) for c in contexts]))
    ctx_idx = {c.video_id: i for i, c in enumerate(contexts)}

    entries_map: Dict[str, List[Tuple[str, Source]]] = {}
    seg_vecs_map: Dict[str, np.ndarray] = {}
    tokens_map: Dict[str, Set[str]] = {}
    cues_map: Dict[str, List[str]] = {}
    for c in contexts:
        entries = _segment_entries(
            c.video_id, audio_by_video.get(c.video_id, []), visual_by_video.get(c.video_id, [])
        )
        entries_map[c.video_id] = entries
        seg_vecs_map[c.video_id] = (
            _normalize_vecs(use_embedder([t for t, _ in entries]))
            if entries
            else np.zeros((0, doc_vecs.shape[1]), dtype=np.float32)
        )
        tokens_map[c.video_id] = _entity_topic_tokens(c)
        full_txt = " ".join([c.summary] + [t for t, _ in entries])
        cues_map[c.video_id] = _CONTINUITY_CUE_RE.findall(full_txt)

    client: Optional[LLMClient] = llm
    relationships: List[Relationship] = []

    for ctx_a, ctx_b in combinations(contexts, 2):
        ia, ib = ctx_idx[ctx_a.video_id], ctx_idx[ctx_b.video_id]
        doc_sim = max(0.0, min(1.0, float(doc_vecs[ia] @ doc_vecs[ib])))
        overlap = _jaccard(tokens_map[ctx_a.video_id], tokens_map[ctx_b.video_id])
        dup_score, high_frac, matched_pairs = _faiss_window_matches(
            entries_map[ctx_a.video_id],
            seg_vecs_map[ctx_a.video_id],
            entries_map[ctx_b.video_id],
            seg_vecs_map[ctx_b.video_id],
        )

        # Stage 1a: Local duplicate rule (mean similarity or >=65% windows near-identical).
        if dup_score >= duplicate_threshold or high_frac >= 0.65:
            dup_ev = []
            if matched_pairs:
                pa, pb, _ = matched_pairs[0]
                dup_ev = [entries_map[ctx_a.video_id][pa][1], entries_map[ctx_b.video_id][pb][1]]
            conf = max(dup_score, high_frac)
            relationships.append(
                Relationship(
                    video_a=ctx_a.video_id,
                    video_b=ctx_b.video_id,
                    type="duplicate",
                    confidence=round(min(1.0, conf), 4),
                    evidence=dup_ev,
                    rationale=f"High window-level similarity (mean={dup_score:.2f}, high_frac={high_frac:.2f}).",
                )
            )
            continue

        # Stage 1b: Local unrelated filter.
        # Only add a continuity-cue bonus when there is at least some topic/embedding overlap.
        has_topic_signal = doc_sim > 0.05 or overlap > 0.0
        cue_bonus = (
            0.15 if (has_topic_signal and (cues_map[ctx_a.video_id] or cues_map[ctx_b.video_id])) else 0.0
        )
        candidate_score = 0.65 * doc_sim + 0.35 * overlap + cue_bonus
        if candidate_score < candidate_cutoff:
            relationships.append(
                Relationship(
                    video_a=ctx_a.video_id,
                    video_b=ctx_b.video_id,
                    type="unrelated",
                    confidence=round(1.0 - min(1.0, candidate_score), 4),
                    evidence=[],
                    rationale=(
                        f"Low embedding similarity ({doc_sim:.2f}) and topic/entity overlap ({overlap:.2f})."
                    ),
                )
            )
            continue

        # Stage 2: Judge LLM only for non-duplicate, non-unrelated candidate pairs.
        if client is None:
            client = LLMClient()

        evidence_block, ref_map = _collect_judge_windows(
            ctx_a,
            ctx_b,
            entries_map[ctx_a.video_id],
            entries_map[ctx_b.video_id],
            matched_pairs,
        )
        cues_note = (
            f"Regex continuity cues detected: {ctx_a.video_id}={cues_map[ctx_a.video_id][:3]}, "
            f"{ctx_b.video_id}={cues_map[ctx_b.video_id][:3]}."
        )
        prompt = (
            f"Compare video {ctx_a.video_id} and video {ctx_b.video_id}.\n"
            f"Embedding similarity={doc_sim:.2f}, entity/topic overlap={overlap:.2f}, "
            f"window similarity={dup_score:.2f}. {cues_note}\n\n"
            "Classify the relationship as one of:\n"
            "- sequential: one continues, recaps, or builds directly after the other.\n"
            "- complementary: distinct angles/parts of the same subject without strict order.\n"
            "- same_topic_independent: same broad topic, independent without referencing each other.\n"
            "- duplicate: substantially the same content.\n"
            "- unrelated: no meaningful shared subject.\n"
            "- uncertain: evidence is ambiguous or insufficient.\n\n"
            "Never force a relationship if evidence is weak. Cite exact ref_ids (e.g. A_W0, B_W1) in evidence_refs.\n\n"
            f"{evidence_block}"
        )
        judged = client.complete_json(
            prompt,
            _JudgeRelationship,
            system_prompt="You are a conservative multi-video relationship judge.",
            role="relation_judge",
        )

        rel_type: RelationType = judged.type
        if rel_type != "unrelated" and judged.confidence < uncertain_threshold:
            rel_type = "uncertain"

        ev_sources = [ref_map[r.strip()] for r in judged.evidence_refs if r.strip() in ref_map]
        relationships.append(
            Relationship(
                video_a=ctx_a.video_id,
                video_b=ctx_b.video_id,
                type=rel_type,
                confidence=round(float(judged.confidence), 4),
                evidence=ev_sources,
                rationale=judged.rationale.strip(),
            )
        )

    if store is not None:
        store.save("relations", "all", relationships)
    return relationships
