"""Learned temporal event spotter, few-shot feedback loop, and Qwen3-VL candidate verification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel

from app.events.sam2_tracker import NativeFrame
from app.events.signals import detect_events_from_signals
from app.llm.client import extract_json_payload
from app.schemas import FrameSignal, TimedEvent
from app.storage import JsonStore
from app.visual.vlm import Qwen3VLCaptioner

CandidateQAFn = Callable[[List[Path], str], str]


class EventFeedbackLabel(BaseModel):
    """One confirmed or rejected event label for few-shot spotter training."""

    video_id: str
    frame_idx: int
    timestamp: float
    label: str
    confirmed: bool


def suggest_frames_to_label(video_id: str, signals: List[FrameSignal]) -> List[TimedEvent]:
    """Use rule thresholds ONLY to suggest candidate frames for initial human labeling."""
    return detect_events_from_signals(video_id, signals)


def record_event_feedback(
    video_id: str,
    frame_idx: int,
    timestamp: float,
    label: str,
    confirmed: bool,
    store: JsonStore,
) -> List[EventFeedbackLabel]:
    """Append a confirmed or rejected candidate label to Drive/store for few-shot training."""
    existing = store.load_list("event_labels", video_id, EventFeedbackLabel)
    existing.append(
        EventFeedbackLabel(
            video_id=video_id,
            frame_idx=frame_idx,
            timestamp=timestamp,
            label=label,
            confirmed=confirmed,
        )
    )
    store.save("event_labels", video_id, existing)
    return existing


def _signals_to_matrix(signals: List[FrameSignal]) -> np.ndarray:
    if not signals:
        return np.zeros((0, 4), dtype=np.float32)
    rows = [
        [
            float(s.foot_to_bar_dist if s.foot_to_bar_dist is not None else 200.0) / 100.0,
            float(s.leg_bar_overlap),
            float(s.bar_displacement) / 20.0,
            float(s.leg_speed) / 400.0,
        ]
        for s in signals
    ]
    return np.asarray(rows, dtype=np.float32)


class TemporalEventSpotter:
    """Lightweight 1D temporal Conv/MLP event spotter trained on few-shot tracked signals."""

    def __init__(self) -> None:
        import torch
        import torch.nn as nn

        self._net = nn.Sequential(
            nn.Conv1d(4, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(16, 1, kernel_size=1),
        )
        self._trained = False

    def fit(
        self,
        signals: List[FrameSignal],
        labels: List[EventFeedbackLabel],
        epochs: int = 80,
        lr: float = 0.03,
    ) -> None:
        """Train on few-shot confirmed (1.0) and rejected (0.0) frame labels."""
        if not signals or not labels:
            return
        import torch
        import torch.nn as nn

        x_np = _signals_to_matrix(signals).T[None]  # (1, 4, T)
        x = torch.from_numpy(x_np)
        idx_map = {s.frame_idx: i for i, s in enumerate(signals)}

        mask = torch.zeros(len(signals), dtype=torch.bool)
        y = torch.zeros(len(signals), dtype=torch.float32)
        for lbl in labels:
            if lbl.frame_idx in idx_map:
                pos = idx_map[lbl.frame_idx]
                mask[pos] = True
                y[pos] = 1.0 if lbl.confirmed else 0.0

        if not mask.any():
            return

        opt = torch.optim.Adam(self._net.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()
        self._net.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = self._net(x)[0, 0]  # (T,)
            loss = loss_fn(logits[mask], y[mask])
            loss.backward()
            opt.step()
        self._trained = True

    def score_frames(self, signals: List[FrameSignal]) -> List[float]:
        """Return per-frame event probability in [0, 1]."""
        if not signals:
            return []
        import torch

        self._net.eval()
        x = torch.from_numpy(_signals_to_matrix(signals).T[None])
        with torch.no_grad():
            probs = torch.sigmoid(self._net(x)[0, 0]).cpu().numpy()
        return [float(p) for p in probs]


def extract_peak_candidates(
    video_id: str,
    signals: List[FrameSignal],
    scores: List[float],
    threshold: float = 0.55,
    min_gap_s: float = 0.4,
    label: str = "hurdle_event",
) -> List[TimedEvent]:
    """Convert per-frame spotter score peaks into timed candidate events."""
    candidates: List[TimedEvent] = []
    for i, (sig, sc) in enumerate(zip(signals, scores)):
        if sc < threshold:
            continue
        left = scores[i - 1] if i > 0 else 0.0
        right = scores[i + 1] if i + 1 < len(scores) else 0.0
        if sc >= left and sc >= right:
            if candidates and (sig.timestamp - candidates[-1].start) < min_gap_s:
                if sc > candidates[-1].confidence:
                    candidates[-1] = TimedEvent(
                        video_id=video_id,
                        start=sig.timestamp,
                        end=sig.timestamp,
                        event_id="tmp",
                        label=label,
                        action="spotted",
                        confidence=round(sc, 4),
                        frame_idx=sig.frame_idx,
                    )
            else:
                candidates.append(
                    TimedEvent(
                        video_id=video_id,
                        start=sig.timestamp,
                        end=sig.timestamp,
                        event_id="tmp",
                        label=label,
                        action="spotted",
                        confidence=round(sc, 4),
                        frame_idx=sig.frame_idx,
                    )
                )
    return [c.model_copy(update={"event_id": f"cand_{i:03d}"}) for i, c in enumerate(candidates, start=1)]


def verify_event_candidates(
    candidates: List[TimedEvent],
    frames: List[NativeFrame],
    question: str = "Did the athlete contact or knock the hurdle in this clip?",
    window_radius_frames: int = 4,
    qa_fn: Optional[CandidateQAFn] = None,
) -> List[TimedEvent]:
    """Verify each candidate on a short full-resolution clip with Qwen3-VL-4B (Stage 9)."""
    if not candidates or not frames:
        return []

    own_vlm: Optional[Qwen3VLCaptioner] = None
    if qa_fn is None:
        own_vlm = Qwen3VLCaptioner()
        use_qa: CandidateQAFn = own_vlm.answer_frames
    else:
        use_qa = qa_fn

    verified: List[TimedEvent] = []
    try:
        for cand in candidates:
            center_idx = cand.frame_idx if cand.frame_idx is not None else 0
            lo = max(0, center_idx - window_radius_frames)
            hi = min(len(frames), center_idx + window_radius_frames + 1)
            clip_paths = [frames[i][2] for i in range(lo, hi)]
            if not clip_paths:
                continue
            prompt = (
                f"{question}\n"
                'Return ONLY valid JSON: {"confirmed": true, "action": "contact", "confidence": 0.9}'
            )
            raw = use_qa(clip_paths, prompt)
            try:
                parsed = extract_json_payload(raw)
                if parsed.get("confirmed"):
                    verified.append(
                        cand.model_copy(
                            update={
                                "action": str(parsed.get("action", cand.action)),
                                "confidence": float(parsed.get("confidence", cand.confidence)),
                            }
                        )
                    )
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
    finally:
        if own_vlm is not None:
            own_vlm.unload()

    return verified
