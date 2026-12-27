"""Pydantic schemas shared by every module. Pure data, no I/O."""
from __future__ import annotations

from enum import Enum
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class VideoStatus(str, Enum):
    UPLOADED = "uploaded"
    AUDIO_DONE = "audio_done"
    VISUAL_DONE = "visual_done"
    CONTEXT_DONE = "context_done"
    FAILED = "failed"


class Video(BaseModel):
    """An uploaded video and its processing state."""

    id: str
    filename: str
    path: str
    duration: Optional[float] = None
    sha256: Optional[str] = None
    size_bytes: Optional[int] = None
    has_speech: Optional[bool] = None
    status: VideoStatus = VideoStatus.UPLOADED
    error: Optional[str] = None


class _Span(BaseModel):
    video_id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)

    @model_validator(mode="after")
    def _check_order(self):
        if self.end < self.start:
            raise ValueError("end must be >= start")
        return self


class AudioSegment(_Span):
    text: str
    language: Optional[str] = None


class VisualSegment(_Span):
    caption: str = ""
    ocr_text: str = ""


class ClipFrameEntry(_Span):
    """Timestamp span [start, end] for one dense 1 fps CLIP-indexed frame."""


class ClipIndexMeta(BaseModel):
    """Persisted metadata for a video's dense CLIP frame index."""

    video_id: str
    model_name: str
    fps: float = Field(gt=0)
    frame_count: int = Field(ge=0)
    dim: int = Field(ge=0)
    frames: List[ClipFrameEntry] = Field(default_factory=list)


class WindowEntry(BaseModel):
    """One searchable transcript or visual caption/OCR window with exact source span."""

    ref_id: str
    text: str
    source: Source


class WindowIndexMeta(BaseModel):
    """Persisted metadata for a video's or group's MiniLM FAISS window index."""

    scope_id: str
    model_name: str
    window_count: int = Field(ge=0)
    dim: int = Field(ge=0)
    windows: List[WindowEntry] = Field(default_factory=list)


class Source(BaseModel):
    """A timestamped pointer into a video (the unit of every citation)."""

    video_id: str
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    modality: Literal["audio", "visual"] = "audio"

    @model_validator(mode="after")
    def _check_order(self):
        if self.end < self.start:
            raise ValueError("end must be >= start")
        return self

    def tag(self) -> str:
        return f"[{self.video_id}, {self.start:.1f}-{self.end:.1f}]"


class ContextItem(BaseModel):
    type: Literal["topic", "entity", "event"]
    text: str
    sources: List[Source] = Field(min_length=1)  # no unsourced items allowed


class VideoContext(BaseModel):
    video_id: str
    summary: str
    items: List[ContextItem]
    note: Optional[str] = None  # e.g. "no speech"


RelationType = Literal[
    "sequential",
    "complementary",
    "same_topic_independent",
    "duplicate",
    "unrelated",
    "uncertain",
]


class Relationship(BaseModel):
    video_a: str
    video_b: str
    type: RelationType
    confidence: float = Field(ge=0, le=1)
    evidence: List[Source] = Field(default_factory=list)
    rationale: str = ""


class Group(BaseModel):
    id: str
    video_ids: List[str]
    order: Optional[List[str]] = None  # None => "order uncertain"
    order_confidence: Optional[float] = Field(default=None, ge=0, le=1)


Verdict = Literal["supported", "partially_supported", "unsupported"]


class Claim(BaseModel):
    text: str
    citations: List[Source]
    section: str = ""
    verdict: Optional[Verdict] = None
    confidence: Optional[float] = Field(default=None, ge=0, le=1)


class GroupExplanation(BaseModel):
    """Unified explanation for a Group, before and after claim verification."""

    group_id: str
    title: str = ""
    text: str
    claims: List[Claim] = Field(default_factory=list)
    flagged_claims: List[Claim] = Field(default_factory=list)
    regenerated: bool = False
    note: Optional[str] = None


class ChatTurn(BaseModel):
    """One turn of conversation history for follow-up rewriting."""

    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    """Chat query scoped to all videos, a group, or a single video."""

    question: str = Field(min_length=1)
    scope: Literal["all", "group", "video"] = "all"
    scope_id: Optional[str] = None
    history: List[ChatTurn] = Field(default_factory=list)
    look_closer: bool = False
    deep_search: bool = False
    verify: bool = False
    top_k: int = Field(default=8, ge=1, le=16)


class ChatResponse(BaseModel):
    """Evidence-grounded chatbot response with verified/mapped citations."""

    answer: str
    standalone_question: str
    claims: List[Claim] = Field(default_factory=list)
    citations: List[Source] = Field(default_factory=list)
    used_look_closer: bool = False
    used_deep_search: bool = False
    warning: Optional[str] = None
    found_evidence: bool = True


class ShotSegment(_Span):
    """A continuous camera shot with replay/slow-motion flagging."""

    shot_id: str
    is_replay: bool = False
    replay_of: Optional[str] = None
    similarity: float = Field(default=0.0, ge=0.0, le=1.0)


class TrackedPerson(_Span):
    """A tracked person across frames, optionally linked to a lane/name graphic."""

    track_id: int
    label: str = "person"
    lane: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class TimedEvent(_Span):
    """A fine-grained event extracted from overlapping high-fps clips."""

    event_id: str
    label: str
    action: str = ""
    target: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    shot_id: Optional[str] = None
    is_replay: bool = False
    frame_idx: Optional[int] = None


class FrameSignal(BaseModel):
    """Per-frame kinematic & mask-overlap measurements for threshold-based event detection."""

    video_id: str
    frame_idx: int = Field(ge=0)
    timestamp: float = Field(ge=0.0)
    foot_to_bar_dist: Optional[float] = None
    leg_bar_overlap: float = Field(default=0.0, ge=0.0, le=1.0)
    bar_displacement: float = Field(default=0.0, ge=0.0)
    leg_speed: float = Field(default=0.0, ge=0.0)


class EntityRecord(BaseModel):
    """On-screen / spoken entity fact (name, lane, country, clock/time, score)."""

    name: str
    lane: Optional[str] = None
    country: Optional[str] = None
    time_str: Optional[str] = None
    score: Optional[str] = None
    source: Source


class VideoEntityTable(BaseModel):
    """Per-video entity table built from change-triggered OCR and speech."""

    video_id: str
    entities: List[EntityRecord] = Field(default_factory=list)


class StructuredSegmentEvent(_Span):
    """Fixed-form structured event for a short video segment."""

    description: str = ""
    who: List[str] = Field(default_factory=list)
    what: str = ""
    outcome: str = ""
    camera_angle: str = ""
    is_replay: bool = False


class CrossVideoLink(BaseModel):
    """Link connecting the same person, replay, or alternate angle across videos."""

    video_a: str
    video_b: str
    entity_name: Optional[str] = None
    link_type: Literal["same_person", "replay", "alternate_angle", "same_event"]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: List[Source] = Field(default_factory=list)

