"""Evidence-grounded multi-video chatbot package."""
from app.chat.service import (
    MISSING_EVIDENCE_REPLY,
    answer_question,
    extract_candidate_timestamps,
    rewrite_followup_question,
)

__all__ = [
    "MISSING_EVIDENCE_REPLY",
    "answer_question",
    "extract_candidate_timestamps",
    "rewrite_followup_question",
]
