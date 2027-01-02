"""Phase 3: Query understanding, event taxonomy, and deterministic list/count routing."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from app.store_sqlite import KnowledgeStore

IntentType = Literal["list_entities", "count_events", "find_moment", "describe", "compare", "clarify"]

EVENT_TAXONOMY: Dict[str, str] = {
    "fell": "hurdle_knocked",
    "fall": "hurdle_knocked",
    "knocked over": "hurdle_knocked",
    "knocked down": "hurdle_knocked",
    "knocked": "hurdle_knocked",
    "hit": "hurdle_hit",
    "crashed into": "hurdle_hit",
    "tripped over": "athlete_fell",
    "stumbled": "athlete_fell",
}


class QueryUnderstanding(BaseModel):
    intent: IntentType
    entity_filters: List[str] = Field(default_factory=list)
    canonical_event_type: Optional[str] = None
    time_range: Optional[List[float]] = None
    scope: str = "all"
    resolved_question: str
    clarifying_question: Optional[str] = None


def map_canonical_event(text: str) -> Optional[str]:
    low = text.lower()
    for phrase, canonical in EVENT_TAXONOMY.items():
        if phrase in low:
            return canonical
    return None


def expand_paraphrases(question: str) -> List[str]:
    q = question.strip()
    return [
        q,
        f"when did {q.rstrip('?')}",
        f"show moment for {q.rstrip('?')}",
    ]


def understand_query(
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    llm: Optional[Any] = None,
) -> QueryUnderstanding:
    """Classify intent & extract structured filters (LLM temperature=0 when provided, deterministic fallback otherwise)."""
    if llm is not None:
        prompt = (
            f"Question: {question}\n"
            f"History: {history or []}\n"
            "Return JSON with intent (list_entities|count_events|find_moment|describe|compare|clarify), "
            "entity_filters, canonical_event_type, time_range, scope, resolved_question, clarifying_question."
        )
        return llm.complete_json(prompt, QueryUnderstanding, temperature=0.0, role="chat")

    low = question.lower().strip()
    canonical = map_canonical_event(low)

    if any(k in low for k in ("list", "who ran", "competitors", "athletes", "participants", "lanes")):
        if not any(k in low for k in ("how many", "count", "when", "fell", "hit", "knocked")):
            return QueryUnderstanding(intent="list_entities", resolved_question=question)

    if any(k in low for k in ("how many", "count", "number of")):
        return QueryUnderstanding(
            intent="count_events",
            canonical_event_type=canonical,
            resolved_question=question,
        )

    if any(k in low for k in ("when", "timestamp", "time did", "where did")):
        return QueryUnderstanding(
            intent="find_moment",
            canonical_event_type=canonical,
            resolved_question=question,
        )

    if len(low.split()) <= 2 and low in ("it", "that", "she", "he", "why?"):
        return QueryUnderstanding(
            intent="clarify",
            resolved_question=question,
            clarifying_question="Which athlete or moment in the video are you referring to?",
        )

    return QueryUnderstanding(intent="describe", canonical_event_type=canonical, resolved_question=question)


def route_and_answer(
    question: str,
    store: KnowledgeStore,
    video_id: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
    llm: Optional[Any] = None,
    inspect_fn: Optional[Callable[[str, float, float, str], str]] = None,
) -> Dict[str, Any]:
    """Route by intent: no top-k/threshold for list/count; escalation ladder before 'not found'."""
    qu = understand_query(question, history=history, llm=llm)

    if qu.intent == "clarify":
        return {
            "intent": qu.intent,
            "answer": qu.clarifying_question or "Could you clarify which athlete or moment you mean?",
            "checked": [],
        }

    if qu.intent == "list_entities":
        ents = store.get_entities(video_id=video_id)
        if not ents:
            return {
                "intent": qu.intent,
                "answer": "Not found. Checked: entities table. Next step: run OCR/roster extraction on overlay frames.",
                "checked": ["entities"],
            }
        formatted = ", ".join(f"{e['name']} (lane {e.get('lane') or 'unknown'})" for e in ents)
        return {
            "intent": qu.intent,
            "answer": f"Athletes ({len(ents)}): {formatted}",
            "count": len(ents),
            "entities": ents,
            "checked": ["entities"],
        }

    if qu.intent == "count_events":
        res = store.query_events(video_id=video_id, event_type=qu.canonical_event_type)
        if res["count"] == 0 and qu.canonical_event_type is not None:
            res = store.query_events(video_id=video_id)
        if res["count"] == 0:
            return {
                "intent": qu.intent,
                "answer": "Not found. Checked: events table (non-replay). Next step: run two-pass event extraction or inspect_video.",
                "count": 0,
                "checked": ["events"],
            }
        return {
            "intent": qu.intent,
            "answer": f"Count: {res['count']} event(s).",
            "count": res["count"],
            "events": res["events"],
            "checked": ["events"],
        }

    # Escalation ladder for find_moment / describe: events -> text_spans -> inspect_video
    checked = ["events", "text_spans"]
    ev_res = store.query_events(video_id=video_id, event_type=qu.canonical_event_type)
    if ev_res["events"]:
        ev = ev_res["events"][0]
        return {
            "intent": qu.intent,
            "answer": f"{ev['event_type']} at {ev['start_s']:.1f}-{ev['end_s']:.1f}s (clip {ev['clip_id']}).",
            "events": ev_res["events"],
            "checked": checked,
        }

    for p in expand_paraphrases(qu.resolved_question):
        hits = store.search_text(p, video_id=video_id)
        if hits:
            return {
                "intent": qu.intent,
                "answer": hits[0]["text"],
                "hits": hits,
                "checked": checked,
            }

    if inspect_fn is not None and video_id is not None:
        checked.append("inspect_video")
        obs = inspect_fn(video_id, 0.0, 10.0, qu.resolved_question)
        if obs:
            return {"intent": qu.intent, "answer": obs, "checked": checked}

    return {
        "intent": qu.intent,
        "answer": f"Not found. Checked: {', '.join(checked)}. Next step: provide a timestamp range for inspect_video.",
        "checked": checked,
    }
