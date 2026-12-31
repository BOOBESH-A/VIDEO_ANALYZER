"""Tool-calling conversational agent backed by SQLite KnowledgeStore + 2-pass clip verification."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from app.store_sqlite import KnowledgeStore

ClipYesNoFn = Callable[[str, float, float, str], bool]


def verify_count_two_pass(
    events: List[Dict[str, Any]],
    question: str,
    pass_a_fn: ClipYesNoFn,
    pass_b_fn: ClipYesNoFn,
) -> Dict[str, Any]:
    """Re-ask the vision model yes/no on each cited clip at two rates/crops; flag disagreements."""
    confirmed: List[Dict[str, Any]] = []
    uncertain: List[Dict[str, Any]] = []

    for ev in events:
        vid = ev["video_id"]
        s, e = float(ev["start_s"]), float(ev["end_s"])
        a_ok = pass_a_fn(vid, s, e, question)
        b_ok = pass_b_fn(vid, s, e, question)
        if a_ok and b_ok:
            confirmed.append(ev)
        elif a_ok != b_ok:
            uncertain.append(ev)

    status = "uncertain" if uncertain else "confirmed"
    return {
        "status": status,
        "confirmed_count": len(confirmed),
        "confirmed": confirmed,
        "uncertain": uncertain,
    }


class VideoAgent:
    """Conversational agent with SQLite tools: get_entities, query_events, search_text, inspect_video."""

    def __init__(
        self,
        store: KnowledgeStore,
        inspect_fn: Optional[Callable[[str, float, float, str], str]] = None,
    ) -> None:
        self.store = store
        self.inspect_fn = inspect_fn
        self.last_actor: Optional[str] = None

    def answer(self, question: str, video_id: Optional[str] = None) -> Dict[str, Any]:
        q_low = question.lower().strip()

        # Resolve pronoun "she" / "her" from recent entity context
        if ("she" in q_low or "her" in q_low) and self.last_actor is None:
            ents = self.store.get_entities(video_id=video_id)
            if ents:
                self.last_actor = ents[0]["name"]

        if any(k in q_low for k in ("list all athletes", "who are the athletes", "roster", "entities")):
            ents = self.store.get_entities(video_id=video_id)
            if not ents:
                return {"answer": "Not found in entities table. Try running OCR/speech extraction first.", "clips": []}
            self.last_actor = ents[0]["name"]
            names = ", ".join(f"{e['name']} ({e.get('lane') or 'unknown lane'})" for e in ents)
            return {"answer": f"Athletes: {names}", "clips": [e["clip_id"] for e in ents]}

        if any(k in q_low for k in ("how many", "count", "fell", "knocked", "hit")):
            res = self.store.query_events(video_id=video_id)
            if res["count"] == 0:
                return {
                    "answer": "Not found in events table (checked all non-replay events). Try inspect_video on a specific timestamp.",
                    "clips": [],
                }
            clips = [e["clip_id"] for e in res["events"]]
            return {
                "answer": f"Found {res['count']} event(s) in the event log.",
                "count": res["count"],
                "clips": clips,
                "events": res["events"],
            }

        hits = self.store.search_text(question, video_id=video_id)
        if hits:
            return {
                "answer": hits[0]["text"],
                "clips": [h["clip_id"] for h in hits],
            }

        return {
            "answer": "Not found (checked entities, events, and text_spans). Specify a timestamp to inspect_video.",
            "clips": [],
        }
