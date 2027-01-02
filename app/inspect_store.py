"""Phase 1: Store Inspector CLI & helper (independent of the chatbot)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from app.store_sqlite import KnowledgeStore


def inspect_store(db_path: str | Path) -> Dict[str, Any]:
    """Return all entities, events, text_spans, clips, and counts from KnowledgeStore."""
    store = KnowledgeStore(db_path)
    entities = store.get_entities()
    events_res = store.query_events(include_replays=True)
    events = events_res["events"]
    text_spans = store.search_text("")

    event_type_counts: Dict[str, int] = {}
    for ev in events:
        etype = ev.get("event_type", "unknown")
        event_type_counts[etype] = event_type_counts.get(etype, 0) + 1

    return {
        "counts": {
            "entities": len(entities),
            "events": len(events),
            "text_spans": len(text_spans),
            "by_event_type": event_type_counts,
        },
        "entities": entities,
        "events": events,
        "text_spans": text_spans,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect MVCU SQLite KnowledgeStore")
    parser.add_argument("--db", required=True, help="Path to knowledge.db")
    args = parser.parse_args()
    report = inspect_store(args.db)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
