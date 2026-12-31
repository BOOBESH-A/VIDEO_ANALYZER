"""SQLite knowledge store: entities, events, text_spans, and source_clips."""
from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class KnowledgeStore:
    """Single SQLite store for entities, events, text_spans, and source_clips."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS source_clips (
                    clip_id TEXT PRIMARY KEY,
                    video_id TEXT NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    modality TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS entities (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    lane TEXT,
                    country TEXT,
                    time_str TEXT,
                    rank TEXT,
                    clip_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    actors_json TEXT NOT NULL,
                    outcome TEXT,
                    clip_id TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    is_replay INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS text_spans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL,
                    start_s REAL NOT NULL,
                    end_s REAL NOT NULL,
                    modality TEXT NOT NULL,
                    text TEXT NOT NULL,
                    clip_id TEXT NOT NULL
                );
                """
            )

    def register_clip(self, clip_id: str, video_id: str, start_s: float, end_s: float, modality: str) -> str:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO source_clips (clip_id, video_id, start_s, end_s, modality) VALUES (?, ?, ?, ?, ?)",
                (clip_id, video_id, start_s, end_s, modality),
            )
        return clip_id

    def add_entity(
        self,
        video_id: str,
        name: str,
        clip_id: str,
        lane: Optional[str] = None,
        country: Optional[str] = None,
        time_str: Optional[str] = None,
        rank: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO entities (video_id, name, lane, country, time_str, rank, clip_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (video_id, name, lane, country, time_str, rank, clip_id),
            )

    def add_event(
        self,
        video_id: str,
        start_s: float,
        end_s: float,
        event_type: str,
        actors: List[str],
        clip_id: str,
        confidence: float = 0.9,
        outcome: str = "",
        is_replay: bool = False,
    ) -> None:
        if is_replay:
            return  # Merge/exclude replays from primary event counts
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO events (video_id, start_s, end_s, event_type, actors_json, outcome, clip_id, confidence, is_replay) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (video_id, start_s, end_s, event_type, json.dumps(actors), outcome, clip_id, confidence),
            )

    def add_text_span(
        self, video_id: str, start_s: float, end_s: float, modality: str, text: str, clip_id: str
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO text_spans (video_id, start_s, end_s, modality, text, clip_id) VALUES (?, ?, ?, ?, ?, ?)",
                (video_id, start_s, end_s, modality, text, clip_id),
            )

    def get_entities(self, video_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if video_id:
                rows = conn.execute("SELECT * FROM entities WHERE video_id = ?", (video_id,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM entities").fetchall()
        return [dict(r) for r in rows]

    def query_events(
        self,
        video_id: Optional[str] = None,
        event_type: Optional[str] = None,
        actor: Optional[str] = None,
    ) -> Dict[str, Any]:
        clauses = ["is_replay = 0"]
        params: List[Any] = []
        if video_id:
            clauses.append("video_id = ?")
            params.append(video_id)
        if event_type:
            clauses.append("LOWER(event_type) LIKE ?")
            params.append(f"%{event_type.lower()}%")
        if actor:
            clauses.append("LOWER(actors_json) LIKE ?")
            params.append(f"%{actor.lower()}%")
        sql = "SELECT * FROM events WHERE " + " AND ".join(clauses) + " ORDER BY start_s ASC"
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        return {"count": len(rows), "events": rows}

    def search_text(self, query: str, video_id: Optional[str] = None, limit: int = 10) -> List[Dict[str, Any]]:
        clauses = ["LOWER(text) LIKE ?"]
        params: List[Any] = [f"%{query.lower()}%"]
        if video_id:
            clauses.append("video_id = ?")
            params.append(video_id)
        sql = "SELECT * FROM text_spans WHERE " + " AND ".join(clauses) + " LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]
