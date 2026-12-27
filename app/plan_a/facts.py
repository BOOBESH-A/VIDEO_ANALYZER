"""Plan A Step 1: Facts layer — build per-video entity table from OCR + speech."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from app.schemas import AudioSegment, EntityRecord, Source, VideoEntityTable, VisualSegment
from app.storage import JsonStore

_LANE_RE = re.compile(r"\b(?:lane|ln)\s*[:#]?\s*([0-9]{1,2})\b", re.IGNORECASE)
_COUNTRY_RE = re.compile(r"\b([A-Z]{3})\b")
_CLOCK_RE = re.compile(r"\b([0-9]{1,2}:[0-5][0-9](?:\.[0-9]{1,2})?|[0-9]{1,2}\.[0-9]{2})\b")
_NAME_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+)\b")


def build_entity_table(
    video_id: str,
    ocr_segments: List[VisualSegment],
    audio_segments: List[AudioSegment],
    store: Optional[JsonStore] = None,
) -> VideoEntityTable:
    """Extract names, lanes, countries, clocks/times, and scores from OCR & speech."""
    by_name: Dict[str, EntityRecord] = {}

    def _ingest_text(text: str, src: Source) -> None:
        if not text.strip():
            return
        names = _NAME_RE.findall(text)
        lane_m = _LANE_RE.search(text)
        country_m = _COUNTRY_RE.search(text)
        clock_m = _CLOCK_RE.search(text)

        lane = f"Lane {lane_m.group(1)}" if lane_m else None
        country = country_m.group(1) if country_m else None
        time_str = clock_m.group(1) if clock_m else None

        for nm in names:
            key = nm.lower().strip()
            if key not in by_name:
                by_name[key] = EntityRecord(
                    name=nm.strip(),
                    lane=lane,
                    country=country,
                    time_str=time_str,
                    source=src,
                )
            else:
                cur = by_name[key]
                by_name[key] = cur.model_copy(
                    update={
                        "lane": cur.lane or lane,
                        "country": cur.country or country,
                        "time_str": cur.time_str or time_str,
                    }
                )

    for seg in ocr_segments:
        txt = " | ".join(p for p in [seg.ocr_text, seg.caption] if p)
        _ingest_text(txt, Source(video_id=video_id, start=seg.start, end=seg.end, modality="visual"))

    for seg in audio_segments:
        _ingest_text(seg.text, Source(video_id=video_id, start=seg.start, end=seg.end, modality="audio"))

    table = VideoEntityTable(video_id=video_id, entities=list(by_name.values()))
    if store is not None:
        store.save("entity_tables", video_id, table)
    return table
