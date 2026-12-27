"""Plan A Step 4: Cross-video linking by names, clocks/scores, replays, and alternate angles."""
from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional

from app.schemas import CrossVideoLink, Source, StructuredSegmentEvent, VideoEntityTable
from app.storage import JsonStore


def link_across_videos(
    tables: List[VideoEntityTable],
    events_by_video: Dict[str, List[StructuredSegmentEvent]],
    store: Optional[JsonStore] = None,
) -> List[CrossVideoLink]:
    """Link the same people and events across videos, flagging replays and alternate angles."""
    links: List[CrossVideoLink] = []
    table_map = {t.video_id: t for t in tables}
    vids = [t.video_id for t in tables]

    for va, vb in combinations(vids, 2):
        ents_a = {e.name.lower(): e for e in table_map[va].entities}
        ents_b = {e.name.lower(): e for e in table_map[vb].entities}

        for name_key in sorted(set(ents_a) & set(ents_b)):
            ea, eb = ents_a[name_key], ents_b[name_key]
            links.append(
                CrossVideoLink(
                    video_a=va,
                    video_b=vb,
                    entity_name=ea.name,
                    link_type="same_person",
                    confidence=0.92,
                    evidence=[ea.source, eb.source],
                )
            )

        for ev_a in events_by_video.get(va, []):
            for ev_b in events_by_video.get(vb, []):
                shared_who = set(w.lower() for w in ev_a.who) & set(w.lower() for w in ev_b.who)
                if shared_who and ev_a.what.lower() == ev_b.what.lower() and ev_a.what:
                    if ev_b.is_replay or ev_a.is_replay:
                        ltype = "replay"
                    elif ev_a.camera_angle and ev_b.camera_angle and ev_a.camera_angle != ev_b.camera_angle:
                        ltype = "alternate_angle"
                    else:
                        ltype = "same_event"
                    links.append(
                        CrossVideoLink(
                            video_a=va,
                            video_b=vb,
                            entity_name=next(iter(shared_who)),
                            link_type=ltype,
                            confidence=0.88,
                            evidence=[
                                Source(video_id=va, start=ev_a.start, end=ev_a.end, modality="visual"),
                                Source(video_id=vb, start=ev_b.start, end=ev_b.end, modality="visual"),
                            ],
                        )
                    )

    if store is not None:
        store.save("plan_a_links", "all", links)
    return links
