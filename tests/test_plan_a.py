import tempfile
from pathlib import Path

from app.plan_a import build_entity_table, link_across_videos, segment_and_extract_events
from app.schemas import AudioSegment, CrossVideoLink, StructuredSegmentEvent, VideoEntityTable, VisualSegment
from app.storage import JsonStore


def test_plan_a_facts_events_and_cross_video_links():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)

        # Step 1: Facts layer (OCR + speech -> entity tables)
        t1 = build_entity_table(
            "v1",
            ocr_segments=[VisualSegment(video_id="v1", start=1.0, end=4.0, ocr_text="Lane 4 | Jane Doe | USA | 12.45")],
            audio_segments=[AudioSegment(video_id="v1", start=0.0, end=5.0, text="Jane Doe in lane 4.")],
            store=store,
        )
        t2 = build_entity_table(
            "v2",
            ocr_segments=[VisualSegment(video_id="v2", start=2.0, end=5.0, ocr_text="Jane Doe | Replay")],
            audio_segments=[],
            store=store,
        )
        assert len(t1.entities) == 1 and t1.entities[0].lane == "Lane 4" and t1.entities[0].country == "USA"
        assert store.load("entity_tables", "v1", VideoEntityTable) == t1

        # Step 2-3: Segment & caption + structured events
        def fake_sampler(vp, od, s, e, fps, max_f):
            p = Path(od) / "f.jpg"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"jpg")
            return [(s, e, p)]

        evs1 = segment_and_extract_events(
            "v1",
            "v1.mp4",
            duration=4.0,
            entity_table=t1,
            work_dir=d,
            store=store,
            segment_len_s=4.0,
            frame_sampler=fake_sampler,
            segment_qa=lambda ps, pr: (
                '{"description": "Jane Doe knocks hurdle 4", "who": ["Jane Doe"], '
                '"what": "hurdle_contact", "outcome": "hurdle knocked down", '
                '"camera_angle": "track_side", "is_replay": false}'
            ),
        )
        evs2 = [
            StructuredSegmentEvent(
                video_id="v2",
                start=0.0,
                end=4.0,
                description="Slow-motion replay of Jane Doe",
                who=["Jane Doe"],
                what="hurdle_contact",
                outcome="hurdle knocked down",
                camera_angle="close_up",
                is_replay=True,
            )
        ]
        assert len(evs1) == 1 and evs1[0].who == ["Jane Doe"] and evs1[0].outcome == "hurdle knocked down"

        # Step 4: Cross-video linking (same_person + replay)
        links = link_across_videos([t1, t2], {"v1": evs1, "v2": evs2}, store=store)
        types = {lk.link_type for lk in links}
        assert "same_person" in types and "replay" in types
        assert store.load_list("plan_a_links", "all", CrossVideoLink) == links
