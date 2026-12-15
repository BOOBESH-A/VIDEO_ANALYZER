import tempfile
from types import SimpleNamespace

from app.llm.client import LLMClient
from app.schemas import AudioSegment, Group, Relationship, Video, VideoContext, VisualSegment
from app.sequence.service import order_group_videos
from app.storage import JsonStore


def fake_llm_with_response(json_str: str) -> LLMClient:
    return LLMClient(
        api_key="k",
        client=SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **kw: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json_str))]
                    )
                )
            )
        ),
    )


    def create_counter():
        raise AssertionError("LLM should not be called when local rules resolve order clearly")

    no_call_llm = LLMClient(
        api_key="k",
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_counter))),
    )
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        grp = Group(id="g01", video_ids=["v2", "v1"])
        videos = {
            "v1": Video(id="v1", filename="part1_install.mp4", path="p1"),
            "v2": Video(id="v2", filename="part2_run.mp4", path="p2"),
        }
        contexts = {
            "v1": VideoContext(video_id="v1", summary="Install dependencies", items=[]),
            "v2": VideoContext(video_id="v2", summary="Recap install and run app", items=[]),
        }
        audio = {
            "v1": [AudioSegment(video_id="v1", start=0, end=2, text="First install the package.")],
            "v2": [AudioSegment(video_id="v2", start=0, end=2, text="Previously we installed it; now run it.")],
        }
        visual = {"v1": [VisualSegment(video_id="v1", start=0, end=2, ocr_text="Part 1")], "v2": []}
        rels = [Relationship(video_a="v1", video_b="v2", type="sequential", confidence=0.9)]

        out = order_group_videos(grp, videos, contexts, audio, visual, rels, store=store, llm=no_call_llm)
        assert out.order == ["v1", "v2"]
        assert out.order_confidence >= 0.90


def test_sequence_calls_llm_only_for_ambiguous_tiebreak():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        grp = Group(id="g03", video_ids=["v1", "v2"])
        videos = {
            "v1": Video(id="v1", filename="alpha.mp4", path="p1"),
            "v2": Video(id="v2", filename="beta.mp4", path="p2"),
        }
        rels = [Relationship(video_a="v1", video_b="v2", type="sequential", confidence=0.8)]
        llm = fake_llm_with_response(
            '{"ordered_video_ids": ["v1", "v2"], "confidence": 0.78, "is_order_clear": true, "rationale": "Topic progression"}'
        )
        out = order_group_videos(grp, videos, {}, {}, {}, rels, store=store, llm=llm)
        assert out.order == ["v1", "v2"]
        assert llm.call_counts.get("sequence_tiebreak") == 1


def test_sequence_returns_order_uncertain_when_low_confidence():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        grp = Group(id="g02", video_ids=["v1", "v2"])
        llm = fake_llm_with_response(
            '{"ordered_video_ids": ["v1", "v2"], "confidence": 0.42, "is_order_clear": false, "rationale": "Complementary"}'
        )
        out = order_group_videos(grp, {}, {}, {}, {}, [], store=store, llm=llm)
        assert out.order is None  # order uncertain
        assert out.order_confidence == 0.42

