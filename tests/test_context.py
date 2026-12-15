import tempfile
from types import SimpleNamespace

from app.context.service import extract_local_candidates, extract_video_context
from app.llm.client import LLMClient
from app.schemas import AudioSegment, Video, VideoContext, VideoStatus, VisualSegment
from app.storage import JsonStore


class SpyCompletions:
    def __init__(self, payload: str):
        self.payload = payload
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.payload))]
        )


def test_context_links_items_to_exact_sources():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        video = Video(id="v1", filename="setup.mp4", path=f"{d}/setup.mp4", has_speech=True)
        audio = [AudioSegment(video_id="v1", start=0.0, end=4.5, text="Install FastAPI first.")]
        visual = [VisualSegment(video_id="v1", start=1.0, end=5.0, caption="Terminal", ocr_text="pip install fastapi")]

        spy = SpyCompletions(
            '{"summary": "Shows FastAPI installation in terminal.", "items": ['
            '{"type": "topic", "text": "FastAPI installation", "ref_ids": ["A0", "V0"]},'
            '{"type": "entity", "text": "FastAPI", "ref_ids": ["A0"]},'
            '{"type": "event", "text": "Bogus", "ref_ids": ["NONEXISTENT"]}'
            "]}"
        )
        llm = LLMClient(api_key="k", client=SimpleNamespace(chat=SimpleNamespace(completions=spy)))
        ctx = extract_video_context(
            video, audio, visual, store, llm=llm, use_local_nlp_models=False
        )

        assert video.status == VideoStatus.CONTEXT_DONE
        assert ctx.note is None
        assert len(ctx.items) == 2  # invalid ref_ids item dropped
        assert ctx.items[0].sources[0].start == 0.0 and ctx.items[0].sources[1].modality == "visual"
        assert store.load("context", "v1", VideoContext) == ctx


def test_context_no_speech_skips_llm_when_no_visual_and_records_note():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        video = Video(id="v2", filename="blank.mp4", path=f"{d}/blank.mp4", has_speech=False)
        spy = SpyCompletions("{}")
        llm = LLMClient(api_key="k", client=SimpleNamespace(chat=SimpleNamespace(completions=spy)))

        ctx = extract_video_context(
            video, [], [], store, llm=llm, use_local_nlp_models=False
        )
        assert ctx.note == "no speech"
        assert spy.calls == []  # LLM never called when no segments exist


def test_context_no_speech_with_visuals_records_no_speech_note():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        video = Video(id="v3", filename="silent_slide.mp4", path=f"{d}/s.mp4", has_speech=False)
        visual = [VisualSegment(video_id="v3", start=0.0, end=6.0, caption="Diagram", ocr_text="Step 1")]
        spy = SpyCompletions(
            '{"summary": "A diagram labeled Step 1.", "items": ['
            '{"type": "topic", "text": "Step 1 diagram", "ref_ids": ["V0"]}'
            "]}"
        )
        llm = LLMClient(api_key="k", client=SimpleNamespace(chat=SimpleNamespace(completions=spy)))
        ctx = extract_video_context(
            video, [], visual, store, llm=llm, use_local_nlp_models=False
        )
        assert ctx.note == "no speech"
        assert len(ctx.items) == 1
        assert "No speech was detected" in spy.calls[0]["messages"][1]["content"]


def test_context_chunks_long_transcript_under_token_budget():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        video = Video(id="v_long", filename="long.mp4", path=f"{d}/long.mp4", has_speech=True)
        audio = [
            AudioSegment(video_id="v_long", start=i * 10.0, end=(i + 1) * 10.0, text=f"Segment {i} " + ("x" * 120))
            for i in range(6)
        ]

        responses = iter([
            '{"summary": "Part 1 summary.", "items": [{"type": "topic", "text": "Setup", "ref_ids": ["A0"]}]}',
            '{"summary": "Part 2 summary.", "items": [{"type": "topic", "text": "Setup", "ref_ids": ["A3"]}]}',
            "Combined summary of Setup across all parts.",
        ])
        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=next(responses)))]
                        )
                    )
                )
            ),
        )
        ctx = extract_video_context(
            video, audio, [], store, llm=llm, max_chunk_chars=500, use_local_nlp_models=False
        )
        assert ctx.summary == "Combined summary of Setup across all parts."
        assert len(ctx.items) == 1
        assert len(ctx.items[0].sources) == 2  # merged sources from chunk 1 and chunk 2


def test_extract_local_candidates_with_spacy_and_keybert():
    topics, entities = extract_local_candidates(
        "Microsoft SQL Server supports INSERT, UPDATE, and DELETE commands on the Customers table.",
        use_models=True,
    )
    assert len(topics) > 0
    assert any("SQL" in e or "Microsoft" in e or "Customers" in e for e in entities)

