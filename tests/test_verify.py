import tempfile
from types import SimpleNamespace
import numpy as np

from app.llm.client import LLMClient
from app.schemas import AudioSegment, Claim, Group, GroupExplanation, Source, VideoContext
from app.storage import JsonStore
from app.verify.service import verify_group_explanation


def tiny_embedder(texts):
    vocab = ["fastapi", "pip", "uvicorn", "database", "postgres"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(vocab):
            if w in low:
                mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def test_verify_flags_unsupported_and_regenerates():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        grp = Group(id="g01", video_ids=["v1"], order=["v1"], order_confidence=1.0)
        audio = {
            "v1": [AudioSegment(video_id="v1", start=0.0, end=4.0, text="Install FastAPI with pip.")]
        }
        src = Source(video_id="v1", start=0.0, end=4.0, modality="audio")
        initial_exp = GroupExplanation(
            group_id="g01",
            text="Install FastAPI with pip [v1, 0.0-4.0]. Configure Postgres database [v1, 0.0-4.0].",
            claims=[
                Claim(text="Install FastAPI with pip", citations=[src]),
                Claim(text="Configure Postgres database", citations=[src]),
            ],
        )

        # Round 1: claim 1 supported, claim 2 unsupported -> triggers regeneration
        # Round 2 (after regen): regenerated single claim supported
        judge_responses = iter([
            '{"verdict": "supported", "confidence": 0.96, "supporting_refs": ["v1_A0"], "rationale": "Exact match"}',
            '{"verdict": "unsupported", "confidence": 0.95, "supporting_refs": [], "rationale": "No Postgres mentioned"}',
            '{"verdict": "supported", "confidence": 0.97, "supporting_refs": ["v1_A0"], "rationale": "Exact match"}',
        ])
        llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content=next(judge_responses)))]
                        )
                    )
                )
            ),
        )

        def fake_regen(avoid):
            assert "Configure Postgres database" in avoid
            return GroupExplanation(
                group_id="g01",
                text="Install FastAPI with pip [v1, 0.0-4.0].",
                claims=[Claim(text="Install FastAPI with pip", citations=[src])],
            )

        verified = verify_group_explanation(
            grp,
            initial_exp,
            contexts={"v1": VideoContext(video_id="v1", summary="FastAPI", items=[])},
            audio_by_video=audio,
            visual_by_video={},
            store=store,
            llm=llm,
            embedder=tiny_embedder,
            local_nli=lambda p, h: ("partially_supported", 0.50),  # force borderline -> Judge LLM
            regenerator=fake_regen,
        )
        assert verified.regenerated is True
        assert len(verified.claims) == 1
        assert verified.claims[0].verdict == "supported"
        assert len(verified.flagged_claims) == 1
        assert verified.flagged_claims[0].verdict == "unsupported"
        assert "Postgres" not in verified.text


def test_verify_skips_llm_when_local_nli_is_confident():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        grp = Group(id="g02", video_ids=["v1"], order=["v1"], order_confidence=1.0)
        audio = {"v1": [AudioSegment(video_id="v1", start=0.0, end=4.0, text="Install FastAPI with pip.")]}
        src = Source(video_id="v1", start=0.0, end=4.0, modality="audio")
        exp = GroupExplanation(
            group_id="g02",
            title="FastAPI Setup",
            text="Install FastAPI with pip [v1, 0.0-4.0].",
            claims=[Claim(text="Install FastAPI with pip", citations=[src], section="Setup")],
        )

        def fail_if_called(**kw):
            raise AssertionError("Judge LLM should not be called when local NLI is confident")

        no_llm = LLMClient(
            api_key="k",
            client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail_if_called))),
        )
        verified = verify_group_explanation(
            grp,
            exp,
            contexts={"v1": VideoContext(video_id="v1", summary="FastAPI", items=[])},
            audio_by_video=audio,
            visual_by_video={},
            store=store,
            llm=no_llm,
            embedder=tiny_embedder,
            local_nli=lambda p, h: ("supported", 0.94),
            nli_high_confidence=0.75,
        )
        assert verified.claims[0].verdict == "supported"
        assert verified.claims[0].section == "Setup"
        assert verified.title == "FastAPI Setup"
        assert no_llm.total_calls() == 0

