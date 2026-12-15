import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from app.ingest.service import ingest_many
from app.llm.client import LLMClient
from app.pipeline import run_full_pipeline
from app.schemas import VideoStatus
from app.storage import JsonStore


def tiny_embedder(texts):
    vocab = ["fastapi", "uvicorn", "python", "cooking", "pasta"]
    mat = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, t in enumerate(texts):
        low = t.lower()
        for j, w in enumerate(vocab):
            if w in low:
                mat[i, j] += 1.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


class PipelineFakeLLM(LLMClient):
    def __init__(self):
        super().__init__(api_key="test", model="test")

    def complete_json(self, prompt, schema, system_prompt="", temperature=0.0, role="json"):
        self._record_call(role)
        name = schema.__name__
        if name == "_DraftVideoContext":
            if "[A0]" in prompt:
                ref = "A0"
                txt = "FastAPI setup step" if "part1" in prompt else "FastAPI uvicorn launch step"
            else:
                ref = "V0"
                txt = "Pasta cooking demo"
            return schema.model_validate({
                "summary": txt,
                "items": [{"type": "topic", "text": txt, "ref_ids": [ref]}],
            })
        if name == "_JudgeRelationship":
            return schema.model_validate({
                "type": "sequential",
                "confidence": 0.9,
                "evidence_refs": ["A_S0", "B_S0"],
                "rationale": "Part 1 before part 2",
            })
        if name == "_SequenceOut":
            return schema.model_validate({
                "ordered_video_ids": sorted(
                    [v.strip().strip("'\"") for v in prompt.split("[")[1].split("]")[0].split(",")]
                ),
                "confidence": 0.9,
                "is_order_clear": True,
                "rationale": "Ordered by part number",
            })
        if name == "_DraftExplanation":
            if "_A0]" in prompt:
                claims = []
                for ln in prompt.splitlines():
                    if ln.startswith("[") and "_A0" in ln:
                        rid = ln.split("]")[0][1:]
                        claims.append({"text": ln.split(": ", 1)[1], "ref_ids": [rid]})
                return schema.model_validate({"claims": claims})
            return schema.model_validate({
                "claims": [{"text": "Silent pasta cooking scene", "ref_ids": [prompt.splitlines()[-1].split("]")[0][1:]]}]
            })
        if name == "_NLIVerdictOut":
            refs = []
            for ln in prompt.splitlines():
                if ln.startswith("["):
                    refs.append(ln.split("]")[0][1:])
            return schema.model_validate({
                "verdict": "supported",
                "confidence": 0.95,
                "supporting_refs": refs[:1],
                "rationale": "Supported",
            })
        raise ValueError(f"Unexpected schema {name}")


def test_full_pipeline_end_to_end(monkeypatch):
    monkeypatch.setattr(
        "app.verify.service.local_nli_score",
        lambda p, h, **kw: ("supported", 0.95),
    )
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        v1, v2, v3 = ingest_many(
            [("part1_fastapi.mp4", b"aaa"), ("part2_uvicorn.mp4", b"bbb"), ("pasta.mp4", b"ccc")],
            store,
            f"{d}/uploads",
            probe=lambda p: 10.0,
        )

        def fake_extract(vp, wp):
            if vp.endswith(v3.path.split("\\")[-1].split("/")[-1]):
                return None  # silent video
            p = Path(wp)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"wav")
            return p

        def fake_transcribe(wp):
            if v1.id in str(wp):
                return [(0.0, 4.0, "Install FastAPI in part1", "en")]
            return [(0.0, 4.0, "Run uvicorn server for FastAPI in part2", "en")]

        def fake_sampler(vp, od, dur):
            out = Path(od)
            out.mkdir(parents=True, exist_ok=True)
            img = out / "f.jpg"
            img.write_bytes(b"jpg")
            return [(0.0, img)]

        result = run_full_pipeline(
            store=store,
            work_dir=f"{d}/work",
            llm=PipelineFakeLLM(),
            embedder=tiny_embedder,
            audio_extractor=fake_extract,
            audio_transcriber=fake_transcribe,
            frame_sampler=fake_sampler,
            frame_captioner=lambda p: "Cooking pasta" if v3.id in str(p) else (
                "Install screen" if v1.id in str(p) else "Uvicorn server screen"
            ),
            frame_ocr=lambda p: "Pasta" if v3.id in str(p) else (
                "pip install fastapi" if v1.id in str(p) else "uvicorn app:app"
            ),
            build_clip_index=False,
        )

        assert len(result["groups"]) == 2
        reloaded_v3 = store.load_video(v3.id)
        assert reloaded_v3.has_speech is False
        assert reloaded_v3.status == VideoStatus.CONTEXT_DONE
        assert len(result["explanations"]) == 2
        assert result["total_llm_calls"] > 0
        assert result["llm_calls"].get("sequence_tiebreak", 0) == 0  # part1/part2 resolved locally!
        assert store.load("window_index", v1.id, __import__("app.schemas", fromlist=["WindowIndexMeta"]).WindowIndexMeta) is not None

        # Re-run resumes cleanly from cached JSON without invoking LLM again
        calls_before = result["total_llm_calls"]
        resumed = run_full_pipeline(
            store=store,
            work_dir=f"{d}/work",
            llm=PipelineFakeLLM(),
            embedder=tiny_embedder,
            build_clip_index=False,
        )
        assert len(resumed["explanations"]) == 2
        assert resumed["llm_calls"].get("context_bulk", 0) == 0
        assert resumed["llm_calls"].get("explain_write", 0) == 0

