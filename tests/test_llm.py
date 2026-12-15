from pathlib import Path
from types import SimpleNamespace
import tempfile

import pytest
from pydantic import BaseModel, Field

from app.config import Settings
from app.llm.client import LLMClient, LLMConfigError, LLMResponseError, extract_json_payload


class SampleOut(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)


class FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )


def make_fake_client(responses):
    completions = FakeCompletions(responses)
    fake = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return fake, completions


def test_extract_json_payload_handles_fences_and_prose():
    assert extract_json_payload('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_payload('Here is the result:\n{"a": 2}\nThanks!') == {"a": 2}
    assert extract_json_payload('<think>reasoning</think>\n{"a": 3}') == {"a": 3}


def test_verify_models_checks_both_llm_and_vlm():
    fake, completions = make_fake_client(["ok", "ok"])
    llm = LLMClient(api_key="test-key", model="m-text", vlm_model="m-vision", client=fake)
    llm.verify_models(check_vlm=True)
    assert [c["model"] for c in completions.calls] == ["m-text", "m-vision"]


def test_rate_limit_429_retries_with_parsed_delay():
    slept = []

    class FlakyCompletions:
        def __init__(self):
            self.n = 0

        def create(self, **kwargs):
            self.n += 1
            if self.n == 1:
                err = RuntimeError("Rate limit reached. Please try again in 1.5s.")
                err.status_code = 429
                raise err
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="recovered"))]
            )

    fake = SimpleNamespace(chat=SimpleNamespace(completions=FlakyCompletions()))
    llm = LLMClient(
        api_key="test-key",
        model="m",
        rate_limit_retries=2,
        sleep_fn=lambda s: slept.append(s),
        client=fake,
    )
    assert llm.complete_text("hi") == "recovered"
    assert slept == [2.0]


def test_per_task_models_and_verify_models():
    cfg = Settings(
        llm_api_key="k",
        llm_model="default-m",
        llm_model_bulk="bulk-m",
        llm_model_judge="judge-m",
        llm_model_write="write-m",
        llm_model_chat="chat-m",
    )
    fake, completions = make_fake_client(["ok", "ok", "ok", "ok", "ok", "a", "b", "c", "d"])
    llm = LLMClient(cfg=cfg, client=fake)
    llm.verify_models(check_vlm=False)
    assert [c["model"] for c in completions.calls[:5]] == [
        "default-m",
        "bulk-m",
        "judge-m",
        "write-m",
        "chat-m",
    ]
    assert llm.complete_text("p1", role="context_bulk") == "a"
    assert llm.complete_text("p2", role="relation_judge") == "b"
    assert llm.complete_text("p3", role="explain_write") == "c"
    assert llm.complete_text("p4", role="chat") == "d"
    assert [c["model"] for c in completions.calls[5:]] == ["bulk-m", "judge-m", "write-m", "chat-m"]


def test_disk_cache_hits_and_avoids_duplicate_calls():
    with tempfile.TemporaryDirectory() as d:
        fake, completions = make_fake_client(['{"label": "cached", "score": 0.8}'])
        llm = LLMClient(api_key="k", model="m-cache", cache_dir=d, client=fake)

        out1 = llm.complete_json("Summarize x", SampleOut, role="context_bulk")
        out2 = llm.complete_json("Summarize x", SampleOut, role="context_bulk")
        assert out1 == out2 == SampleOut(label="cached", score=0.8)
        assert len(completions.calls) == 1
        assert llm.cache_hits == 1


def test_413_shrinks_message_and_retries_and_tpm_budget_throttles():
    slept = []
    now = [0.0]

    def fake_sleep(secs):
        slept.append(secs)
        now[0] += secs

    class Flaky413Completions:
        def __init__(self):
            self.prompts = []

        def create(self, **kwargs):
            self.prompts.append(kwargs["messages"][-1]["content"])
            if len(self.prompts) == 1:
                err = RuntimeError("Error code: 413 - Request too large. Please try again in 2.0s")
                err.status_code = 413
                raise err
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=Flaky413Completions()))
    llm = LLMClient(
        api_key="k",
        model="m",
        tpm_budget=500,
        rate_limit_retries=2,
        sleep_fn=fake_sleep,
        time_fn=lambda: now[0],
        client=fake,
    )
    long_prompt = "word " * 400
    assert llm.complete_text(long_prompt) == "ok"
    assert len(fake.chat.completions.prompts[1]) < len(long_prompt)
    assert any(s >= 2.0 for s in slept)

    # Second call right after a 500-token call triggers TPM wait when budget is tight.
    llm2_fake, _ = make_fake_client(["one", "two"])
    slept2 = []
    t2 = [10.0]
    llm2 = LLMClient(
        api_key="k",
        model="m",
        tpm_budget=450,
        sleep_fn=lambda s: (slept2.append(s), t2.__setitem__(0, t2[0] + s)),
        time_fn=lambda: t2[0],
        client=llm2_fake,
    )
    assert llm2.complete_text("a") == "one"
    assert llm2.complete_text("b") == "two"
    assert len(slept2) == 1 and slept2[0] > 50.0


def test_complete_json_retries_and_validates():
    fake, completions = make_fake_client([
        '{"label": "ok", "score": 1.8}',  # violates le=1.0
        '```json\n{"label": "ok", "score": 0.9}\n```',
    ])
    llm = LLMClient(api_key="test-key", model="test-model", max_retries=1, client=fake)
    out = llm.complete_json("Classify this", SampleOut)
    assert out == SampleOut(label="ok", score=0.9)
    assert len(completions.calls) == 2


def test_complete_json_raises_after_retries():
    fake, _ = make_fake_client(["not json", "still not json"])
    llm = LLMClient(api_key="test-key", model="test-model", max_retries=1, client=fake)
    with pytest.raises(LLMResponseError):
        llm.complete_json("Classify this", SampleOut)


def test_missing_api_key_raises_config_error():
    llm = LLMClient(api_key="", model="test-model")
    with pytest.raises(LLMConfigError):
        llm.complete_text("hi")


def test_caption_image_sends_base64_data_url():
    fake, completions = make_fake_client(["A person pointing at a whiteboard."])
    llm = LLMClient(api_key="test-key", model="m", vlm_model="vlm-m", client=fake)
    with tempfile.TemporaryDirectory() as d:
        img = Path(d) / "frame.jpg"
        img.write_bytes(b"\xff\xd8\xff\xe0fakejpg")
        caption = llm.caption_image(img, "Describe this frame")
    assert caption == "A person pointing at a whiteboard."
    assert completions.calls[0]["model"] == "vlm-m"
    user_parts = completions.calls[0]["messages"][0]["content"]
    assert user_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

