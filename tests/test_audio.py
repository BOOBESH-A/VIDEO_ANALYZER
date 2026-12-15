import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.audio import service as audio_service
from app.audio.service import (
    _resolve_whisper_candidates,
    analyze_audio,
    merge_audio_windows,
    transcribe_wav,
    unload_whisper_models,
)
from app.schemas import AudioSegment, Video, VideoStatus
from app.storage import JsonStore


def test_merge_audio_windows_groups_into_30_to_60s():
    segs = [
        AudioSegment(video_id="v1", start=i * 10.0, end=(i + 1) * 10.0, text=f"part {i}", language="en")
        for i in range(8)  # 80s total
    ]
    windows = merge_audio_windows(segs, min_window_s=30.0, max_window_s=60.0)
    assert len(windows) == 2
    assert windows[0].start == 0.0 and 30.0 <= windows[0].end <= 60.0
    assert windows[1].end == 80.0
    assert "part 0" in windows[0].text and "part 7" in windows[1].text


def test_audio_with_speech_persists_segments():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        video = Video(id="v_talk", filename="talk.mp4", path=f"{d}/talk.mp4", duration=10.0)

        def fake_extract(vpath, wav_out):
            p = Path(wav_out)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"RIFFfake")
            return p

        def fake_transcribe(wav_path):
            return [
                (0.5, 3.2, "Welcome to part one.", "en"),
                (3.5, 6.0, "   ", "en"),  # empty segment should be filtered
                (6.1, 9.4, "Today we install Python.", "en"),
            ]

        updated, segs = analyze_audio(
            video,
            store,
            f"{d}/work",
            extractor=fake_extract,
            transcriber=fake_transcribe,
            merge_windows=False,
        )
        assert updated.status == VideoStatus.AUDIO_DONE
        assert updated.has_speech is True
        assert len(segs) == 2
        assert segs[0].language == "en"
        assert store.load_list("audio", "v_talk", AudioSegment) == segs


def test_audio_no_speech_when_silent_or_no_stream():
    with tempfile.TemporaryDirectory() as d:
        store = JsonStore(d)
        v1 = Video(id="v_silent", filename="silent.mp4", path=f"{d}/silent.mp4", duration=8.0)

        updated1, segs1 = analyze_audio(
            v1,
            store,
            f"{d}/work",
            extractor=lambda vp, wp: None,
            transcriber=lambda wp: [(0.0, 1.0, "should not run", "en")],
        )
        assert updated1.status == VideoStatus.AUDIO_DONE
        assert updated1.has_speech is False
        assert segs1 == []

        v2 = Video(id="v_music", filename="music.mp4", path=f"{d}/music.mp4", duration=8.0)
        updated2, segs2 = analyze_audio(
            v2,
            store,
            f"{d}/work",
            extractor=lambda vp, wp: Path(wp),
            transcriber=lambda wp: [],
        )
        assert updated2.status == VideoStatus.AUDIO_DONE
        assert updated2.has_speech is False
        assert segs2 == []


def test_transcribe_wav_passes_float32_ndarray_bypassing_pyav(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        wav_path = Path(d) / "sample.wav"
        samples = (np.sin(np.linspace(0, 10, 1600)) * 10000).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(samples.tobytes())

        seen = {}

        class FakeModel:
            def transcribe(self, audio, **kwargs):
                seen["audio"] = audio
                seen["kwargs"] = kwargs
                segs = [SimpleNamespace(start=0.0, end=0.1, text=" hello ")]
                info = SimpleNamespace(language="en")
                return segs, info

        monkeypatch.setattr(audio_service, "_get_whisper_model", lambda *a: FakeModel())
        out = transcribe_wav(wav_path, model_size="tiny", device="cpu", compute_type="int8")
        assert isinstance(seen["audio"], np.ndarray)
        assert seen["audio"].dtype == np.float32
        assert seen["kwargs"]["vad_filter"] is True
        assert seen["kwargs"]["language"] is None
        assert out == [(0.0, 0.1, "hello", "en")]


def test_whisper_fallback_chain_oom_medium_and_cpu(monkeypatch):
    # Verify candidate order with and without CUDA
    cuda_chain = _resolve_whisper_candidates("large-v3", "auto", "auto", cuda_available=True)
    assert cuda_chain == [
        ("large-v3", "cuda", "float16"),
        ("medium", "cuda", "float16"),
        ("base", "cpu", "int8"),
    ]
    cpu_chain = _resolve_whisper_candidates("large-v3", "auto", "auto", cuda_available=False)
    assert cpu_chain == [("base", "cpu", "int8")]

    # Simulate CUDA OOM on large-v3 -> recovers on medium cuda float16, then unloads
    with tempfile.TemporaryDirectory() as d:
        wav_path = Path(d) / "sample.wav"
        samples = (np.sin(np.linspace(0, 10, 1600)) * 10000).astype(np.int16)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(samples.tobytes())

        attempts = []

        def fake_get_model(model_size, device, compute_type):
            attempts.append((model_size, device, compute_type))
            if model_size == "large-v3":
                raise RuntimeError("CUDA out of memory")

            class OkModel:
                def transcribe(self, audio, **kwargs):
                    return [SimpleNamespace(start=0.0, end=0.5, text="ok")], SimpleNamespace(language="en")

            return OkModel()

        monkeypatch.setattr(audio_service, "_get_whisper_model", fake_get_model)
        out = transcribe_wav(
            wav_path,
            model_size="large-v3",
            device="auto",
            compute_type="auto",
            cuda_available=True,
            unload_after=True,
        )
        assert attempts == [
            ("large-v3", "cuda", "float16"),
            ("medium", "cuda", "float16"),
        ]
        assert out == [(0.0, 0.5, "ok", "en")]
        unload_whisper_models()

