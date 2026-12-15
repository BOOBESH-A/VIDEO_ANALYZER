"""Audio analysis: FFmpeg WAV extraction + Faster-Whisper (VAD on, language auto-detect).

T4 GPU strategy:
- Try Whisper `large-v3` on `cuda` (`float16`)
- Fall back to `medium` on `cuda` (`float16`) if GPU memory is tight
- Fall back to `base` on `cpu` (`int8`) when no CUDA GPU is available
- Explicitly unload models between pipeline stages via `unload_whisper_models()`
"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from app.config import resolve_media_binary, settings
from app.gpu import has_cuda, is_oom_error, release_gpu_memory
from app.schemas import AudioSegment, Video, VideoStatus
from app.storage import JsonStore

RawTranscriptSpan = Tuple[float, float, str, Optional[str]]
ExtractAudioFn = Callable[[str | Path, str | Path], Optional[Path]]
TranscribeFn = Callable[[Path], List[RawTranscriptSpan]]


class AudioError(RuntimeError):
    """Raised when audio extraction or transcription fails unexpectedly."""


def _has_audio_stream(video_path: str | Path) -> bool:
    """Return True if the media file contains at least one audio stream."""
    try:
        proc = subprocess.run(
            [
                resolve_media_binary("ffprobe"),
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        return "audio" in proc.stdout.lower()
    except FileNotFoundError as e:
        raise AudioError("ffprobe not found; install FFmpeg") from e
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def extract_audio_wav(video_path: str | Path, out_wav: str | Path) -> Optional[Path]:
    """Extract mono 16 kHz PCM WAV using FFmpeg. Returns None if no audio stream exists."""
    if not _has_audio_stream(video_path):
        return None
    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                resolve_media_binary("ffmpeg"),
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(out_path),
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
        return out_path
    except FileNotFoundError as e:
        raise AudioError("ffmpeg not found; install FFmpeg") from e
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise AudioError(f"ffmpeg audio extraction failed: {e}") from e


_WHISPER_CACHE: dict[tuple[str, str, str], object] = {}


def _get_whisper_model(model_size: str, device: str, compute_type: str):
    key = (model_size, device, compute_type)
    if key not in _WHISPER_CACHE:
        from faster_whisper import WhisperModel  # lazy import for modular testability

        _WHISPER_CACHE[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _WHISPER_CACHE[key]


def unload_whisper_models() -> None:
    """Unload any cached Faster-Whisper models and free CUDA VRAM."""
    objs = list(_WHISPER_CACHE.values())
    _WHISPER_CACHE.clear()
    release_gpu_memory(*objs)


def _resolve_whisper_candidates(
    model_size: str,
    device: str,
    compute_type: str,
    cuda_available: Optional[bool] = None,
) -> List[Tuple[str, str, str]]:
    """Build ordered (model_size, device, compute_type) fallback chain."""
    gpu_ok = has_cuda() if cuda_available is None else cuda_available
    req_dev = device.lower().strip()
    if req_dev == "auto":
        req_dev = "cuda" if gpu_ok else "cpu"

    if req_dev == "cuda" and gpu_ok:
        ct = "float16" if compute_type in ("auto", "") else compute_type
        candidates: List[Tuple[str, str, str]] = [(model_size, "cuda", ct)]
        fb = settings.whisper_fallback_model
        if fb and fb != model_size:
            candidates.append((fb, "cuda", ct))
        candidates.append((settings.whisper_cpu_model, "cpu", "int8"))
        return candidates

    # CPU mode: use whisper_cpu_model ('base') if caller kept default GPU model name.
    cpu_model = settings.whisper_cpu_model if (device == "auto" and model_size == settings.whisper_model) else model_size
    ct = "int8" if compute_type in ("auto", "") else compute_type
    return [(cpu_model, "cpu", ct)]


def _load_wav_float32(wav_path: Path) -> np.ndarray:
    """Read a 16-bit PCM WAV file into a normalized mono float32 numpy waveform.

    Passing a numpy waveform directly to Faster-Whisper avoids PyAV's
    `av.open(..., metadata_errors=...)` compatibility issues across av versions.
    """
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0 or not raw:
        return np.zeros((0,), dtype=np.float32)

    if sample_width != 2:
        raise AudioError(f"expected 16-bit PCM WAV (sampwidth=2), got sampwidth={sample_width}")

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)


def transcribe_wav(
    wav_path: Path,
    model_size: str = settings.whisper_model,
    device: str = settings.whisper_device,
    compute_type: str = settings.whisper_compute_type,
    cuda_available: Optional[bool] = None,
    unload_after: bool = False,
) -> List[RawTranscriptSpan]:
    """Transcribe WAV with Faster-Whisper using Silero VAD and automatic language detection."""
    waveform = _load_wav_float32(wav_path)
    if waveform.size == 0:
        return []

    candidates = _resolve_whisper_candidates(
        model_size, device, compute_type, cuda_available=cuda_available
    )
    last_err: Optional[Exception] = None

    try:
        for m_size, dev, ct in candidates:
            try:
                model = _get_whisper_model(m_size, dev, ct)
                segments_iter, info = model.transcribe(
                    waveform,
                    vad_filter=True,
                    language=None,
                )
                detected_lang: Optional[str] = getattr(info, "language", None)
                results: List[RawTranscriptSpan] = []
                for seg in segments_iter:
                    text = (seg.text or "").strip()
                    if not text:
                        continue
                    start = max(0.0, float(seg.start))
                    end = max(start, float(seg.end))
                    results.append((start, end, text, detected_lang))
                return results
            except Exception as exc:
                last_err = exc
                unload_whisper_models()
                if dev == "cuda" and (is_oom_error(exc) or len(candidates) > 1):
                    continue
                raise
    finally:
        if unload_after:
            unload_whisper_models()

    raise AudioError(f"Faster-Whisper failed across all fallbacks: {last_err}")


def merge_audio_windows(
    segments: List[AudioSegment],
    min_window_s: float = settings.audio_window_min_s,
    max_window_s: float = settings.audio_window_max_s,
    max_gap_s: float = 10.0,
) -> List[AudioSegment]:
    """Merge short Whisper speech segments into coherent 30-60 second windows."""
    if not segments:
        return []

    windows: List[AudioSegment] = []
    cur_vid = segments[0].video_id
    cur_start = segments[0].start
    cur_end = segments[0].end
    cur_lang = segments[0].language
    texts: List[str] = [segments[0].text.strip()]

    for seg in segments[1:]:
        gap = seg.start - cur_end
        projected = seg.end - cur_start
        cur_dur = cur_end - cur_start

        should_split = (
            gap > max_gap_s
            or projected > max_window_s
            or (cur_dur >= min_window_s and projected > min_window_s + 15.0)
        )
        if should_split:
            windows.append(
                AudioSegment(
                    video_id=cur_vid,
                    start=cur_start,
                    end=cur_end,
                    text=" ".join(t for t in texts if t),
                    language=cur_lang,
                )
            )
            cur_start = seg.start
            cur_end = seg.end
            cur_lang = seg.language
            texts = [seg.text.strip()]
        else:
            cur_end = max(cur_end, seg.end)
            if cur_lang is None:
                cur_lang = seg.language
            texts.append(seg.text.strip())

    windows.append(
        AudioSegment(
            video_id=cur_vid,
            start=cur_start,
            end=cur_end,
            text=" ".join(t for t in texts if t),
            language=cur_lang,
        )
    )
    return windows


def analyze_audio(
    video: Video,
    store: JsonStore,
    work_dir: str | Path,
    extractor: ExtractAudioFn = extract_audio_wav,
    transcriber: TranscribeFn = transcribe_wav,
    merge_windows: bool = True,
    unload_after: bool = False,
) -> Tuple[Video, List[AudioSegment]]:
    """Run audio analysis for a video, merge into 30-60s windows, and persist segments.

    If no speech is detected (either no audio stream or VAD returns zero segments),
    sets `video.has_speech = False` and stores an empty segment list without invoking any LLM.
    """
    wav_target = Path(work_dir) / f"{video.id}.wav"
    segments: List[AudioSegment] = []
    try:
        wav_path = extractor(video.path, wav_target)
        if wav_path is not None:
            raw_spans = transcriber(wav_path)
            for start, end, text, lang in raw_spans:
                cleaned = text.strip()
                if cleaned:
                    segments.append(
                        AudioSegment(
                            video_id=video.id,
                            start=start,
                            end=max(start, end),
                            text=cleaned,
                            language=lang,
                        )
                    )
        if merge_windows and segments:
            segments = merge_audio_windows(segments)
        video.has_speech = len(segments) > 0
        video.status = VideoStatus.AUDIO_DONE
    except Exception as e:
        video.status = VideoStatus.FAILED
        video.error = f"audio analysis failed: {e}"
        store.save_video(video)
        return video, []
    finally:
        if wav_target.exists():
            wav_target.unlink(missing_ok=True)
        if unload_after:
            unload_whisper_models()

    store.save("audio", video.id, segments)
    store.save_video(video)
    return video, segments
