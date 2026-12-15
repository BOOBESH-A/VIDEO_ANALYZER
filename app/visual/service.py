"""Visual analysis: FFmpeg scene sampling, near-duplicate removal, local captioning, OCR, and optional key-frame VLM."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, List, Optional, Set, Tuple

import numpy as np

from app.config import Settings, resolve_media_binary, settings
from app.llm.client import LLMClient
from app.schemas import Video, VideoStatus, VisualSegment
from app.storage import JsonStore
from app.visual.clip_index import (
    ClipImageEncoderFn,
    DenseSamplerFn,
    build_dense_clip_index,
    sample_dense_frames,
)
from app.visual.ocr import run_readable_ocr
from app.visual.vlm import Qwen3VLCaptioner

SampledFrame = Tuple[float, Path]
FrameSamplerFn = Callable[[str | Path, str | Path, Optional[float]], List[SampledFrame]]
CaptionFn = Callable[[Path], str]
OcrFn = Callable[[Path], str]

_PTS_TIME_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


class VisualError(RuntimeError):
    """Raised when visual frame sampling or analysis fails."""


def _subsample(frames: List[SampledFrame], max_frames: int) -> List[SampledFrame]:
    if len(frames) <= max_frames:
        return frames
    step = len(frames) / max_frames
    return [frames[int(i * step)] for i in range(max_frames)]


def _frame_fingerprint(image_path: Path) -> Optional[np.ndarray]:
    """Compute a fast normalized 16x16 grayscale thumbnail vector for near-duplicate removal."""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            gray = img.convert("L").resize((16, 16))
            vec = np.asarray(gray, dtype=np.float32).ravel()
            norm = float(np.linalg.norm(vec))
            return vec / norm if norm > 0 else vec
    except Exception:
        return None


def deduplicate_frames(
    frames: List[SampledFrame],
    sim_threshold: float = settings.frame_dedup_threshold,
) -> List[SampledFrame]:
    """Drop consecutive near-duplicate frames whose cosine similarity >= `sim_threshold`."""
    if len(frames) <= 1:
        return list(frames)

    kept: List[SampledFrame] = []
    last_vec: Optional[np.ndarray] = None
    for ts, path in frames:
        vec = _frame_fingerprint(path)
        if vec is None:
            kept.append((ts, path))
            continue
        if last_vec is not None:
            sim = float(np.dot(last_vec, vec))
            if sim >= sim_threshold:
                continue
        kept.append((ts, path))
        last_vec = vec
    return kept


def sample_scene_frames(
    video_path: str | Path,
    out_dir: str | Path,
    duration: Optional[float] = None,
    scene_threshold: float = settings.scene_threshold,
    fallback_interval_s: float = settings.fallback_frame_interval_s,
    max_frames: int = settings.max_frames_per_video,
) -> List[SampledFrame]:
    """Sample frames at FFmpeg scene changes; fall back to periodic sampling if none found."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    pattern = str(dest / "scene_%04d.jpg")

    try:
        proc = subprocess.run(
            [
                resolve_media_binary("ffmpeg"),
                "-y",
                "-i",
                str(video_path),
                "-vf",
                f"select='gt(scene,{scene_threshold})',showinfo",
                "-fps_mode",
                "vfr",
                "-q:v",
                "3",
                pattern,
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )
    except FileNotFoundError as e:
        raise VisualError("ffmpeg not found; install FFmpeg") from e
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise VisualError(f"ffmpeg scene sampling failed: {e}") from e

    timestamps = [float(m.group(1)) for m in _PTS_TIME_RE.finditer(proc.stderr)]
    files = sorted(dest.glob("scene_*.jpg"))
    frames: List[SampledFrame] = [
        (timestamps[i] if i < len(timestamps) else float(i), f) for i, f in enumerate(files)
    ]

    if not frames:
        # Fallback for static presentations/screencasts with low pixel-diff scene changes.
        fb_pattern = str(dest / "fb_%04d.jpg")
        try:
            subprocess.run(
                [
                    resolve_media_binary("ffmpeg"),
                    "-y",
                    "-i",
                    str(video_path),
                    "-vf",
                    f"fps=1/{fallback_interval_s}",
                    "-q:v",
                    "3",
                    fb_pattern,
                ],
                capture_output=True,
                text=True,
                timeout=300,
                check=True,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            raise VisualError(f"ffmpeg fallback sampling failed: {e}") from e
        fb_files = sorted(dest.glob("fb_*.jpg"))
        frames = [(i * fallback_interval_s, f) for i, f in enumerate(fb_files)]

    if duration is not None and frames:
        frames = [(min(t, max(0.0, duration)), p) for t, p in frames]

    # Also ensure periodic fallback coverage across gaps > fallback_interval_s (e.g. 15s slides).
    if fallback_interval_s > 0 and (
        not frames or (duration is not None and duration > fallback_interval_s)
    ):
        fb_existing = sorted(dest.glob("fb_*.jpg"))
        if not fb_existing:
            fb_pattern = str(dest / "fb_%04d.jpg")
            try:
                subprocess.run(
                    [
                        resolve_media_binary("ffmpeg"),
                        "-y",
                        "-i",
                        str(video_path),
                        "-vf",
                        f"fps=1/{fallback_interval_s}",
                        "-q:v",
                        "3",
                        fb_pattern,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=True,
                )
                fb_existing = sorted(dest.glob("fb_*.jpg"))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                fb_existing = []

        for i, fb_path in enumerate(fb_existing):
            t_fb = i * fallback_interval_s
            if duration is not None and t_fb >= duration:
                break
            if not any(abs(t_fb - t_sc) < 1.5 for t_sc, _ in frames):
                frames.append((t_fb, fb_path))
        frames.sort(key=lambda x: x[0])

    return _subsample(frames, max_frames)


def run_ocr(image_path: Path) -> str:
    """Extract readable on-screen text locally (2x upscale/tiling + RapidOCR, Tesseract fallback)."""
    return run_readable_ocr(image_path)


_VLM_CACHE: dict[tuple[str, bool], Qwen3VLCaptioner] = {}


def _get_local_vlm(
    model_name: Optional[str] = None,
    load_in_4bit: Optional[bool] = None,
) -> Qwen3VLCaptioner:
    cfg = Settings()
    name = (model_name or cfg.vlm_model_name).strip()
    in_4bit = load_in_4bit if load_in_4bit is not None else (cfg.vlm_load_in_4bit or ("8b" in name.lower()))
    key = (name, in_4bit)
    if key not in _VLM_CACHE:
        cap = Qwen3VLCaptioner(model_name=name, load_in_4bit=in_4bit)
        cap.startup_check()
        _VLM_CACHE[key] = cap
    return _VLM_CACHE[key]


def check_vlm_startup(
    model_name: Optional[str] = None,
    load_in_4bit: Optional[bool] = None,
) -> Qwen3VLCaptioner:
    """Startup check confirming the configured Qwen3-VL model loads cleanly."""
    return _get_local_vlm(model_name=model_name, load_in_4bit=load_in_4bit)


def unload_captioner() -> None:
    """Unload any cached local Qwen3-VL instances and release GPU VRAM."""
    caps = list(_VLM_CACHE.values())
    _VLM_CACHE.clear()
    for cap in caps:
        cap.unload()


def local_caption_frame(
    image_path: Path,
    model_name: Optional[str] = None,
) -> str:
    """Generate a short factual frame caption locally using Qwen3-VL."""
    vlm = _get_local_vlm(model_name=model_name)
    return vlm.caption_frame(image_path)


def make_vlm_captioner(llm: LLMClient) -> CaptionFn:
    """Create an optional key-frame captioner backed by the configured VLM."""
    prompt = (
        "Describe what is visibly shown in this video frame in 1-2 factual sentences: "
        "subjects, actions, diagrams, or UI elements. Do not speculate."
    )

    def _caption(image_path: Path) -> str:
        return llm.caption_image(image_path=image_path, prompt=prompt, role="optional_vision")

    return _caption


def _key_frame_indices(n: int, k: int) -> Set[int]:
    if n <= 0 or k <= 0:
        return set()
    if k >= n:
        return set(range(n))
    if k == 1:
        return {0}
    step = (n - 1) / (k - 1)
    return {round(i * step) for i in range(k)}


def _build_spans(frames: List[SampledFrame], duration: Optional[float]) -> List[Tuple[float, float, Path]]:
    spans: List[Tuple[float, float, Path]] = []
    for idx, (ts, path) in enumerate(frames):
        start = max(0.0, float(ts))
        if idx + 1 < len(frames):
            end = max(start, float(frames[idx + 1][0]))
        elif duration is not None and duration >= start:
            end = float(duration)
        else:
            end = start + 1.0
        spans.append((start, end, path))
    return spans


def analyze_visual(
    video: Video,
    store: JsonStore,
    work_dir: str | Path,
    llm: Optional[LLMClient] = None,
    sampler: Optional[FrameSamplerFn] = None,
    captioner: Optional[CaptionFn] = None,
    ocr: OcrFn = run_ocr,
    dedup_threshold: float = settings.frame_dedup_threshold,
    use_vlm: Optional[bool] = None,
    vlm_max_key_frames: Optional[int] = None,
    build_clip_index: bool = False,
    clip_sampler: DenseSamplerFn = sample_dense_frames,
    clip_image_encoder: Optional[ClipImageEncoderFn] = None,
    unload_after: bool = False,
) -> Tuple[Video, List[VisualSegment]]:
    """Sample sparse frames (scene + 15s fallback, deduped, capped by MAX_FRAMES),
    run Qwen3-VL caption + OCR, unload captioner from VRAM, and build dense 1 fps CLIP index.
    """
    cfg = Settings()
    frame_dir = Path(work_dir) / f"{video.id}_frames"
    use_sampler = sampler or (lambda vp, od, dur: sample_scene_frames(vp, od, duration=dur))

    enable_vlm = use_vlm if use_vlm is not None else cfg.use_vlm_captioner
    max_vlm = vlm_max_key_frames if vlm_max_key_frames is not None else cfg.vlm_max_key_frames
    vlm_fn = make_vlm_captioner(llm or LLMClient()) if (captioner is None and enable_vlm and max_vlm > 0) else None

    segments: List[VisualSegment] = []
    try:
        raw_frames = use_sampler(video.path, frame_dir, video.duration)
        frames = deduplicate_frames(raw_frames, sim_threshold=dedup_threshold)
        spans = _build_spans(frames, video.duration)
        key_indices = _key_frame_indices(len(spans), max_vlm) if vlm_fn is not None else set()

        for idx, (start, end, frame_path) in enumerate(spans):
            if captioner is not None:
                caption = captioner(frame_path).strip()
            elif idx in key_indices and vlm_fn is not None:
                caption = vlm_fn(frame_path).strip()
            else:
                caption = local_caption_frame(frame_path).strip()

            ocr_text = ocr(frame_path).strip()
            if caption or ocr_text:
                segments.append(
                    VisualSegment(
                        video_id=video.id,
                        start=start,
                        end=end,
                        caption=caption,
                        ocr_text=ocr_text,
                    )
                )

        # Free captioner VRAM before loading CLIP ViT-B/32 for dense indexing.
        if build_clip_index:
            unload_captioner()
            build_dense_clip_index(
                video_id=video.id,
                video_path=video.path,
                work_dir=work_dir,
                store=store,
                duration=video.duration,
                fps=cfg.clip_fps,
                model_name=cfg.clip_model_name,
                sampler=clip_sampler,
                image_encoder=clip_image_encoder,
            )

        video.status = VideoStatus.VISUAL_DONE
    except Exception as e:
        video.status = VideoStatus.FAILED
        video.error = f"visual analysis failed: {e}"
        store.save_video(video)
        return video, []
    finally:
        if unload_after:
            unload_captioner()

    store.save("visual", video.id, segments)
    store.save_video(video)
    return video, segments
