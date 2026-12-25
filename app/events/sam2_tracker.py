"""Native-FPS video decoding and SAM 2 streaming mask tracking (Apache-2.0)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from app.config import resolve_media_binary
from app.gpu import has_cuda, release_gpu_memory

NativeFrame = Tuple[int, float, Path]  # (frame_idx, timestamp_s, path)
# Per-frame masks keyed by object label: {"athlete": mask, "leg": mask, "hurdle_bar": mask}
FrameMasks = Dict[str, np.ndarray]
Sam2RunnerFn = Callable[[List[NativeFrame], Dict[str, Tuple[float, float]]], List[FrameMasks]]


def probe_native_fps(video_path: str | Path) -> float:
    """Return native frame rate of a video using ffprobe (defaults to 30.0 if unknown)."""
    try:
        out = subprocess.run(
            [
                resolve_media_binary("ffprobe"),
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
        rate_str = json.loads(out)["streams"][0]["r_frame_rate"]
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            fps = float(num) / max(1.0, float(den))
        else:
            fps = float(rate_str)
        return fps if fps > 0 else 30.0
    except Exception:
        return 30.0


def decode_native_frames(
    video_path: str | Path,
    out_dir: str | Path,
) -> Tuple[float, List[NativeFrame]]:
    """Decode EVERY frame at native frame rate (no sampling)."""
    fps = probe_native_fps(video_path)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    pattern = str(dest / "native_%06d.jpg")

    try:
        subprocess.run(
            [
                resolve_media_binary("ffmpeg"),
                "-y",
                "-i",
                str(video_path),
                "-vsync",
                "0",
                "-q:v",
                "3",
                pattern,
            ],
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg not found; install FFmpeg") from e
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"native frame decode failed: {e}") from e

    files = sorted(dest.glob("native_*.jpg"))
    frames = [(i, i / fps, p) for i, p in enumerate(files)]
    return fps, frames


def run_sam2_streaming(
    frames: List[NativeFrame],
    seed_points: Dict[str, Tuple[float, float]],
    model_id: str = "facebook/sam2.1-hiera-tiny",
) -> List[FrameMasks]:
    """Stream frames through SAM 2 (Apache-2.0, fp16 on T4) and return per-frame boolean masks."""
    if not frames:
        return []

    import torch
    from PIL import Image
    from sam2.sam2_video_predictor import SAM2VideoPredictor  # type: ignore[import-not-found]

    device = "cuda" if has_cuda() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    predictor = SAM2VideoPredictor.from_pretrained(model_id, torch_dtype=dtype).to(device)
    frame_dir = str(frames[0][2].parent)

    results: List[FrameMasks] = [{} for _ in frames]
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=frame_dir)
            labels = list(seed_points.keys())
            for obj_id, lbl in enumerate(labels, start=1):
                x, y = seed_points[lbl]
                predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=0,
                    obj_id=obj_id,
                    points=np.array([[x, y]], dtype=np.float32),
                    labels=np.array([1], dtype=np.int32),
                )
            for f_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
                if 0 <= f_idx < len(results):
                    for oid, logits in zip(out_obj_ids, out_mask_logits):
                        lbl = labels[int(oid) - 1]
                        results[f_idx][lbl] = (logits[0] > 0.0).detach().cpu().numpy()
    finally:
        release_gpu_memory(predictor)

    return results
