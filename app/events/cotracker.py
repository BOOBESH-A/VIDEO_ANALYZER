"""CoTracker3 point tracking on feet, knees, and hurdle bars.

NOTE: CoTracker3 code and weights are licensed under CC-BY-NC-4.0 (non-commercial).
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np

from app.events.sam2_tracker import NativeFrame
from app.gpu import has_cuda, release_gpu_memory

# Per-frame tracked 2D points: {"foot": (x, y), "knee": (x, y), "hurdle_bar": (x, y)}
FramePoints = Dict[str, Tuple[float, float]]
PointTrackerFn = Callable[[List[NativeFrame], Dict[str, Tuple[float, float]]], List[FramePoints]]


def run_cotracker3(
    frames: List[NativeFrame],
    seed_points: Dict[str, Tuple[float, float]],
    hub_repo: str = "facebookresearch/co-tracker",
    model_name: str = "cotracker3_offline",
) -> List[FramePoints]:
    """Track seed points (feet, knees, hurdle bars) across native frames using CoTracker3 (CC-BY-NC-4.0)."""
    if not frames or not seed_points:
        return [{} for _ in frames]

    import torch
    from PIL import Image

    device = "cuda" if has_cuda() else "cpu"
    model = torch.hub.load(hub_repo, model_name).to(device)
    model.eval()

    labels = list(seed_points.keys())
    queries = torch.tensor(
        [[0.0, float(seed_points[lbl][0]), float(seed_points[lbl][1])] for lbl in labels],
        dtype=torch.float32,
        device=device,
    )[None]

    vid_arr = []
    for _, _, p in frames:
        with Image.open(p) as raw:
            vid_arr.append(np.asarray(raw.convert("RGB"), dtype=np.uint8))
    video = torch.from_numpy(np.stack(vid_arr)).permute(0, 3, 1, 2)[None].float().to(device)

    out: List[FramePoints] = [{} for _ in frames]
    try:
        with torch.inference_mode():
            pred_tracks, _ = model(video, queries=queries)
        coords = pred_tracks[0].detach().cpu().numpy()  # (T, N, 2)
        for t in range(min(len(frames), coords.shape[0])):
            for n, lbl in enumerate(labels):
                out[t][lbl] = (float(coords[t, n, 0]), float(coords[t, n, 1]))
    finally:
        release_gpu_memory(model, video, queries)

    return out
