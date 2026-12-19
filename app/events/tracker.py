"""Person detection (RT-DETR via Hugging Face, non-AGPL) and ByteTrack-style IoU tracking."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.gpu import has_cuda, release_gpu_memory
from app.schemas import ShotSegment, TrackedPerson

Detection = Tuple[Tuple[float, float, float, float], float]  # (x1, y1, x2, y2), score
PersonDetectorFn = Callable[[Path], List[Detection]]

_RTDETR_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def detect_people_rtdetr(
    image_path: Path,
    model_name: str = "PekingU/rtdetr_r50vd",
    score_threshold: float = 0.45,
) -> List[Detection]:
    """Detect people in a frame using Hugging Face RT-DETR (Apache-2.0, non-AGPL)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, RTDetrForObjectDetection

    if model_name not in _RTDETR_CACHE:
        proc = AutoImageProcessor.from_pretrained(model_name)
        dev = "cuda" if has_cuda() else "cpu"
        dtype = torch.float16 if dev == "cuda" else torch.float32
        model = RTDetrForObjectDetection.from_pretrained(model_name, torch_dtype=dtype).to(dev)
        model.eval()
        _RTDETR_CACHE[model_name] = (proc, model)

    proc, model = _RTDETR_CACHE[model_name]
    dev = getattr(model, "device", "cpu")
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
        target_sizes = torch.tensor([[img.height, img.width]])
        inputs = proc(images=img, return_tensors="pt")
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
        res = proc.post_process_object_detection(
            outputs, target_sizes=target_sizes, threshold=score_threshold
        )[0]

    id2label = getattr(model.config, "id2label", {})
    out: List[Detection] = []
    for box, score, label_id in zip(res["boxes"], res["scores"], res["labels"]):
        lbl = str(id2label.get(int(label_id), "")).lower()
        if lbl == "person":
            coords = tuple(float(x) for x in box.tolist())
            out.append((coords, float(score)))  # type: ignore[arg-type]
    return out


def unload_detector() -> None:
    """Unload cached RT-DETR detector from RAM/VRAM."""
    objs = list(_RTDETR_CACHE.values())
    _RTDETR_CACHE.clear()
    release_gpu_memory(*objs)


def track_people_in_shots(
    video_id: str,
    shots: List[ShotSegment],
    frames_by_shot: Dict[str, List[Tuple[float, Path]]],
    detector: PersonDetectorFn = detect_people_rtdetr,
    iou_threshold: float = 0.30,
    unload_after: bool = True,
) -> List[TrackedPerson]:
    """Track detected people across frames in non-replay shots using IoU association."""
    tracks: List[TrackedPerson] = []
    next_id = 1

    try:
        for shot in shots:
            if shot.is_replay:
                continue
            frames = frames_by_shot.get(shot.shot_id, [])
            active: Dict[int, Tuple[Tuple[float, float, float, float], float, float, float]] = {}

            for ts, fpath in frames:
                dets = detector(fpath)
                matched_tracks = set()
                for box, conf in dets:
                    best_tid = None
                    best_iou = iou_threshold
                    for tid, (prev_box, _, _, _) in active.items():
                        if tid in matched_tracks:
                            continue
                        val = _iou(prev_box, box)
                        if val >= best_iou:
                            best_iou = val
                            best_tid = tid

                    if best_tid is not None:
                        _, t_start, _, best_conf = active[best_tid]
                        active[best_tid] = (box, t_start, ts, max(best_conf, conf))
                        matched_tracks.add(best_tid)
                    else:
                        active[next_id] = (box, ts, ts, conf)
                        matched_tracks.add(next_id)
                        next_id += 1

            for tid, (_, t_start, t_end, conf) in active.items():
                tracks.append(
                    TrackedPerson(
                        video_id=video_id,
                        start=max(0.0, t_start),
                        end=max(t_start, t_end),
                        track_id=tid,
                        confidence=round(conf, 4),
                    )
                )
    finally:
        if unload_after:
            unload_detector()

    return tracks
