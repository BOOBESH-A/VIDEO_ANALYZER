"""Change-triggered, high-readability OCR with line-span merging.

- Compares consecutive native-resolution frames via tiny grayscale MAD diff
  (plus periodic refresh every 10s) so static slides skip redundant OCR.
- Upscales 2x (or splits large frames into overlapping 2x2 tiles) before OCR.
- Uses RapidOCR (ONNX) first, falling back to Tesseract if needed.
- Merges consecutive identical/near-identical reads into single [start, end] spans.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
from rapidfuzz import fuzz

from app.schemas import VisualSegment

_OCR_ENGINE: Optional[object] = None


def _get_rapidocr():
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    return _OCR_ENGINE


def frame_gray_thumb(image_path: Path, size: Tuple[int, int] = (32, 32)) -> Optional[np.ndarray]:
    """Load a tiny float32 grayscale thumbnail in [0, 1] for fast change detection."""
    try:
        from PIL import Image

        with Image.open(image_path) as img:
            gray = img.convert("L").resize(size)
            return np.asarray(gray, dtype=np.float32) / 255.0
    except Exception:
        return None


def frames_changed(
    prev_thumb: Optional[np.ndarray],
    cur_thumb: Optional[np.ndarray],
    diff_threshold: float = 0.025,
) -> bool:
    """Return True if mean absolute grayscale difference exceeds `diff_threshold`."""
    if prev_thumb is None or cur_thumb is None:
        return True
    mad = float(np.mean(np.abs(cur_thumb - prev_thumb)))
    return mad >= diff_threshold


def prepare_ocr_images(
    image_path: Path,
    upscale_factor: float = 2.0,
    tile_min_long_edge: int = 1280,
    overlap: float = 0.15,
) -> List[object]:
    """Return upscaled image or overlapping 2x2 tiles for readable small-text OCR."""
    from PIL import Image

    with Image.open(image_path) as raw:
        rgb = raw.convert("RGB")
        w, h = rgb.size
        if max(w, h) < tile_min_long_edge:
            nw = min(2560, max(1, int(round(w * upscale_factor))))
            nh = min(2560, max(1, int(round(h * upscale_factor))))
            return [rgb.resize((nw, nh), Image.Resampling.LANCZOS)]

        # Overlapping 2x2 tiles for high-res screens/slides
        mid_x, mid_y = w // 2, h // 2
        ox = int(w * overlap * 0.5)
        oy = int(h * overlap * 0.5)
        boxes = [
            (0, 0, min(w, mid_x + ox), min(h, mid_y + oy)),
            (max(0, mid_x - ox), 0, w, min(h, mid_y + oy)),
            (0, max(0, mid_y - oy), min(w, mid_x + ox), h),
            (max(0, mid_x - ox), max(0, mid_y - oy), w, h),
        ]
        tiles = []
        for box in boxes:
            crop = rgb.crop(box)
            cw, ch = crop.size
            tiles.append(crop.resize((min(2048, cw * 2), min(2048, ch * 2)), Image.Resampling.LANCZOS))
        return tiles


def _dedup_lines(lines: List[str]) -> List[str]:
    kept: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if any(fuzz.ratio(s.lower(), ex.lower()) >= 92.0 for ex in kept):
            continue
        kept.append(s)
    return kept


def run_readable_ocr(image_path: Path, preprocess: bool = True) -> str:
    """Run RapidOCR on 2x-upscaled / 2x2-tiled frames, falling back to Tesseract."""
    images = prepare_ocr_images(image_path) if preprocess else None
    lines: List[str] = []

    try:
        engine = _get_rapidocr()
        targets = images if images is not None else [str(image_path)]
        for tgt in targets:
            inp = np.asarray(tgt) if not isinstance(tgt, str) else tgt
            result, _ = engine(inp)
            if result:
                for item in result:
                    if len(item) >= 2 and str(item[1]).strip():
                        lines.append(str(item[1]).strip())
    except Exception:
        lines = []

    if not lines and shutil.which("tesseract"):
        try:
            import pytesseract
            from PIL import Image

            targets = images if images is not None else [Image.open(image_path).convert("RGB")]
            for tgt in targets:
                txt = pytesseract.image_to_string(tgt)
                lines.extend(ln.strip() for ln in txt.splitlines() if ln.strip())
        except Exception:
            pass

    return " | ".join(_dedup_lines(lines))


def merge_ocr_spans(
    video_id: str,
    reads: List[Tuple[float, float, str]],
    fuzzy_threshold: float = 88.0,
) -> List[VisualSegment]:
    """Merge consecutive identical or near-identical OCR reads into [start, end] spans."""
    merged: List[VisualSegment] = []
    for start, end, text in reads:
        cleaned = text.strip()
        if not cleaned:
            continue
        if merged and fuzz.token_set_ratio(merged[-1].ocr_text.lower(), cleaned.lower()) >= fuzzy_threshold:
            prev = merged[-1]
            # Keep the richer (longer) OCR text observed during the span.
            best_txt = cleaned if len(cleaned) > len(prev.ocr_text) else prev.ocr_text
            merged[-1] = VisualSegment(
                video_id=video_id,
                start=prev.start,
                end=max(prev.end, end),
                caption="",
                ocr_text=best_txt,
            )
        else:
            merged.append(
                VisualSegment(
                    video_id=video_id,
                    start=start,
                    end=max(start, end),
                    caption="",
                    ocr_text=cleaned,
                )
            )
    return merged


def run_change_triggered_ocr(
    video_id: str,
    dense_frames: List[Tuple[float, float, Path]],
    ocr_fn: Callable[[Path], str] = run_readable_ocr,
    diff_threshold: float = 0.025,
    refresh_interval_s: float = 10.0,
) -> List[VisualSegment]:
    """Run OCR only when the frame changes or every `refresh_interval_s`, then merge spans."""
    if not dense_frames:
        return []

    raw_reads: List[Tuple[float, float, str]] = []
    prev_thumb: Optional[np.ndarray] = None
    last_ocr_ts: float = -refresh_interval_s - 1.0
    last_text: str = ""

    for start, end, path in dense_frames:
        thumb = frame_gray_thumb(path)
        changed = frames_changed(prev_thumb, thumb, diff_threshold=diff_threshold)
        periodic = (start - last_ocr_ts) >= refresh_interval_s
        if changed or periodic:
            last_text = ocr_fn(path).strip()
            last_ocr_ts = start
        prev_thumb = thumb
        if last_text:
            raw_reads.append((start, end, last_text))

    return merge_ocr_spans(video_id, raw_reads)
