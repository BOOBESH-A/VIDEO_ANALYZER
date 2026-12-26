"""Camera-motion estimation using OpenCV ORB feature matching + RANSAC (no neural model)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from app.events.sam2_tracker import NativeFrame


def estimate_camera_shift(prev_path: Path, cur_path: Path) -> Tuple[float, float]:
    """Estimate background camera translation (dx, dy) in pixels between two frames."""
    try:
        import cv2
        import numpy as np

        img1 = cv2.imread(str(prev_path), cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(str(cur_path), cv2.IMREAD_GRAYSCALE)
        if img1 is None or img2 is None:
            return 0.0, 0.0

        orb = cv2.ORB_create(nfeatures=400)
        kp1, des1 = orb.detectAndCompute(img1, None)
        kp2, des2 = orb.detectAndCompute(img2, None)
        if des1 is None or des2 is None or len(kp1) < 6 or len(kp2) < 6:
            return 0.0, 0.0

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)[:80]
        if len(matches) < 6:
            return 0.0, 0.0

        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        mat, _ = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        if mat is None:
            return 0.0, 0.0
        return float(mat[0, 2]), float(mat[1, 2])
    except Exception:
        return 0.0, 0.0


def estimate_camera_motion_series(frames: List[NativeFrame]) -> List[Tuple[float, float]]:
    """Return per-frame (dx, dy) background camera motion across `frames`."""
    if not frames:
        return []
    shifts: List[Tuple[float, float]] = [(0.0, 0.0)]
    for i in range(1, len(frames)):
        shifts.append(estimate_camera_shift(frames[i - 1][2], frames[i][2]))
    return shifts
