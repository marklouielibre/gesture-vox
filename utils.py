"""Shared helpers for the Gesture Vox MediaPipe Tasks applications."""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# MediaPipe HandLandmarker topology, expressed directly so this module does not
# depend on the deprecated mp.solutions API.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def ensure_hand_landmarker_model(model_path: str | os.PathLike[str] = "hand_landmarker.task") -> str:
    """Return the model path, downloading the official task asset if needed."""
    path = Path(model_path)
    if path.is_file() and path.stat().st_size > 0:
        return str(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".download")
    try:
        urllib.request.urlretrieve(MODEL_URL, temporary_path)
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise OSError("The downloaded Hand Landmarker model is empty.")
        os.replace(temporary_path, path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return str(path)


def create_video_hand_landmarker(
    model_path: str | os.PathLike[str] = "hand_landmarker.task",
    *,
    num_hands: int = 1,
) -> vision.HandLandmarker:
    """Create a MediaPipe Tasks HandLandmarker configured for VIDEO input."""
    asset_path = ensure_hand_landmarker_model(model_path)
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=asset_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def next_video_timestamp_ms(previous_timestamp_ms: int) -> int:
    """Return a strictly increasing integer timestamp for detect_for_video."""
    return max(int(time.monotonic() * 1000), int(previous_timestamp_ms) + 1)


def _landmark_array(hand_landmarks: Iterable[object] | np.ndarray) -> np.ndarray:
    """Convert MediaPipe points, a 21x3 array, or a flat legacy CSV row."""
    try:
        coords = np.asarray(hand_landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        coords = np.asarray(
            [[float(point.x), float(point.y), float(point.z)] for point in hand_landmarks],
            dtype=np.float64,
        )
    if coords.shape == (63,):
        coords = coords.reshape(21, 3)
    if coords.shape != (21, 3):
        raise ValueError(f"Expected 21 hand landmarks, a 21x3 array, or 63 flat values; got {coords.shape}.")
    if not np.isfinite(coords).all():
        raise ValueError("Hand landmarks contain non-finite values.")
    return coords


class ExponentialLandmarkSmoother:
    """Apply an EMA to consecutive 21x3 hand landmarks.

    The returned array is a copy, so callers can safely pass it to drawing and
    feature extraction. Call ``reset`` immediately after a missed hand frame.
    """

    def __init__(self, alpha: float = 0.65) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("EMA alpha must be in the interval (0, 1].")
        self.alpha = float(alpha)
        self._previous: np.ndarray | None = None

    def update(self, hand_landmarks: Iterable[object] | np.ndarray) -> np.ndarray:
        current = _landmark_array(hand_landmarks)
        if self._previous is None:
            self._previous = current.copy()
        else:
            self._previous = self.alpha * current + (1.0 - self.alpha) * self._previous
        return self._previous.copy()

    def reset(self) -> None:
        self._previous = None


def normalize_landmark_coordinates(hand_landmarks: Iterable[object] | np.ndarray) -> np.ndarray:
    """Return the legacy 63 wrist-relative, scale-normalized coordinates."""
    coords = _landmark_array(hand_landmarks)
    coords = coords - coords[0]
    max_distance = float(np.max(np.linalg.norm(coords, axis=1)))
    if max_distance > 0.0:
        coords = coords / max_distance
    return coords.astype(np.float32, copy=False).reshape(63)


def normalize_landmarks(hand_landmarks: Iterable[object] | np.ndarray) -> np.ndarray:
    """Return 79 deterministic features: 63 normalized coordinates plus 16 geometry values.

    Flat 63-value rows from the existing ``asl_landmarks.csv`` are accepted and
    re-normalized, which is idempotent for rows written by the legacy collector.
    """
    coords = normalize_landmark_coordinates(hand_landmarks).reshape(21, 3)

    thumb_tip = coords[4]
    thumb_targets = (8, 12, 16, 20, 6, 10, 14, 18, 5, 17)
    thumb_distances = [float(np.linalg.norm(thumb_tip - coords[index])) for index in thumb_targets]

    finger_tips = (8, 12, 16, 20)
    finger_mcps = (5, 9, 13, 17)
    curl_ratios = []
    for tip_index, mcp_index in zip(finger_tips, finger_mcps):
        tip_distance = float(np.linalg.norm(coords[tip_index] - coords[0]))
        mcp_distance = float(np.linalg.norm(coords[mcp_index] - coords[0]))
        curl_ratios.append(tip_distance / max(mcp_distance, 1e-8))

    index_middle_distance = float(np.linalg.norm(coords[8] - coords[12]))
    palm_width = float(np.linalg.norm(coords[5] - coords[17]))
    signed_crossing_offset = float(coords[8, 0] - coords[12, 0]) / max(palm_width, 1e-8)

    geometric = np.asarray(
        [*thumb_distances, *curl_ratios, index_middle_distance, signed_crossing_offset],
        dtype=np.float32,
    )
    return np.concatenate((coords.astype(np.float32, copy=False).reshape(63), geometric))


def is_open_palm(hand_landmarks: Iterable[object] | np.ndarray) -> bool:
    """Detect a five-finger open palm using wrist-relative 3D hand geometry.

    All four non-thumb fingertips must be clearly farther from the wrist than
    their PIP joints. The thumb must also sit outside the palm center and away
    from both MCP corners, which rejects the tucked thumb in ASL ``B``.
    Ratios are normalized by palm width, so the test is scale independent.
    """
    coords = _landmark_array(hand_landmarks)
    wrist = coords[0]
    palm_width = float(np.linalg.norm(coords[5] - coords[17]))
    if palm_width < 1e-6:
        return False

    for tip_index, pip_index in ((8, 6), (12, 10), (16, 14), (20, 18)):
        tip_distance = float(np.linalg.norm(coords[tip_index] - wrist))
        pip_distance = float(np.linalg.norm(coords[pip_index] - wrist))
        # The ratio tolerates hand tilt; the absolute margin prevents near-equal
        # distances on bent fingers from passing due to coordinate noise.
        if tip_distance < pip_distance * 1.10 or tip_distance - pip_distance < 0.035 * palm_width:
            return False

    thumb_tip = coords[4]
    palm_center = np.mean(coords[[5, 9, 13, 17]], axis=0)
    thumb_to_index = float(np.linalg.norm(thumb_tip - coords[5])) / palm_width
    thumb_to_pinky = float(np.linalg.norm(thumb_tip - coords[17])) / palm_width
    thumb_to_center = float(np.linalg.norm(thumb_tip - palm_center)) / palm_width
    return (
        thumb_to_index >= 0.45
        and thumb_to_pinky >= 0.65
        and thumb_to_center >= 0.70
    )


def draw_hand_skeleton(frame: np.ndarray, hand_landmarks: Iterable[object]) -> np.ndarray:
    """Draw all hand landmarks and bone connections on a BGR OpenCV frame."""
    coords = _landmark_array(hand_landmarks)
    height, width = frame.shape[:2]
    points = [
        (int(np.clip(round(point[0] * width), 0, width - 1)),
         int(np.clip(round(point[1] * height), 0, height - 1)))
        for point in coords
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (55, 220, 120), 2, cv2.LINE_AA)
    for index, point in enumerate(points):
        color = (0, 220, 255) if index in (4, 8, 12, 16, 20) else (255, 255, 255)
        cv2.circle(frame, point, 4, (12, 12, 12), -1, cv2.LINE_AA)
        cv2.circle(frame, point, 2, color, -1, cv2.LINE_AA)
    return frame


def _xy(point: object) -> tuple[float, float]:
    if hasattr(point, "x") and hasattr(point, "y"):
        return float(point.x), float(point.y)
    values = tuple(point)  # type: ignore[arg-type]
    return float(values[0]), float(values[1])


def detect_motion_gesture(
    base_letter: str | None,
    pinky_history: Sequence[object],
    index_history: Sequence[object],
) -> str | None:
    """Override static letters with J or Z when the matching fingertip moved."""
    base = base_letter.upper() if base_letter else None

    if base == "I" and len(pinky_history) >= 3:
        points = [_xy(point) for point in pinky_history]
        x_start, y_start = points[0]
        x_end, y_end = points[-1]
        dx, dy = x_end - x_start, y_end - y_start
        if dy > 0.10 and abs(dx) > 0.05:
            return "J"

    if base in {"D", "Z", "I", "G", "X"} and len(index_history) >= 4:
        points = [_xy(point) for point in index_history]
        # Examine the most recent four distinct trajectory samples: horizontal,
        # diagonal return, then horizontal again, with a downward overall drift.
        p0, p1, p2, p3 = points[-4:]
        dx1, dy1 = p1[0] - p0[0], p1[1] - p0[1]
        dx_mid, dy_mid = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = p3[0] - p2[0], p3[1] - p2[1]
        dy_total = p3[1] - p0[1]
        horizontal_ends = abs(dy1) <= 0.07 and abs(dy2) <= 0.07
        zigzag = dx1 * dx_mid < 0 and dx_mid * dx2 < 0
        if (
            abs(dx1) > 0.06
            and abs(dx2) > 0.06
            and dy_total > 0.08
            and abs(dy_mid) > 0.04
            and horizontal_ends
            and zigzag
        ):
            return "Z"

    return base
