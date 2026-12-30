"""Landmarks of faces and hands and person segmentation, for photos and clay renders (MediaPipe, local)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Classes of the selfie multiclass model.
BACKGROUND, HAIR, BODY_SKIN, FACE_SKIN, CLOTHES, OTHER = range(6)


def models_dir() -> Path:
    override = os.environ.get("SCAN_ENGINE_MODELS")
    return Path(override) if override else Path(__file__).resolve().parents[3] / "models"


@dataclass(slots=True)
class FaceDetection:
    points: NDArray[np.float64]  # (478, 2) pixels in the input image
    pose: NDArray[np.float64]  # 4x4 head pose estimated by the model
    crop: tuple[int, int, int, int]  # x0, y0, x1, y1 region that worked


@cache
def _landmarker() -> Any:
    from mediapipe.tasks.python import BaseOptions, vision

    data = (models_dir() / "face_landmarker.task").read_bytes()
    return vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=data),
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            output_facial_transformation_matrixes=True,
        )
    )


@cache
def _hand_landmarker() -> Any:
    from mediapipe.tasks.python import BaseOptions, vision

    data = (models_dir() / "hand_landmarker.task").read_bytes()
    return vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=data),
            num_hands=2,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
        )
    )


@cache
def _segmenter() -> Any:
    from mediapipe.tasks.python import BaseOptions, vision

    data = (models_dir() / "selfie_multiclass_256x256.tflite").read_bytes()
    return vision.ImageSegmenter.create_from_options(
        vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=data), output_confidence_masks=True
        )
    )


def _mp_image(rgb: NDArray[np.uint8]) -> Any:
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


def detect_face(
    rgb: NDArray[np.uint8], crop: tuple[int, int, int, int] | None = None
) -> FaceDetection | None:
    """Find the face. The model works on a small input, so pass a head crop for full-body photos."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = crop or (0, 0, w, h)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    res = _landmarker().detect(_mp_image(rgb[y0:y1, x0:x1]))
    if not res.face_landmarks:
        return None
    pts = np.array([[p.x * (x1 - x0) + x0, p.y * (y1 - y0) + y0] for p in res.face_landmarks[0]])
    return FaceDetection(pts, np.array(res.facial_transformation_matrixes[0]), (x0, y0, x1, y1))


@dataclass(slots=True)
class HandDetection:
    points: NDArray[np.float64]  # (21, 2) pixels: the wrist, then four joints for each finger from the thumb
    left: bool  # the person's left hand
    score: float


def detect_hands(rgb: NDArray[np.uint8]) -> list[HandDetection]:
    h, w = rgb.shape[:2]
    res = _hand_landmarker().detect(_mp_image(rgb))
    return [
        HandDetection(
            np.array([[p.x * w, p.y * h] for p in points]),
            kind[0].category_name == "Left",
            float(kind[0].score),
        )
        for points, kind in zip(res.hand_landmarks, res.handedness, strict=True)
    ]


def steady_landmarks(
    rgb: NDArray[np.uint8], crop: tuple[int, int, int, int] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Landmarks averaged over slightly different crops, and how much each one jumps between them."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = crop or (0, 0, w, h)
    found = []
    for cut in (0.0, 0.03, 0.06, 0.09):
        dx, dy = round((x1 - x0) * cut), round((y1 - y0) * cut)
        seen = detect_face(rgb, (x0 + dx, y0 + dy, x1 - dx, y1 - dy))
        if seen is not None:
            found.append(seen.points)
    if len(found) < 2:
        return None
    all_points = np.stack(found)
    spread = np.linalg.norm(all_points - all_points.mean(axis=0), axis=2)
    return all_points.mean(axis=0), spread.mean(axis=0)


def segment(rgb: NDArray[np.uint8]) -> NDArray[np.float32]:
    """Per-class confidence, (H, W, 6)."""
    res = _segmenter().segment(_mp_image(rgb))
    return np.stack([np.squeeze(m.numpy_view()) for m in res.confidence_masks], axis=-1).astype(np.float32)


def largest(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """The biggest connected part, which leaves out hands and people in the background."""
    from scipy.ndimage import label

    blobs, count = label(mask)
    return blobs == np.argmax(np.bincount(blobs.ravel())[1:]) + 1 if count > 1 else mask


def head_box(classes: NDArray[np.float32], pad: float = 0.35) -> tuple[int, int, int, int] | None:
    """Box around face skin and nearby hair, for a second, closer look at the face."""
    face = largest(classes[..., FACE_SKIN] > 0.5)
    if face.sum() < 50:
        return None
    ys, xs = np.nonzero(face)
    x0, x1 = np.percentile(xs, [1, 99])
    y0, y1 = np.percentile(ys, [1, 99])
    s = max(x1 - x0, y1 - y0)
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, s * (0.5 + pad) * 1.4
    return int(cx - r), int(cy - r), int(cx + r), int(cy + r)
