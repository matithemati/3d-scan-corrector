"""Loads reference photos and suggests which side of the person each one shows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from ..api.schemas import Angle, Framing
from .detect import BACKGROUND, FACE_SKIN, HAIR, detect_face, head_box, segment

EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
MAX_PIXELS = 200_000_000


class PhotoError(ValueError):
    pass


def load_photo(path: str | Path) -> tuple[NDArray[np.uint8], float | None]:
    """Upright RGB pixels, and the 35 mm equivalent focal length if the camera recorded it."""
    import pillow_heif

    pillow_heif.register_heif_opener()
    if Path(path).suffix.lower() not in EXTENSIONS:
        raise PhotoError("this file type is not supported")
    try:
        with Image.open(path) as image:
            if image.width * image.height > MAX_PIXELS:
                raise PhotoError("the image is too large")
            focal = image.getexif().get_ifd(0x8769).get(0xA405)
            upright = ImageOps.exif_transpose(image)
            if upright.mode in ("RGBA", "LA", "PA") or "transparency" in upright.info:
                rgba = upright.convert("RGBA")
                upright = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
            pixels = np.asarray(upright.convert("RGB"))
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise PhotoError("the image could not be read") from e
    return pixels, float(focal) if focal else None


@dataclass(slots=True)
class PhotoLook:
    angle: Angle
    framing: Framing
    sure: bool  # False asks the user to check the suggestion
    face_px: int  # forehead to chin, 0 when no face is visible


def look_at(rgb: NDArray[np.uint8]) -> PhotoLook:
    """Sides are the person's own: facing the left edge of the image shows their left side."""
    h, w = rgb.shape[:2]
    scale = 1024 / max(h, w)
    small = rgb
    if scale < 1:
        small = np.asarray(
            Image.fromarray(rgb).resize((round(w * scale), round(h * scale)), Image.Resampling.BOX)
        )
    classes = segment(small)
    person = classes[..., BACKGROUND] < 0.5
    box = head_box(classes)
    if box is None:
        # A head of hair without a face is a back view. Anything else is a guess.
        seen_from_behind = (classes[..., HAIR] > 0.5).sum() > 200 and person.mean() > 0.02
        return PhotoLook("back" if seen_from_behind else "front", "full_body", False, 0)

    to_full = max(h, w) / max(small.shape[:2])
    x0, y0, x1, y1 = (round(v * to_full) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    head = segment(rgb[y0:y1, x0:x1])
    skin, hair = head[..., FACE_SKIN] > 0.5, head[..., HAIR] > 0.5
    lean = 0.0  # where the face sits relative to the hair, -1 left to 1 right
    if skin.any() and hair.sum() > 0.05 * skin.sum():
        lean = float(np.nonzero(skin)[1].mean() - np.nonzero(hair)[1].mean()) / (x1 - x0)

    face = detect_face(rgb, (x0, y0, x1, y1))
    angle: Angle
    if face is not None:
        yaw = float(np.degrees(np.arctan2(face.pose[0, 2], face.pose[2, 2])))
        size = float(np.linalg.norm(face.points[10] - face.points[152]))
        side = "right" if yaw > 0 else "left"
        # The detector flattens strong turns: a near profile reads as about 50 degrees.
        kind = "front" if abs(yaw) < 15 else "three_quarter" if abs(yaw) < 42 else "profile"
        sure = min(abs(abs(yaw) - 15), abs(abs(yaw) - 42)) > 4
    else:
        rows = np.nonzero(skin)[0]
        size = float(np.ptp(rows)) if len(rows) else 0.0
        side = "right" if lean > 0 else "left"
        kind = "profile" if abs(lean) > 0.08 else "front"
        sure = abs(lean) > 0.15
    angle = "front" if kind == "front" else f"{side}_{kind}"  # type: ignore[assignment]

    rows = np.nonzero(person.sum(axis=1) > 3)[0]
    faces_tall = float(np.ptp(rows)) * to_full / max(size, 1.0) if len(rows) else 0.0
    framing: Framing = "close_up" if faces_tall < 3 else "upper_body" if faces_tall < 6.5 else "full_body"
    return PhotoLook(angle, framing, sure, round(size))
