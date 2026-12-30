"""Works out which way is up, which way the person faces, and the file's unit.

A scan can arrive in any of 24 axis-aligned poses, upside down included. Finding the face settles both
directions at once: the detector gives landmarks, the ray hits give their 3D position, and these say
where the forehead, chin and nose are.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .floor import drop_islands, find_floor
from .mesh import Mesh, Vec

Axis = Literal["+x", "-x", "+y", "-y", "+z", "-z"]
Unit = Literal["mm", "cm", "m", "in"]
Role = Literal["body", "face"]

AXES: dict[Axis, Vec] = {
    "+y": np.array([0.0, 1, 0]),
    "-y": np.array([0.0, -1, 0]),
    "+z": np.array([0.0, 0, 1]),
    "-z": np.array([0.0, 0, -1]),
    "+x": np.array([1.0, 0, 0]),
    "-x": np.array([-1.0, 0, 0]),
}
MM_PER: dict[Unit, float] = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4}

# Face mesh landmark numbers.
FOREHEAD, CHIN, NOSE, EYE_RIGHT, EYE_LEFT = 10, 152, 1, 33, 263


@dataclass(slots=True)
class Orientation:
    up: Axis
    facing: Axis
    source: Literal["face", "shape", "assumed"]
    face_height: float | None = None  # forehead to chin in file units, when a face was found


def rotation(up: Axis, facing: Axis) -> Vec:
    """4x4 rotation that brings the scan to Y up, facing +Z."""
    y, z = AXES[up], AXES[facing]
    if abs(y @ z) > 0.5:
        raise ValueError("The up and facing directions must be at a right angle")
    m = np.eye(4)
    m[:3, :3] = np.stack([np.cross(y, z), y, z])
    return m


def _nearest(direction: Vec, not_along: Axis | None = None) -> tuple[Axis, float]:
    d = direction / max(float(np.linalg.norm(direction)), 1e-12)
    choices = [a for a in AXES if not_along is None or abs(AXES[a] @ AXES[not_along]) < 0.5]
    best = max(choices, key=lambda a: float(AXES[a] @ d))
    return best, float(AXES[best] @ d)


def _look(renderer, lo: Vec, hi: Vec, pose: Vec, yaw: float) -> tuple[Axis, Axis, float] | None:  # type: ignore[no-untyped-def]
    """Look for a face in one view. `lo`/`hi` bound the head in the posed frame."""
    from ..vision.detect import detect_face
    from ..vision.render import Camera, orthographic_view, shade_clay

    cam = orthographic_view(lo, hi, yaw, 384)
    back = pose[:3, :3].T  # render the untouched mesh with a posed camera, so one ray tree serves all
    posed = Camera(
        back @ cam.eye,
        back @ cam.target,
        min(cam.width, 768),
        cam.height,
        mm_per_px=cam.mm_per_px,
        up=tuple(back @ np.array([0.0, 1, 0])),
    )
    hit = renderer.cast(posed)
    face = detect_face(shade_clay(hit, posed))
    if face is None:
        return None
    ids = [FOREHEAD, CHIN, NOSE, EYE_RIGHT, EYE_LEFT]
    px = np.round(face.points[ids]).astype(int)
    if (px < 0).any() or (px >= [posed.width, posed.height]).any():
        return None
    p = hit.points[px[:, 1], px[:, 0]].astype(np.float64)
    if not np.isfinite(p).all():
        return None
    forehead, chin, nose, right, left = p
    up3, across = forehead - chin, left - right
    forward = np.cross(across, up3)
    forward /= max(float(np.linalg.norm(forward)), 1e-12)
    tall, wide = float(np.linalg.norm(up3)), float(np.linalg.norm(across))
    bump = float((nose - (forehead + chin + right + left) / 4) @ forward)
    if not (1.1 < tall / max(wide, 1e-9) < 3.0 and 0.03 < bump / tall < 0.6):
        return None  # not shaped like a face in 3D
    up, up_fit = _nearest(up3)
    facing, facing_fit = _nearest(forward, up)
    return (up, facing, tall) if up_fit > 0.7 and facing_fit > 0.6 else None


def _head_boxes(mesh: Mesh, pose: Vec, role: Role) -> list[tuple[Vec, Vec]]:
    v = mesh.vertices[:: max(1, len(mesh.vertices) // 200_000)] @ pose[:3, :3].T
    lo, hi = v.min(axis=0), v.max(axis=0)
    boxes = []
    for share in (0.17,) if role == "body" else (1.0, 0.6):
        top = v[v[:, 1] > hi[1] - share * (hi[1] - lo[1])]
        boxes.append((top.min(axis=0), top.max(axis=0)))
    return boxes


def detect_orientation(mesh: Mesh, role: Role) -> Orientation:
    from ..vision.render import Renderer

    mesh, _ = drop_islands(mesh)  # crumbs far from the person would shrink the head in every view
    renderer = Renderer(mesh)
    rejected = set()
    for up in AXES:
        side: Axis = "+z" if up[1] != "z" else "+y"
        pose = rotation(up, side)
        for lo, hi in _head_boxes(mesh, pose, role):
            for yaw in (0, 180, 90, 270):
                seen = _look(renderer, lo, hi, pose, yaw)
                if seen is None or seen[:2] in rejected:
                    continue
                # A single hit can be a coincidence, so look again from around the supposed front.
                again = rotation(seen[0], seen[1])
                views = [
                    _look(renderer, a, b, again, y)
                    for a, b in _head_boxes(mesh, again, role)
                    for y in (-25, -12, 0, 12, 25)
                ]
                agree = [w[2] for w in views if w and w[:2] == seen[:2]]
                if len(agree) >= 2:
                    return Orientation(seen[0], seen[1], "face", float(np.median(agree)))
                rejected.add(seen[:2])
    return _from_shape(mesh, role)


def _from_shape(mesh: Mesh, role: Role) -> Orientation:
    """Without a visible face, a body's long axis and floor still give the up direction."""
    if role == "face":
        return Orientation("+y", "+z", "assumed")
    lo, hi = mesh.bounds
    axis = "xyz"[int(np.argmax(hi - lo))]
    ups: list[Axis] = [a for a in AXES if a[1] == axis]
    floors = {}
    for up in ups:
        side: Axis = "+z" if axis != "z" else "-y"
        floor = find_floor(mesh.transformed(rotation(up, side)))
        floors[up] = floor.area if floor else 0.0
    best = max(ups, key=lambda a: floors[a])
    facing: Axis = "+z" if axis != "z" else "-y"
    return Orientation(best, facing, "shape" if floors[best] > 0 else "assumed")


def guess_unit(extent: float, role: Role, face_height: float | None = None) -> tuple[Unit, bool]:
    """Unit whose reading gives a human size, and whether the evidence is clear.

    `extent` is the person's height for a body, or the largest dimension of a face scan.
    """
    if face_height:
        lo, hi, size = 130.0, 230.0, face_height
    elif role == "body":
        lo, hi, size = 1000.0, 2300.0, extent
    else:
        lo, hi, size = 180.0, 900.0, extent
    fits: list[Unit] = [u for u, k in MM_PER.items() if lo <= size * k <= hi]
    if fits:
        return fits[0], len(fits) == 1
    middle = math.sqrt(lo * hi)
    return min(MM_PER, key=lambda u: abs(math.log(max(size, 1e-12) * MM_PER[u] / middle))), False
