"""Lines up the face scan with the head of the body scan.

Landmarks found on renders of both heads give a first fit; trimmed ICP on the facial skin refines it.
Hair, collar and neck are left out: they move between two scans while the face stays rigid.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .mesh import Mesh, Vec

SCALE_LOCK = 0.03  # two scans of one person from one scanner; a smaller difference is measuring noise

# Numbers in the landmark model.
FOREHEAD, CHIN, NOSE = 10, 152, 1


# Where the edge of the face runs on any head: angle from straight ahead for positions around the face,
# starting at the person's left and going up. Below the hairline, in front of the ears, under the chin.
# Detected outline landmarks are no use here: they sit on the silhouette, where depth is unreliable.
_OUTLINE = {0: 73, 25: 73, 45: 64, 60: 55, 90: 46, 120: 55, 135: 64, 155: 73, 180: 73}
_OUTLINE |= {205: 75, 225: 71, 245: 65, 270: 57, 295: 65, 315: 71, 335: 75}


def _outline() -> Vec:
    from scipy.ndimage import gaussian_filter1d

    corners = np.interp(np.arange(360), list(_OUTLINE), list(_OUTLINE.values()), period=360)
    return np.asarray(gaussian_filter1d(corners, 8, mode="wrap"))


OUTLINE_DEG = _outline()


class MergeError(ValueError):
    """The scans can't be joined like this. The message is shown to the user."""


def _axes(across: Vec, up: Vec) -> Vec:
    with np.errstate(invalid="ignore", divide="ignore"):
        x = across / np.linalg.norm(across)
        y = up - (up @ x) * x
        y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)])


@dataclass(slots=True)
class HeadFrame:
    """Directions seen from the middle of the head: angle from straight ahead, and position around it."""

    centre: Vec
    axes: Vec  # rows: the person's left, up, forward
    face_height: float  # hairline to chin
    nose: Vec

    @classmethod
    def from_pins(cls, eye_right: Vec, eye_left: Vec, chin: Vec, nose: Vec) -> HeadFrame:
        """Proportions of a typical face stand in for the forehead, which has no point to pin."""
        eyes = (eye_right + eye_left) / 2
        axes = _axes(eye_left - eye_right, eyes - chin)
        size = float(np.linalg.norm(eyes - chin))
        if size < 1e-6 or not np.isfinite(axes).all():
            raise MergeError("The pins are too close together.")
        lean = 0.115  # the line from chin to eyes leans back a little compared with chin to forehead
        up = axes[1] - lean * axes[2]
        centre = eyes - size * (0.207 * axes[1] + 0.554 * axes[2])
        return cls(centre, _axes(axes[0], up), 1.45 * size, nose)

    @property
    def radius(self) -> float:
        """Typical distance from the centre to the skin."""
        return 0.58 * self.face_height

    def moved(self, m: Vec) -> HeadFrame:
        k = float(np.cbrt(np.linalg.det(m[:3, :3])))
        axes = self.axes @ m[:3, :3].T / k
        return HeadFrame(apply(m, self.centre), axes, self.face_height * k, apply(m, self.nose))

    def polar(self, points: Vec) -> tuple[Vec, Vec, Vec]:
        """Angle from forward (degrees), position around the face (0-360), distance from the centre."""
        x, y, z = ((points - self.centre) @ self.axes.T).T
        return (
            np.degrees(np.arctan2(np.hypot(x, y), z)),
            np.degrees(np.arctan2(y, x)) % 360,
            np.sqrt(x * x + y * y + z * z),
        )

    def direction(self, away: Vec, around: Vec) -> Vec:
        a, b = np.radians(away), np.radians(around)
        local = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], axis=-1)
        return np.asarray(local @ self.axes)

    def on_face(self, points: Vec) -> NDArray[np.bool_]:
        """Points well inside the edge of the face."""
        away, around, r = self.polar(points)
        limit = OUTLINE_DEG[around.astype(int) % 360] - 8
        return np.asarray((away < limit) & (r > 0.35 * self.face_height) & (r < 0.95 * self.face_height))


@dataclass(slots=True)
class Landmarks:
    points: Vec  # (478, 3), nan where not seen
    views: int

    @property
    def seen(self) -> NDArray[np.bool_]:
        return np.isfinite(self.points[:, 0])

    def frame(self) -> HeadFrame | None:
        # Eye, brow and mouth corners: always seen face on, unlike the outline.
        p = self.points
        right, left = p[[33, 70, 61]], p[[263, 300, 291]]
        if not np.isfinite(np.concatenate([right, left, p[[FOREHEAD, CHIN, NOSE]]])).all():
            return None
        height = float(np.linalg.norm(p[FOREHEAD] - p[CHIN]))
        axes = _axes((left - right).mean(axis=0), p[FOREHEAD] - p[CHIN])
        eyes_and_mouth = np.concatenate([right[[0, 2]], left[[0, 2]]]).mean(axis=0)
        return HeadFrame(eyes_and_mouth - 0.35 * height * axes[2], axes, height, p[NOSE])


def find_landmarks(mesh: Mesh, renderer: Any = None) -> Landmarks | None:
    """3D face landmarks on an upright mesh facing +Z."""
    from ..vision.detect import detect_face
    from ..vision.render import Renderer, orthographic_view, shade_clay

    renderer = renderer or Renderer(mesh)
    lo, hi = mesh.bounds
    v = mesh.vertices[:: max(1, len(mesh.vertices) // 200_000)]
    total = np.zeros((478, 3))
    weight = np.zeros(478)
    views = 0
    box: tuple[Vec, Vec] | None = None
    for share in (0.17, 0.35, 0.6, 1.0):  # a full body, down to a scan of only the head
        top = v[v[:, 1] > hi[1] - share * (hi[1] - lo[1])]
        cam = orthographic_view(top.min(axis=0), top.max(axis=0), 0, 640)
        hit = renderer.cast(cam)
        found = detect_face(shade_clay(hit, cam))
        if found is None:
            continue
        px = np.clip(np.round(found.points).astype(int), 0, [cam.width - 1, cam.height - 1])
        p = hit.points[px[:, 1], px[:, 0]]
        p = p[np.isfinite(p[:, 0])].astype(np.float64)
        if len(p) > 300:
            middle, r = np.median(p, axis=0), 0.75 * float(np.ptp(p[:, 1]))
            box = middle - r, middle + r
            break
    if box is None:
        return None
    # A second, closer look from several sides. A landmark on the silhouette may land on the neck behind
    # it, so each one is taken mostly from the view that sees it face on.
    for yaw in (0, -20, 20, -40, 40):
        cam = orthographic_view(box[0], box[1], yaw, 768)
        hit = renderer.cast(cam)
        found = detect_face(shade_clay(hit, cam))
        if found is None:
            continue
        views += 1
        px = np.round(found.points).astype(int)
        inside = ((px >= 0) & (px < [cam.width, cam.height])).all(axis=1)
        x, y = np.where(inside[:, None], px, 0).T
        _, _, forward = cam.basis()
        w = np.clip(-(hit.normal[y, x] @ forward) - 0.4, 0, 1) ** 4 * (inside & hit.mask[y, x])
        total += np.nan_to_num(hit.points[y, x].astype(np.float64)) * w[:, None]
        weight += w
    points = np.full((478, 3), np.nan)
    ok = weight > 1e-4
    points[ok] = total[ok] / weight[ok, None]
    return Landmarks(points, views) if views else None


def similarity(source: Vec, target: Vec, weights: Vec | None = None, scaled: bool = True) -> Vec:
    """Least-squares 4x4 transform taking `source` points to `target` points."""
    w = np.ones(len(source)) if weights is None else weights
    w = w / w.sum()
    a, b = w @ source, w @ target
    p, q = source - a, target - b
    u, s, vt = np.linalg.svd((q * w[:, None]).T @ p)
    d = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    r = u @ np.diag(d) @ vt
    k = float((s * d).sum() / (w @ (p**2).sum(axis=1))) if scaled else 1.0
    m = np.eye(4)
    m[:3, :3] = k * r
    m[:3, 3] = b - k * r @ a
    return m


def apply(m: Vec, points: Vec) -> Vec:
    return points @ m[:3, :3].T + m[:3, 3]


def fit_points(source: Vec, target: Vec) -> tuple[Vec, float]:
    """Robust fit. Returns the transform and the scale it would have liked."""
    w = np.ones(len(source))
    m = similarity(source, target)
    for _ in range(15 if len(source) > 12 else 0):
        error = np.linalg.norm(apply(m, source) - target, axis=1)
        w = 1 / (1 + (error / max(2 * float(np.median(error)), 1e-9)) ** 2) ** 2
        m = similarity(source, target, w)
    wanted = float(np.cbrt(np.linalg.det(m[:3, :3])))
    if abs(wanted - 1) < SCALE_LOCK:
        m = similarity(source, target, w, scaled=False)
    return m, wanted


def vertex_normals(mesh: Mesh) -> Vec:
    c = mesh.face_cross()
    n = np.stack(
        [sum(np.bincount(mesh.faces[:, i], c[:, k], len(mesh.vertices)) for i in range(3)) for k in range(3)],
        axis=1,
    )
    return np.asarray(n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20))


def _unscaled(m: Vec, around: Vec) -> tuple[Vec, float]:
    """The same placement of the point `around` without resizing, and the scale taken out."""
    k = float(np.cbrt(np.linalg.det(m[:3, :3])))
    rigid = np.eye(4)
    rigid[:3, :3] = m[:3, :3] / k
    rigid[:3, 3] = apply(m, around) - rigid[:3, :3] @ around
    return rigid, k


def refine(
    source: Vec, normals: Vec, target: Vec, target_normals: Vec, start: Vec, scaled: bool = False
) -> tuple[Vec, Vec]:
    """Trimmed point-to-plane ICP. Returns the transform and final distances of all points."""
    from scipy.spatial import cKDTree

    tree = cKDTree(target)
    m = start.copy()
    widest = reach = 12.0
    # The nearest point of a coarse mesh can be far away even when its surface is close.
    spacing = float(np.median(tree.query(target[:: max(1, len(target) // 2000)], k=2)[0][:, 1]))
    for _ in range(40):
        p = apply(m, source)
        turn = m[:3, :3] / np.cbrt(np.linalg.det(m[:3, :3]))
        distance, index = tree.query(p, distance_upper_bound=reach, workers=-1)
        hit = np.isfinite(distance)
        q, n = target[index[hit]], target_normals[index[hit]]
        off = np.einsum("ij,ij->i", p[hit] - q, n)
        agree = np.einsum("ij,ij->i", normals[hit] @ turn.T, n) > 0.8
        if agree.sum() < 100:
            break
        limit = np.quantile(np.abs(off[agree]), 0.8)
        use = agree & (np.abs(off) <= limit)
        a, b, c = p[hit][use], n[use], off[use]
        middle = a.mean(axis=0)
        columns = [np.cross(a - middle, b), b]
        if scaled:
            columns.append(np.einsum("ij,ij->i", a - middle, b))
        x = np.linalg.lstsq(np.column_stack(columns), -c, rcond=1e-9)[0]
        angle = float(np.linalg.norm(x[:3]))
        k = x[:3] / max(angle, 1e-15)
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        r = np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx
        if scaled:
            r *= 1 + np.clip(x[6], -0.05, 0.05)
        step = np.eye(4)
        step[:3, :3] = r
        step[:3, 3] = middle + x[3:6] - r @ middle
        m = step @ m
        reach = float(np.clip(6 * limit, min(2.0 + 2 * spacing, reach), reach))
        if angle * 100 + np.linalg.norm(x[3:]) < 1e-4:
            break
    p = apply(m, source)
    distance, index = tree.query(p, distance_upper_bound=widest, workers=-1)
    hit = np.isfinite(distance)
    error = np.full(len(source), np.inf)
    error[hit] = np.abs(np.einsum("ij,ij->i", p[hit] - target[index[hit]], target_normals[index[hit]]))
    return m, error


PINS = ("eye_right", "eye_left", "nose", "chin", "mouth_right", "mouth_left")  # the first four are required
RESIZE_FIT_MM = 1.5  # 90% of the face must be this close before a difference in size is believed
GOOD_FIT_MM = 1.5  # beyond this the two scans show different faces, or are lined up wrongly


@dataclass(slots=True)
class Alignment:
    matrix: Vec  # takes the face scan to the body scan
    frame: HeadFrame  # of the body
    scale: float  # applied to the face scan; 1 when the scans already agree
    error: float  # median distance between the two faces, mm
    error_most: float  # 90% of the face is closer than this


def align(
    body: Mesh, face: Mesh, body_rays: Any, face_rays: Any, pins: Mapping[str, tuple[Vec, Vec]] | None = None
) -> Alignment:
    """Line up the face scan with the body. `pins` maps a name to its place on (face scan, body scan)."""
    if pins is not None:
        missing = [name for name in PINS[:4] if name not in pins]
        if missing:
            raise MergeError("Place the eye, nose and chin pins on both scans first.")
        on_face = np.array([pins[n][0] for n in PINS if n in pins], dtype=np.float64)
        on_body = np.array([pins[n][1] for n in PINS if n in pins], dtype=np.float64)
        start, _ = fit_points(on_face, on_body)
        off = float(np.linalg.norm(apply(start, on_face) - on_body, axis=1).max())
        if off > 15:
            raise MergeError(
                f"The pins on the two scans don't match: one is {off:.0f} mm off. Check each pair."
            )
        right, left, nose, chin = on_body[:4]
        frame = HeadFrame.from_pins(right, left, chin, nose)
    else:
        a, b = find_landmarks(face, face_rays), find_landmarks(body, body_rays)
        if a is None or b is None:
            raise MergeError(
                "No face was found on the face scan. Place the pins by hand instead."
                if a is None
                else "No face was found on the body scan. Place the pins by hand instead."
            )
        both = a.seen & b.seen
        if both.sum() < 50:
            raise MergeError(
                "Too little of the face is visible on both scans. Place the pins by hand instead."
            )
        start, _ = fit_points(a.points[both], b.points[both])
        found = b.frame()
        if found is None:
            other = a.frame()
            if other is None:
                raise MergeError("The face is only partly visible. Place the pins by hand instead.")
            found = other.moved(start)
        frame = found

    placed = apply(start, face.vertices)
    source = np.flatnonzero(frame.on_face(placed))
    source = source[:: max(1, len(source) // 40_000)]
    head = np.linalg.norm(body.vertices - frame.centre, axis=1) < 1.1 * frame.face_height
    if len(source) < 500 or head.sum() < 500:
        raise MergeError("The two faces do not overlap after lining them up.")
    points, normals = face.vertices[source], vertex_normals(face)[source]
    target, target_normals = body.vertices[head], vertex_normals(body)[head]
    # Points placed a few millimetres off can look like a difference in size, so the surfaces decide that.
    m, error = refine(points, normals, target, target_normals, start, scaled=True)
    rigid, scale = _unscaled(m, points.mean(axis=0))
    # With faces that differ, the best size drifts towards too small, so only a close match may resize.
    if abs(scale - 1) < SCALE_LOCK or np.quantile(error, 0.9) > RESIZE_FIT_MM:
        m, error = refine(points, normals, target, target_normals, rigid)
        scale = 1.0
    middle, most = np.quantile(np.minimum(error, 99.0), [0.5, 0.9])
    if middle > GOOD_FIT_MM:
        raise MergeError(
            f"The two faces don't match: they are {middle:.1f} mm apart. "
            "Check that both scans show the same person at the same size, or place the pins by hand."
        )
    return Alignment(m, frame, scale, float(middle), float(most))
