"""Finds the hands of a scanned person and the places of their joints.

The scan is drawn from many sides, a detector marks the joints in each picture, and the lines of sight are
brought together in space.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..geometry.mesh import Mesh, Vec
from .detect import HandDetection, detect_hands
from .render import Camera, Renderer, shade_clay

PICTURE = 512
ROUGH = 320  # enough for a first look; drawing more takes most of the time
FIELD_MM = (330.0, 400.0)  # width of a picture. The detector needs to see some of the arm as well
LEAST_VIEWS = 4
MISS_MM = 7.0  # a joint is off by this much in an ordinary picture
SPAN_MM = (110.0, 240.0)  # from the wrist to the tip of the middle finger, stretched out


@dataclass(slots=True)
class FoundHand:
    left: bool
    joints: Vec  # (21, 3) in the order of the detector
    unsure: float  # typical distance between a joint and its lines of sight
    views: int
    out: Vec  # from where the hand is seen best


def _look(
    rays: Renderer, target: Vec, way: Vec, field: float, size: int = PICTURE
) -> tuple[Camera, np.ndarray, np.ndarray]:
    camera = Camera(target + 3000 * way, target, size, size, mm_per_px=field / size)
    hit = rays.cast(camera)
    return camera, shade_clay(hit, camera), hit.points


def _way(turn: float, rise: float) -> Vec:
    a, b = np.radians(turn), np.radians(rise)
    return np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])


def _palm(found: HandDetection, points: np.ndarray, camera: Camera) -> Vec | None:
    """Where the middle of the hand is in space. None if it can't be a hand because of its size."""
    assert camera.mm_per_px is not None
    size = float(np.linalg.norm(np.ptp(found.points, axis=0))) * camera.mm_per_px
    if not 70 < size < SPAN_MM[1]:
        return None
    x, y = np.clip(found.points[[0, 5, 9, 17]].mean(axis=0).round().astype(int), 0, len(points) - 1)
    p = points[y, x]
    return np.asarray(p, float) if np.isfinite(p).all() else None


def _search(mesh: Mesh, rays: Renderer, progress: Callable[[float], None]) -> list[tuple[bool, Vec, float]]:
    """Places where hands were seen: which hand, where, and how often."""
    lo, hi = mesh.bounds
    middle, tall = (lo + hi) / 2, float(hi[1] - lo[1])
    seen: list[tuple[bool, Vec, float]] = []
    turns = range(0, 360, 30)
    for k, turn in enumerate(turns):
        progress(k / len(turns))
        way = _way(turn, 6)
        side = np.array([np.cos(np.radians(turn)), 0, -np.sin(np.radians(turn))])
        across = (mesh.vertices[::50] - middle) @ side
        half = float(np.abs(across).max())
        for y in np.arange(lo[1] + 0.3 * tall, hi[1], 160.0):
            for x in np.arange(-half + 100, half, 170.0):
                target = np.array([middle[0], y, middle[2]]) + x * side
                camera, picture, points = _look(rays, target, way, FIELD_MM[0] + 30, ROUGH)
                if np.isfinite(points[::8, ::8, 0]).mean() < 0.06:
                    continue
                for found in detect_hands(picture):
                    at = _palm(found, points, camera)
                    if at is not None and found.score > 0.6:
                        seen.append((found.left, at, found.score))
    places: list[tuple[bool, Vec, float]] = []
    for left in (True, False):
        mine = [(p, s) for side_left, p, s in seen if side_left == left]
        if len(mine) < 2:
            continue
        spots = np.array([p for p, _ in mine])
        close = np.linalg.norm(spots[:, None] - spots[None], axis=2) < 90
        best = int(np.argmax(close @ np.array([s for _, s in mine])))
        if close[best].sum() >= 2:
            places.append((left, np.median(spots[close[best]], axis=0), float(close[best].sum())))
    if len(places) == 2 and np.linalg.norm(places[0][1] - places[1][1]) < 60:
        places = [max(places, key=lambda p: p[2])]  # one hand that was taken for both
    return places


def _meet(views: list[tuple[Camera, Vec]]) -> tuple[Vec, Vec, Vec]:
    """Joints where the lines of sight meet best, how far each view is off, and the weights of the views."""
    ways = np.array([c.basis()[2] for c, _ in views], float)
    lines = np.empty((len(views), 21, 3))
    for i, (c, p) in enumerate(views):
        right, down, _ = c.basis()
        assert c.mm_per_px is not None
        shift = (p - PICTURE / 2) * c.mm_per_px
        lines[i] = np.asarray(c.target) + shift[:, :1] * right + shift[:, 1:] * down
    across = np.eye(3) - ways[:, :, None] * ways[:, None, :]
    weight = np.ones((len(views), 21))
    joints = np.zeros((21, 3))
    far = np.zeros((len(views), 21))
    for _ in range(25):
        # A little of the middle depth keeps joints in place that all views see from about the same side.
        normal = np.einsum("vj,vab->jab", weight, across)
        aim = np.einsum("vj,vab,vjb->ja", weight, across, lines)
        joints = np.linalg.solve(normal + 1e-6 * np.eye(3), aim[..., None])[..., 0]
        far = np.linalg.norm(np.einsum("vab,vjb->vja", across, lines - joints), axis=2)
        # A view that has mixed up the fingers is wrong as a whole.
        whole = np.median(far, axis=1, keepdims=True)
        weight = 1 / (1 + (far / MISS_MM) ** 2) / (1 + (whole / MISS_MM) ** 2) ** 2
    return joints, far, weight


Rounds = tuple[tuple[range, tuple[int, ...]], ...]
CLOSER: Rounds = ((range(0, 360, 20), (0, 15)), (range(0, 360, 12), (-30, -10, 5, 20, 40)))
ALL_ROUND: Rounds = (
    (range(0, 360, 30), (-50, -20, 0, 20, 50)),
    (range(0, 360, 15), (-60, -30, -10, 10, 30, 60)),
)


def _joints(rays: Renderer, left: bool, place: Vec, rounds: Rounds, reach: float) -> FoundHand | None:
    """The joints of the hand that is near a place."""
    views: list[tuple[Camera, Vec]] = []
    target = place
    for turns, rises in rounds:
        views = []
        for turn in turns:
            for k, rise in enumerate(rises):
                camera, picture, points = _look(rays, target, _way(turn, rise), FIELD_MM[k % 2])
                for found in detect_hands(picture):
                    at = _palm(found, points, camera)
                    if found.left == left and at is not None and np.linalg.norm(at - place) < reach:
                        views.append((camera, found.points))
        if len(views) < LEAST_VIEWS:
            return None
        joints, _, _ = _meet(views)
        target = (joints.min(axis=0) + joints.max(axis=0)) / 2
    joints, far, weight = _meet(views)
    good = np.median(far, axis=1) < 1.5 * MISS_MM
    length = float(np.linalg.norm(np.diff(joints[[0, 9, 10, 11, 12]], axis=0), axis=1).sum())
    if good.sum() < LEAST_VIEWS or not SPAN_MM[0] < length < SPAN_MM[1]:
        return None
    ways = np.array([c.basis()[2] for c, _ in views], float)
    out = -(weight.mean(axis=1)[:, None] * ways).sum(axis=0)
    return FoundHand(left, joints, float(np.median(far[good])), int(good.sum()), out / np.linalg.norm(out))


def find_hands(
    mesh: Mesh, rays: Renderer, progress: Callable[[float], None] = lambda _p: None
) -> list[FoundHand]:
    """The hands that can be told apart from the rest. One in a pocket is left out."""
    places = _search(mesh, rays, lambda p: progress(0.6 * p))
    hands = []
    for k, (left, place, _) in enumerate(places):
        found = _joints(rays, left, place, CLOSER, 80)
        progress(0.6 + 0.4 * (k + 1) / len(places))
        if found:
            hands.append(found)
    return hands


def joints_of(mesh: Mesh, left: bool) -> FoundHand | None:
    """The joints of a model of nothing but a hand, about life-size, that may be turned any way."""
    lo, hi = mesh.bounds
    return _joints(Renderer(mesh), left, (lo + hi) / 2, ALL_ROUND, 200)
