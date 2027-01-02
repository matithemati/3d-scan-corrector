"""The shape of a hand, built around the joints that were found in the scan.

The hand is described by how far each point in space is from its skin (negative inside). Fingers are tubes
around a smooth line through their joints; the palm is several thick lines that flow into one another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .mesh import Mesh, Vec

FINGERS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12)} | {
    "ring": (13, 14, 15, 16),
    "little": (17, 18, 19, 20),
}
# Radius at the first joint, between the joints and at them, and at the tip, in mm for an ordinary hand.
RADII = {
    "thumb": (12.0, 11.0, 10.6, 9.4, 10.0, 9.6, 8.0),
    "index": (9.2, 8.9, 8.8, 7.8, 7.6, 7.4, 6.2),
    "middle": (9.5, 9.1, 9.0, 8.0, 7.8, 7.6, 6.4),
    "ring": (9.0, 8.6, 8.5, 7.5, 7.3, 7.1, 6.0),
    "little": (8.0, 7.5, 7.4, 6.6, 6.4, 6.2, 5.2),
}
ORDINARY_MM = 145.0  # from the wrist to the tip of the middle finger, along its joints
FAR = 1e3


@dataclass(slots=True)
class Hand:
    left: bool
    joints: Vec  # (21, 3)
    arm: Vec  # from the wrist towards the elbow
    thick: dict[str, float] = field(default_factory=lambda: dict.fromkeys([*FINGERS, "palm"], 1.0))
    nail: Vec | None = None  # what painted nails multiply the colour of the skin with

    @property
    def size(self) -> float:
        j = self.joints[[0, 9, 10, 11, 12]]
        length = float(np.linalg.norm(np.diff(j, axis=0), axis=1).sum())
        return float(np.clip(length / ORDINARY_MM, 0.6, 1.4))

    @property
    def back(self) -> Vec:
        """Out of the back of the hand."""
        w, index, little = self.joints[[0, 5, 17]]
        n = np.cross(index - w, little - w)
        return np.asarray(_unit(n if self.left else -n))


def _unit(v: Vec) -> Vec:
    return np.asarray(v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9))


def _turn(v: Vec, a: Vec, b: Vec) -> Vec:
    """Turns `v` the way that takes direction `a` to direction `b`."""
    axis = np.cross(a, b)
    c = float(a @ b)
    if c < -0.99:
        return v
    return np.asarray(v + np.cross(axis, v) + np.cross(axis, np.cross(axis, v)) / (1 + c))


@dataclass(slots=True)
class _Tube:
    """A line with a radius and a direction for its upper side at every point."""

    points: Vec
    along: Vec  # mm from the start
    ahead: Vec
    up: Vec
    radius: Vec
    joints: Vec  # where along the line the joints are


def _tube(joints: Vec, radii: Vec, up: Vec) -> _Tube:
    from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(joints, axis=0), axis=1))]
    bones = _unit(np.diff(joints, axis=0))
    slopes = np.vstack([bones[0], _unit(bones[:-1] + bones[1:]), bones[-1]])
    at = np.arange(0, way[-1], 0.25)
    points = CubicHermiteSpline(way, joints, slopes)(at)
    ahead = _unit(np.gradient(points, axis=0))
    ups = np.empty_like(points)
    ups[0] = _unit(up - (up @ ahead[0]) * ahead[0])
    for i in range(1, len(at)):
        u = _turn(ups[i - 1], ahead[i - 1], ahead[i])
        ups[i] = _unit(u - (u @ ahead[i]) * ahead[i])
    middles = (way[:-1] + way[1:]) / 2
    knots = np.sort(np.r_[way, middles])
    # The line stops growing thinner just before its end, so that the tip is round.
    radius = PchipInterpolator(knots, radii)(np.minimum(at, way[-1] - 2.5))
    return _Tube(points, at, ahead, ups, gaussian_filter1d(radius, 10, mode="nearest"), way)


def _bump(x: Vec, middle: float, width: float) -> Vec:
    return np.asarray(np.exp(-(((x - middle) / width) ** 2)))


def _step(x: Vec) -> Vec:
    t = np.clip(x, 0, 1)
    return np.asarray(t * t * (3 - 2 * t))


def _finger(p: Vec, tube: _Tube, size: float, thumb: bool) -> Vec:
    """Distance of points to the skin of a finger, with its joints, creases and nail."""
    from scipy.spatial import cKDTree

    reach = float(tube.radius.max()) + 9
    far, near = cKDTree(tube.points).query(p, distance_upper_bound=reach, workers=-1)
    out = np.full(len(p), FAR)
    here = np.isfinite(far)
    k = near[here]
    v = p[here] - tube.points[k]
    ahead, up = tube.ahead[k], tube.up[k]
    side = np.cross(ahead, up)
    x, y, z = ((v * a).sum(axis=1) for a in (side, up, ahead))
    # Fingers are a little wider than thick, and the last joint flattens towards its tip.
    along = tube.along[k] + z
    _, first, second, end = tube.joints
    last = np.clip((along - second) / (end - second), 0, 1)
    wide, high = 1.05 + 0.05 * last, 0.96 - 0.1 * last
    d = np.sqrt((x / wide) ** 2 + (y / high) ** 2 + z**2)
    turn = np.arctan2(x / wide, y / high)  # 0 on the upper side
    top = np.cos(turn).clip(0) ** 1.5
    under = (-np.cos(turn)).clip(0) ** 1.2
    r = tube.radius[k]
    s = size
    skin = np.zeros(len(k))
    # Folds of skin over the joints, and creases with soft pads between them on the inside.
    for middle, count, deep in ((first, 5 if not thumb else 4, 0.32), (second, 3, 0.24)):
        for i in range(count):
            gap = (i - (count - 1) / 2) * 1.9 * s
            # Folds curve around the joint and wander a little. The middle ones are the deepest.
            bend = (0.7 * (x / r) ** 2 * np.sign(gap) + 0.35 * np.sin(2.3 * i + 0.9 * x / s)) * s
            fades = deep * np.exp(-((gap / (3.4 * s)) ** 2)) * (0.75 + 0.25 * np.sin(1.7 * i + 0.5 * x / s))
            skin -= s * fades * top * _bump(along, middle + gap + bend, 0.7 * s)
        skin += 0.35 * s * top * _bump(along, middle, 4.5 * s)
        skin -= 0.7 * s * under * _bump(along, middle, 1.5 * s)
    pads = [(first + second) / 2, second + 0.55 * (end - second)]
    for middle, high_mm in zip(pads, (0.5, 0.9), strict=True):
        skin += high_mm * s * under * _bump(along, middle, 7.5 * s)
    skin += _nail(along, turn, float(second), float(end), s, thumb)
    out[here] = d - r - skin
    return out


def _rim(along: Vec, turn: Vec, joint: float, end: float, s: float, thumb: bool) -> tuple[Vec, Vec]:
    """How far out on the nail points are, 1 on its edge, and where between its root (-1) and its tip (1)."""
    root = joint + 0.42 * (end - joint)
    free = end + 3.4 * s
    half = np.radians(56 if thumb else 52)
    middle = (root + free) / 2
    a = (along - middle) / ((free - root) / 2)
    b = turn / half
    return np.asarray((np.abs(a) ** 3 + np.abs(b) ** 3) ** (1 / 3)), np.asarray(a)


def _nail(along: Vec, turn: Vec, joint: float, end: float, s: float, thumb: bool) -> Vec:
    """A plate that lies in a fold of skin at its sides and its root, and stands free at the tip."""
    rim, a = _rim(along, turn, joint, end, s, thumb)
    inside = 1 - _step((rim - 0.8) / 0.25)
    rooted = 1 - _step((a - 0.2) / 0.6)  # the fold ends before the free edge
    fold = np.exp(-(((rim - 1.02) / 0.09) ** 2)) * rooted
    wall = np.exp(-(((rim - 1.28) / 0.16) ** 2)) * rooted
    return np.asarray(s * (0.1 * inside - 0.42 * fold + 0.3 * wall))


def _cone(p: Vec, a: Vec, b: Vec, ra: float, rb: float) -> Vec:
    way = b - a
    t = np.clip(((p - a) @ way) / max(float(way @ way), 1e-9), 0, 1)
    return np.asarray(np.linalg.norm(p - a - t[:, None] * way, axis=1) - (ra + (rb - ra) * _step(t)))


def _join(a: Vec, b: Vec, soft: float) -> Vec:
    """Both shapes together, flowing into one another over about `soft` mm."""
    h = np.clip(0.5 + 0.5 * (b - a) / soft, 0, 1)
    return np.asarray(b + (a - b) * h - soft * h * (1 - h))


def tint(p: Vec, hand: Hand) -> Vec:
    """What to multiply the colour of the skin with: nails are lighter, and skin over joints is redder."""
    from scipy.spatial import cKDTree

    out = np.ones((len(p), 3))
    for name, tube in tubes(hand).items():
        far, k = cKDTree(tube.points).query(p, distance_upper_bound=float(tube.radius.max()) + 6, workers=-1)
        here = np.flatnonzero(np.isfinite(far))
        k = k[here]
        v = p[here] - tube.points[k]
        ahead, up = tube.ahead[k], tube.up[k]
        along = tube.along[k] + (v * ahead).sum(axis=1)
        turn = np.arctan2((v * np.cross(ahead, up)).sum(axis=1), (v * up).sum(axis=1))
        _, first, second, end = tube.joints
        s = hand.size
        rim, a = _rim(along, turn, float(second), float(end), s, name == "thumb")
        nail = (1 - _step((rim - 0.88) / 0.14))[:, None]
        tip = _step((a - 0.72) / 0.12)[:, None]
        red = sum(_bump(along, x, 5 * s) for x in (first, second)) * np.cos(turn).clip(0)
        red = np.maximum(red, 0.6 * _step((along - end + 4 * s) / (6 * s)))[:, None]
        skin = 1 + red * (np.array([1.0, 0.86, 0.84]) - 1)
        plate = np.array([1.12, 1.08, 1.1]) + tip * np.array([0.12, 0.25, 0.25])
        if hand.nail is not None:
            plate = np.broadcast_to(hand.nail, plate.shape)
        out[here] = skin + nail * (plate - skin)
    return out


def _palm(p: Vec, hand: Hand) -> Vec:
    j, n, s = hand.joints, hand.back, hand.size * hand.thick["palm"]
    wrist = j[0]
    across = _unit(j[5] - j[17])
    out = np.full(len(p), FAR)
    heads = [j[i] - 1.5 * s * n for i in (5, 9, 13, 17)]
    roots = [wrist + x * s * across - 1.0 * s * n for x in (12, 4, -4, -12)]
    for head, root, thick in zip(heads, roots, (9.6, 9.9, 9.4, 8.6), strict=True):
        out = _join(out, _cone(p, root, head, 14.5 * s, thick * s), 9 * s)
    for head, root in zip(heads, roots, strict=True):  # the flesh of the palm
        a, b = root + 0.35 * (head - root) - 7 * s * n, root + 0.82 * (head - root) - 6 * s * n
        out = _join(out, _cone(p, a, b, 10.5 * s, 9.5 * s), 9 * s)
    # The balls of the thumb and of the little finger.
    ball = _cone(p, j[1] * 0.55 + wrist * 0.45 - 5 * s * n, j[2], 13.5 * s, 11.0 * s * hand.thick["thumb"])
    out = _join(out, ball, 13 * s)
    heel = _cone(p, wrist - 14 * s * across - 5 * s * n, heads[3] - 3 * s * n, 11.5 * s, 9.5 * s)
    out = _join(out, heel, 9 * s)
    # Skin between the thumb and the index finger.
    web = _cone(p, j[1] * 0.4 + j[5] * 0.6 - 3 * s * n, j[1] * 0.6 + j[2] * 0.4 - 2 * s * n, 7 * s, 8 * s)
    out = _join(out, web, 12 * s)
    # Knuckles, and the tendons that run to them.
    above = _step(((p - wrist) @ n + 2) / 8)
    for head, high in zip(heads, (0.6, 0.8, 0.6, 0.5), strict=True):
        flat = p - head - ((p - head) @ n)[:, None] * n
        out -= high * s * np.exp(-((flat**2).sum(axis=1) / (6.5 * s) ** 2)) * above
        way = head - wrist
        t = ((p - wrist) @ way) / (way @ way)
        aside = np.linalg.norm(flat - ((flat @ way) / (way @ way))[:, None] * way, axis=1)
        length = _step((t - 0.3) / 0.35) * (1 - _step((t - 0.8) / 0.25))
        out -= 0.6 * s * np.exp(-((aside / (2.2 * s)) ** 2)) * length * above
    return out


def _forearm(p: Vec, hand: Hand, length: float) -> Vec:
    n, s = hand.back, hand.size * hand.thick["palm"]
    arm = _unit(hand.arm)
    up = _unit(n - (n @ arm) * arm)
    side = np.cross(arm, up)
    v = p - hand.joints[0]
    z = v @ arm
    beyond = np.maximum(np.maximum(-z, z - length), 0)
    x, y = (v @ side) / (25.5 * s), (v @ up + 1.5 * s) / (17.5 * s)
    ring = np.sqrt(x**2 + y**2)
    return np.asarray(np.hypot((ring - 1).clip(0) * 20 * s, beyond) + np.minimum(ring - 1, 0) * 20 * s)


def tubes(hand: Hand) -> dict[str, _Tube]:
    out = {}
    n = hand.back
    for name, numbers in FINGERS.items():
        joints = hand.joints[list(numbers)]
        up = n
        if name == "thumb":  # its nail faces sideways, away from the fingers
            ahead = _unit(joints[-1] - joints[0])
            aside = _unit(hand.joints[1] - hand.joints[5])
            up = _unit(0.6 * n + 0.8 * (aside - (aside @ ahead) * ahead))
        radii = np.array(RADII[name]) * hand.size * hand.thick[name]
        out[name] = _tube(joints, radii, up)
    return out


MOST_MOVE_MM = 14.0  # the scan may correct the depth of a joint by this much


def settle(hand: Hand, rays: Any) -> Hand:
    """Moves the joints to the depth where the back of each finger lies on the scan."""
    from scipy.optimize import lsq_linear

    n = hand.back
    joints = hand.joints.copy()
    for name, tube in tubes(hand).items():
        numbers = list(FINGERS[name])
        far, _, _ = rays.shoot(tube.points + 70 * n, np.broadcast_to(-n, tube.points.shape))
        # How much higher the scan is than the finger. Seen straight from the back.
        above = 70 - far - tube.radius * (0.98 if name != "thumb" else 1.0)
        known = np.isfinite(above) & (np.abs(above) < MOST_MOVE_MM)
        if known.mean() < 0.4:
            continue
        shares = np.stack([np.interp(tube.along, tube.joints, row) for row in np.eye(len(numbers))], axis=1)
        weight = np.ones(int(known.sum()))
        move = np.zeros(len(numbers))
        steady = 6.0 * np.diff(np.eye(len(numbers)), axis=0)  # neighbours move alike
        for _ in range(12):
            a = np.vstack([shares[known] * weight[:, None], steady])
            b = np.r_[above[known] * weight, np.zeros(len(steady))]
            move = lsq_linear(a, b, (-MOST_MOVE_MM, MOST_MOVE_MM)).x
            weight = 1 / np.sqrt(1 + ((above[known] - shares[known] @ move) / 1.5) ** 2)
        joints[numbers] += move[:, None] * n
    return Hand(hand.left, joints, hand.arm, dict(hand.thick), hand.nail)


def distance(p: Vec, hand: Hand, arm_mm: float = 30.0) -> Vec:
    """How far points are outside the skin."""
    s = hand.size
    out = _join(_palm(p, hand), _forearm(p, hand, arm_mm), 22 * s)
    fingers = np.full(len(p), FAR)
    for name, tube in tubes(hand).items():
        one = _finger(p, tube, s, name == "thumb")
        if name == "thumb":
            out = _join(out, one, 5 * s)
        else:
            fingers = _join(fingers, one, 0.8 * s)
    return _join(out, fingers, 5.5 * s)


def solid(hand: Hand, step: float = 0.6, arm_mm: float = 30.0) -> Mesh:
    """The skin as a closed surface."""
    import igl

    ends = np.vstack([hand.joints, hand.joints[0] + (arm_mm + 4) * _unit(hand.arm)])
    lo, hi = ends.min(axis=0) - 34 * hand.size, ends.max(axis=0) + 34 * hand.size
    axes = [np.arange(a, b, step) for a, b in zip(lo, hi, strict=True)]
    shape = [len(a) for a in axes]
    # A coarse look first, so that only the space near the skin is worked out in full.
    wide = 4
    rough = [a[::wide] for a in axes]
    grid = np.stack(np.meshgrid(*rough, indexing="ij"), -1).reshape(-1, 3)
    coarse = distance(grid, hand, arm_mm).reshape([len(a) for a in rough])
    values = np.repeat(np.repeat(np.repeat(coarse, wide, 0), wide, 1), wide, 2)
    values = values[: shape[0], : shape[1], : shape[2]].copy()
    near = np.abs(values) < wide * step * 1.8 + 4
    index = np.stack(np.nonzero(near), 1)
    points = np.stack([axes[k][index[:, k]] for k in range(3)], 1)
    values[near] = distance(points, hand, arm_mm)
    # The library wants x to change fastest.
    order = np.stack(np.meshgrid(*axes, indexing="ij"), -1).transpose(2, 1, 0, 3).reshape(-1, 3)
    v, f, *_ = igl.marching_cubes(values.transpose(2, 1, 0).ravel(), order, *shape, 0.0)
    out = Mesh(np.asarray(v), np.asarray(f, np.int32))
    return out if out.volume() > 0 else Mesh(out.vertices, out.faces[:, ::-1])


class HandError(ValueError):
    """The hands can't be rebuilt. The message is shown to the user."""


BLEND_MM = 16.0  # over this length the new fingers flow into the scanned back of the hand
CUT_MM = -3.0  # the scan ends here, measured along the finger from its first joint
OLD_MM = (6.0, 10.0)  # what is left of a scanned finger lies this close to the new one, at its root and tip
SEAM_MM = 5.0  # this far around the cut the surface is evened out


def fingerness(p: Vec, hand: Hand) -> tuple[Vec, Vec]:
    """How far along the nearest finger points are, in mm from its first joint, and how far off its middle.
    Below zero is the back of the hand."""
    from scipy.spatial import cKDTree

    lines, places = [], []
    for name, tube in tubes(hand).items():
        start, zero = tube.points[0], 0.0
        root = hand.joints[0]
        if name == "thumb":  # its first bone lies in the hand
            zero = float(tube.joints[1]) - 12
        way = np.linspace(0, 1, 160)[:-1, None]
        lines += [root + way * (start - root), tube.points]
        places += [(way[:, 0] - 1) * float(np.linalg.norm(start - root)) - zero, tube.along - zero]
    far, near = cKDTree(np.concatenate(lines)).query(p, workers=-1)
    return np.concatenate(places)[near], far


def fit(
    left: bool, joints: Vec, rays: Any, thick: dict[str, float] | None = None, nail: Vec | None = None
) -> Hand:
    """The hand of the scan. `rays` is a renderer of it. Photos may say how thick its fingers are."""
    hand = Hand(left, joints, _unit(joints[0] - joints[9]), nail=nail)
    hand.thick.update(thick or {})
    return settle(settle(hand, rays), rays)


def _blend(new: Mesh, hand: Hand, rays: Any) -> Mesh:
    """Bends the root of the new fingers onto the scan, and hides what lies further back inside it."""
    import igl
    from scipy.spatial import cKDTree

    along, _ = fingerness(new.vertices, hand)
    normals = np.asarray(igl.per_vertex_normals(new.vertices, new.faces))
    back = along < BLEND_MM
    p, n = new.vertices[back], normals[back]
    reach = 9.0
    far, seen, _ = rays.shoot(p + reach * n, -n)
    gap = reach - far
    known = np.isfinite(gap) & (np.abs(gap) < reach) & ((seen * n).sum(axis=1) > 0.6)
    if known.sum() < 100:
        raise HandError("The hands in the scan don't look like hands, so they can't be rebuilt.")
    # Evened out over the neighbourhood, or single misses would leave spikes.
    some = np.flatnonzero(known)[::5]
    dist, near = cKDTree(p[some]).query(p, k=40, workers=-1)
    weight = np.exp(-((dist / 3.0) ** 2)) + 1e-6
    gap = (gap[some][near] * weight).sum(axis=1) / weight.sum(axis=1)
    share = _step((BLEND_MM - along[back]) / (BLEND_MM - CUT_MM - 2))
    sink = 5.0 * _step((CUT_MM + 1.5 - along[back]) / 14)
    vertices = new.vertices.copy()
    vertices[back] += (share * gap - sink)[:, None] * n
    return Mesh(vertices, new.faces)


def even_skin(mesh: Mesh, step: float = 0.6) -> Mesh:
    """A closed surface around a model that may have gaps, double walls or loose pieces."""
    import igl

    lo, hi = mesh.bounds
    axes = [np.arange(a - 4 * step, b + 5 * step, step) for a, b in zip(lo, hi, strict=True)]
    shape = [len(a) for a in axes]

    def far(points: Vec) -> Vec:
        kind = igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER
        return np.asarray(igl.signed_distance(points, mesh.vertices, mesh.faces, sign_type=kind)[0])

    wide = 6
    rough = [a[::wide] for a in axes]
    grid = np.stack(np.meshgrid(*rough, indexing="ij"), -1).reshape(-1, 3)
    values = far(grid).reshape([len(a) for a in rough])
    for k in range(3):
        values = np.repeat(values, wide, k)
    values = values[: shape[0], : shape[1], : shape[2]].copy()
    near = np.abs(values) < 1.8 * wide * step
    index = np.stack(np.nonzero(near), 1)
    values[near] = far(np.stack([axes[k][index[:, k]] for k in range(3)], 1))
    order = np.stack(np.meshgrid(*axes, indexing="ij"), -1).transpose(2, 1, 0, 3).reshape(-1, 3)
    v, f, *_ = igl.marching_cubes(values.transpose(2, 1, 0).ravel(), order, *shape, 0.0)
    out = Mesh(np.asarray(v), np.asarray(f, np.int32))
    if out.volume() < 0:
        out = Mesh(out.vertices, out.faces[:, ::-1])
    from .floor import drop_islands

    return drop_islands(out)[0]


BONES = [(0, 5), (0, 9), (0, 13), (0, 17), (0, 1)] + [
    (a, b) for n in FINGERS.values() for a, b in zip(n, n[1:], strict=False)
]


def pose(mesh: Mesh, shown: Hand, wanted: Hand) -> Mesh:
    """Bends a model of a hand from its own pose into another one, bone by bone."""

    def frames(hand: Hand) -> tuple[Vec, Vec]:
        """Axes (as rows) and lengths of the bones."""
        n = hand.back
        ups = {name: tube.up for name, tube in tubes(hand).items()}
        axes, sizes = [], []
        for a, b in BONES:
            way = hand.joints[b] - hand.joints[a]
            up = n
            for name, numbers in FINGERS.items():
                if a in numbers and b in numbers:
                    row = ups[name]
                    up = row[int((numbers.index(a) + 0.5) / 3 * len(row))]
            ahead = _unit(way)
            up = _unit(up - (up @ ahead) * ahead)
            axes.append(np.stack([ahead, up, np.cross(ahead, up)]))
            sizes.append(float(np.linalg.norm(way)))
        return np.array(axes), np.array(sizes)

    (ours, long), (theirs, short) = frames(wanted), frames(shown)
    thick = wanted.size / shown.size
    p = mesh.vertices
    total, moved = np.zeros(len(p)), np.zeros_like(p)
    gaps = []
    for (a, b), size in zip(BONES, short, strict=True):
        way = shown.joints[b] - shown.joints[a]
        t = np.clip((p - shown.joints[a]) @ way / size**2, 0, 1)
        gaps.append(np.linalg.norm(p - shown.joints[a] - t[:, None] * way, axis=1))
    least = np.min(gaps, axis=0)
    for k, (a, _) in enumerate(BONES):
        weight = np.exp(-(((gaps[k] - least) / (4.0 * shown.size)) ** 2))
        # Along the bone it is stretched to the new length, across it only grows with the hand.
        own = (p - shown.joints[a]) @ theirs[k].T * [long[k] / short[k], thick, thick]
        moved += weight[:, None] * (own @ ours[k] + wanted.joints[a])
        total += weight
    return Mesh(moved / total[:, None], mesh.faces)


def put_on(
    mesh: Mesh, hands: list[Hand], rays: Any, models: dict[bool, Mesh] | None = None
) -> tuple[Mesh, list[Mesh]]:
    """Replaces the scanned fingers. The back of each hand and everything around it stays as it is.

    `models` are shapes to use in place of the ones made here, for the left (True) and right (False) hand.
    Also returns the new hands by themselves.
    """
    import manifold3d

    from .floor import drop_islands
    from .holes import fill_holes
    from .repair import relax_crossings

    made = []
    for hand in hands:
        new = _blend((models or {}).get(hand.left) or solid(hand), hand, rays)
        near = np.linalg.norm(mesh.vertices - hand.joints.mean(axis=0), axis=1) < 200 * hand.size
        ids = np.flatnonzero(near)
        p = mesh.vertices[ids]
        along, _ = fingerness(p, hand)
        off = np.abs(distance(p, hand))
        old = np.zeros(len(mesh.vertices), bool)
        old[ids[(along > CUT_MM) & (off < np.interp(along, (0, 25), OLD_MM))]] = True
        rest = drop_islands(mesh.submesh(~old[mesh.faces].any(axis=1)))[0]
        mesh, _ = fill_holes(rest)
        made.append(new)
    whole = _solid(mesh)
    for new in made:
        whole = whole + _solid(new)
    if whole.status() != manifold3d.Error.NoError or whole.is_empty():
        raise HandError("The new hands could not be joined with the model.")
    result = whole.simplify(0.002).to_mesh64()
    joined = Mesh(np.asarray(result.vert_properties)[:, :3], np.asarray(result.tri_verts).astype(np.int32))
    joined = drop_islands(joined)[0]
    for hand in hands:
        joined = _even_out(joined, hand)
    return relax_crossings(joined, np.concatenate([m.vertices[::6] for m in made])), made


FOREARM_MM = 260.0
CREASE = 0.05  # per mm; where a sleeve begins, the surface is hollower than on the back of a hand


def bare_skin(mesh: Mesh, hand: Hand, made: Mesh) -> NDArray[np.int64]:
    """Vertices of the whole model that belong to a hand, from the finger tips to the wrist or the sleeve."""
    from scipy.spatial import cKDTree

    from .align import vertex_normals

    close = np.linalg.norm(mesh.vertices - hand.joints.mean(axis=0), axis=1) < 170 * hand.size
    faces = mesh.faces[close[mesh.faces].all(axis=1)]
    ids, local = np.unique(faces, return_inverse=True)
    part = Mesh(mesh.vertices[ids], local.reshape(-1, 3).astype(np.int32))
    p, n = part.vertices, vertex_normals(part)
    along, far = fingerness(p, hand)
    # Next to a finger tip lies what it touches, but that faces another way.
    near, one = cKDTree(made.vertices).query(p, distance_upper_bound=2.5, workers=-1)
    same = np.isfinite(near)
    same[same] = (vertex_normals(made)[one[same]] * n[same]).sum(axis=1) > 0.4
    fingers = (along > CUT_MM - 2) & same
    back = (np.abs(distance(p, hand)) < 7) & (along <= BLEND_MM) & (far < 32 * hand.size)
    asked = np.flatnonzero(back)
    _, one = cKDTree(made.vertices).query(p[asked], k=16, workers=-1)
    back[asked] = (vertex_normals(made)[one].mean(axis=1) * n[asked]).sum(axis=1) > 0
    high = (p - hand.joints[0]) @ hand.arm
    back &= high < 10
    back &= high < _hem(p, n, hand, np.flatnonzero(back & (along < -15)))
    return ids[fingers | back]


def forearm(mesh: Mesh, hand: Hand, rays: Any) -> tuple[NDArray[np.int64], Vec]:
    """Vertices around the lower arm, bare or in a sleeve, and how far above the wrist they are."""
    from scipy.spatial import cKDTree

    from .align import vertex_normals

    # A sleeve can reach over the back of the hand.
    along = np.arange(-50 * hand.size, FOREARM_MM * hand.size, 2.0)
    up = _unit(hand.back - (hand.back @ hand.arm) * hand.arm)
    turn = np.radians(np.arange(0, 360, 3))[:, None]
    out = np.cos(turn) * up + np.sin(turn) * np.cross(hand.arm, up)
    starts = np.repeat(hand.joints[0] + along[:, None] * hand.arm, len(out), axis=0)
    ways = np.tile(out, (len(along), 1))
    # Seen from inside the arm, the first surface is its own, and not the body next to it.
    far, seen, _ = rays.shoot(starts, ways)
    good = (far < 80 * hand.size) & ((seen * ways).sum(axis=1) > 0)
    good &= (np.repeat(along, len(out)) > 0) | (ways @ up > 0.2)
    if not good.any():
        return np.empty(0, np.int64), np.empty(0)
    at, ways = starts[good] + far[good, None] * ways[good], ways[good]
    shell = [at]
    # Where a sleeve begins there may be a gap between it and the skin, with the sleeve further out.
    enter, _, _ = rays.shoot(at + 0.05 * ways, ways)
    more = np.flatnonzero(enter < 15)
    inside = at[more] + (enter[more, None] + 0.1) * ways[more]
    leave, _, _ = rays.shoot(inside, ways[more])
    thin = leave < 15
    shell.append(inside[thin] + leave[thin, None] * ways[more][thin])
    near = np.linalg.norm(mesh.vertices - hand.joints[0], axis=1) < (FOREARM_MM + 90) * hand.size
    ids = np.flatnonzero(near)
    gap, _ = cKDTree(np.concatenate(shell)).query(mesh.vertices[ids], distance_upper_bound=5.0, workers=-1)
    ids = ids[np.isfinite(gap)]
    away = mesh.vertices[ids] - hand.joints[0]
    high = away @ hand.arm
    away -= high[:, None] * hand.arm
    facing = (vertex_normals(mesh)[ids] * away).sum(axis=1) > 0.35 * np.linalg.norm(away, axis=1)
    return ids[facing], np.asarray(high[facing])


def _hem(p: Vec, n: Vec, hand: Hand, asked: NDArray[np.int64]) -> Vec:
    """How far up the arm, seen from the wrist, a sleeve begins at each point. Endless without one."""
    from scipy.spatial import cKDTree

    none = np.full(len(p), np.inf)
    if len(asked) < 200:
        return none
    # How hollow the surface is, over a few millimetres.
    _, around = cKDTree(p).query(p[asked], k=60, distance_upper_bound=4.0, workers=-1)
    there = around < len(p)
    way = np.where(there[..., None], p[np.minimum(around, len(p) - 1)] - p[asked, None], 0)
    rise = np.einsum("ijk,ik->i", way, n[asked]) / np.maximum((way**2).sum(axis=(1, 2)), 1e-9)
    crease = p[asked[rise > CREASE]] - hand.joints[0]
    if len(crease) < 60:
        return none
    # A hem runs around the arm in one plane, more or less straight across.
    up = _unit(hand.back - (hand.back @ hand.arm) * hand.arm)
    side = np.cross(hand.arm, up)

    def terms(q: Vec) -> Vec:
        return np.stack([np.ones(len(q)), q @ side, q @ up], axis=1)

    x, y = terms(crease), crease @ hand.arm
    rng = np.random.default_rng(0)
    best, most = np.zeros(3), 0
    for _ in range(400):
        pick = rng.choice(len(x), 3, replace=False)
        if abs(np.linalg.det(x[pick])) < 50:
            continue
        plane = np.linalg.solve(x[pick], y[pick])
        count = int((np.abs(x @ plane - y) < 2.5).sum())
        if count > most and np.hypot(plane[1], plane[2]) < 1.2:
            best, most = plane, count
    good = np.abs(x @ best - y) < 2.5
    if most < 0.3 * len(x) or np.ptp(x[good, 1]) < 25 * hand.size:
        return none
    plane = np.linalg.lstsq(x[good], y[good], rcond=None)[0]
    return np.asarray(terms(p - hand.joints[0]) @ plane)


def _even_out(mesh: Mesh, hand: Hand) -> Mesh:
    """Takes the edge off the line where the new fingers come out of the scan."""
    from .merge import _relax

    ids = np.flatnonzero(np.linalg.norm(mesh.vertices - hand.joints.mean(axis=0), axis=1) < 150 * hand.size)
    along, far = fingerness(mesh.vertices[ids], hand)
    strength = _step(1.6 * (1 - np.abs(along - CUT_MM) / SEAM_MM)) * (far < 24 * hand.size)
    return _relax(mesh, ids[strength > 0], strength[strength > 0], 25)


def _solid(mesh: Mesh) -> Any:
    import manifold3d

    out = manifold3d.Manifold(manifold3d.Mesh64(mesh.vertices, mesh.faces.astype(np.uint64)))
    if out.status() != manifold3d.Error.NoError:
        raise HandError("The new hands could not be joined with the model.")
    return out
