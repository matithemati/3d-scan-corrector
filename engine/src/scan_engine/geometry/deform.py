"""Small, smooth changes to the shape of a face.

A change only moves points, so a closed surface stays closed. It is also never steeper than `STEEPEST`:
two points can't move towards each other by more than that share of their distance, so they can't meet or
swap places. Only many strong changes on top of each other, or sharpening, could still make triangles
cross. Whoever applies them checks for that.

Axes are those of a clean scan: x to the person's left, y up, z to the front. Regions are placed by the
landmarks of the merged model, before any change, so a change means the same whatever came before it.

The user can also mark a place with the pencil. A change that belongs to such an area is multiplied by its
mask, which is exactly zero outside, so nothing else moves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .mesh import Faces, Mesh, Vec
from .prepare import median_edge

STEEPEST = 0.6
MOST_PER_CHANGE_MM = 4.0
MOST_IN_ALL_MM = 8.0
SMOOTH_MOST_MM = 2.0
MOST_BY_HAND_MM = 15.0  # for everything together, once the user has taken over
MOST_MARKED_MM = 8.0  # for one change of a place that the user has marked
FADE_MOST_MM = 25.0  # how far inside a large marked area a change reaches its full strength
EVEN_SIZE_MM = 4.0  # near the edge of an area that is evened out, only smaller bumps go
MOST_EVEN_POINTS = 150_000
SEAM_REACH_MM = 10.0

Place = Literal[
    "forehead", "brows", "eyes", "nose", "nose_bridge", "nose_tip", "nostrils", "jaw", "chin", "spot", "seam"
]
Region = Literal[Place, "area"]  # "area" is what the user marked
Adjustment = Literal[
    "raise",
    "lower",
    "forward",
    "back",
    "to_persons_left",
    "to_persons_right",
    "apart",
    "together",
    "widen",
    "narrow",
    "lengthen",
    "shorten",
    "fuller",
    "flatter",
    "match_outline",
    "smooth",
    "sharpen",
]
Change = Literal[Adjustment, "even"]  # "even" draws the surface afresh from what is around the area
Side = Literal["both", "left", "right"]
Reach = Literal["tight", "normal", "wide"]

# Landmarks that mark each region, and how far its changes fade out beyond them in x, y and z.
PLACES: dict[str, tuple[list[int], tuple[float, float, float]]] = {
    "forehead": ([10, 151, 9, 109, 338, 67, 297, 69, 299, 108, 337], (30, 22, 45)),
    "brows": ([46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 276, 282, 283, 285, 293, 295, 296, 300, 334, 336],)
    + ((14, 14, 25),),
    "eyes": ([33, 133, 159, 145, 362, 263, 386, 374], (13, 13, 22)),
    "nose": ([1, 2, 4, 5, 6, 19, 48, 64, 98, 115, 168, 195, 197, 278, 294, 327, 344], (16, 14, 26)),
    "nose_bridge": ([168, 6, 197, 195], (16, 12, 24)),
    "nose_tip": ([1, 4, 5, 19], (17, 14, 22)),
    "nostrils": ([48, 64, 98, 115, 278, 294, 327, 344], (11, 12, 18)),
    "jaw": ([58, 172, 136, 150, 288, 397, 365, 379], (24, 24, 40)),
    "chin": ([152, 175, 199, 200, 171, 396], (24, 18, 32)),
}
PAIRED = {"brows", "eyes", "nostrils", "jaw"}
REACH: dict[str, float] = {"tight": 0.75, "normal": 1.0, "wide": 1.4}
MOVES: dict[str, tuple[float, float, float]] = {
    "raise": (0, 1, 0),
    "lower": (0, -1, 0),
    "forward": (0, 0, 1),
    "back": (0, 0, -1),
    "to_persons_left": (1, 0, 0),
    "to_persons_right": (-1, 0, 0),
}
RESIZES = {"widen": (0, 1.0), "narrow": (0, -1.0), "lengthen": (1, 1.0), "shorten": (1, -1.0)}
SURFACE = {"smooth", "sharpen", "even"}  # these work on the surface itself and are not measured in photos


class DeformError(ValueError):
    """This change makes no sense for this region."""


@dataclass(slots=True)
class Frame:
    """The merged model a change belongs to."""

    landmarks: Vec  # (478, 3), nan where unknown
    head: Vec
    seam: Vec  # (N, 3)
    mesh: Mesh | None = None  # needed for changes of a marked area


@dataclass(slots=True)
class Area:
    """What the user marked with the pencil: everything within its radius of each of these places."""

    points: Vec
    radius: Vec | float  # one for each place, or the same for all

    def __post_init__(self) -> None:
        self.radius = np.broadcast_to(np.asarray(self.radius, float), len(self.points))

    def thickness(self) -> float:
        return float(np.median(self.radius))

    def box(self) -> tuple[Vec, Vec]:
        r = np.asarray(self.radius)[:, None]
        return (self.points - r).min(axis=0), (self.points + r).max(axis=0)


@dataclass(slots=True)
class Edit:
    """One change with everything needed to repeat it."""

    region: Region
    change: Change
    side: Side = "both"
    reach: Reach = "normal"
    mm: float = 1.0
    # For match_outline: points on the model and how far each should move. For a spot: its middle.
    points: Vec | None = None
    moves: Vec | None = None
    radius: float = 12.0
    area: Area | None = None  # nothing outside it moves


@dataclass(slots=True)
class Field:
    """Displacement for a change of 1 mm. It is zero outside the box."""

    at: Callable[[Vec], Vec]
    low: Vec
    high: Vec
    steepness: float  # largest relative change of distance per millimetre

    @property
    def most(self) -> float:
        """The largest change in mm that keeps neighbours apart."""
        return STEEPEST / max(self.steepness, 1e-9)

    def displace(self, points: Vec, mm: float) -> Vec:
        moved = points.copy()
        near = ((points > self.low) & (points < self.high)).all(axis=1)
        if near.any():
            moved[near] += mm * self.at(points[near])
        return moved


@dataclass(slots=True)
class Stroke:
    """A change made by hand: a path on the surface and what happens along it."""

    points: Vec  # (N, 3)
    ways: Vec | None  # (N, 3), where each point goes, at most 1 long. None smooths instead.
    radius: float
    amount: float  # mm, or for smoothing the share of the bumps to remove


def _bump(q2: Vec) -> Vec:
    """1 in the middle, falling smoothly to 0 where q² reaches 1."""
    return np.asarray(np.clip(1 - q2, 0, None) ** 3)


@dataclass(slots=True)
class _Part:
    middle: Vec
    half: Vec  # half the size of the box around the landmarks, which moves as a whole
    fade: Vec  # how far beyond it the change dies away
    sign: float  # +1 on the person's left, -1 on the right, 0 in the middle

    def weight(self, p: Vec) -> Vec:
        beyond = np.maximum(np.abs(p - self.middle) - self.half, 0)
        return _bump(((beyond / self.fade) ** 2).sum(axis=1))


class Mask:
    """How strongly each place takes part in a change of a marked area: not at all outside, fully inside,
    and with a smooth transition in between. Places are those of the model before any change."""

    def __init__(self, frame: Frame, area: Area) -> None:
        from scipy.spatial import cKDTree

        if frame.mesh is None:
            raise DeformError("A marked area needs the model")
        self.radius = area.thickness()
        self.low, self.high = area.box()
        radius = np.asarray(area.radius)
        self.pencils = [(float(r), cKDTree(area.points[radius == r])) for r in np.unique(radius)]
        every = frame.mesh.vertices
        room = FADE_MOST_MM
        near = ((every > self.low - room) & (every < self.high + room)).all(axis=1)
        inside = near.copy()
        inside[near] = self._under(every[near]) > 0
        self.inside = np.flatnonzero(inside)
        if not len(self.inside):
            raise DeformError("Nothing of the model is marked")
        outside = every[near & ~inside]
        self.around = cKDTree(outside) if len(outside) else None
        self.points = every[self.inside]
        self.fade = FADE_MOST_MM
        if self.around is not None:
            deepest = float(self.around.query(self.points, workers=-1)[0].max())
            self.fade = float(np.clip(deepest, 1.0, FADE_MOST_MM))

    def _under(self, p: Vec) -> Vec:
        """How far under the pencil each place is: 0 at its edge, 1 in the middle of a stroke."""
        out = np.zeros(len(p))
        for r, tree in self.pencils:
            off = tree.query(p, distance_upper_bound=r, workers=-1)[0]
            out = np.maximum(out, 1 - np.minimum(off / r, 1))
        return out

    def weight(self, p: Vec) -> Vec:
        out = np.zeros(len(p))
        near = np.flatnonzero(((p > self.low) & (p < self.high)).all(axis=1))
        if not len(near):
            return out
        under = self._under(p[near])
        near, share = near[under > 0], under[under > 0] / 0.4
        if self.around is not None and len(near):
            share = np.minimum(share, self.around.query(p[near], workers=-1)[0] / self.fade)
        t = np.clip(share, 0, 1)
        out[near] = t * t * (3 - 2 * t)
        return out

    def outwards(self, frame: Frame) -> Callable[[Vec], Vec]:
        """The direction away from the body, which changes slowly across the area."""
        from scipy.spatial import cKDTree

        assert frame.mesh is not None
        marked = np.zeros(len(frame.mesh.vertices), bool)
        marked[self.inside] = True
        faces = frame.mesh.faces[marked[frame.mesh.faces].any(axis=1)]
        faces = faces[:: max(1, len(faces) // 20_000)]
        corners = frame.mesh.vertices[faces]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        middle = corners.mean(axis=1)
        some = slice(None, None, max(1, len(middle) // 400))
        places = middle[some]
        reach = max(self.radius, 8.0)
        ways = np.empty_like(places)
        for i, (place, own) in enumerate(zip(places, cross[some], strict=True)):
            pull = _bump(((middle - place) ** 2).sum(axis=1) / (2 * reach) ** 2)
            # The other side of a thin part, such as an ear, faces the other way.
            ways[i] = (pull * (cross @ own > 0)) @ cross
        ways /= np.maximum(np.linalg.norm(ways, axis=1, keepdims=True), 1e-12)
        tree, count = cKDTree(places), min(12, len(places))

        def at(p: Vec) -> Vec:
            gap, k = tree.query(p, k=count)
            gap, k = gap.reshape(len(p), count), k.reshape(len(p), count)
            pull = np.exp(-((gap**2 - gap[:, :1] ** 2) / reach**2))
            way = np.einsum("ij,ijk->ik", pull, ways[k])
            return np.asarray(way / np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 0.5))

        return at


def _parts(frame: Frame, edit: Edit) -> list[_Part]:
    if edit.region == "spot":
        if edit.points is None:
            raise DeformError("A spot needs a place")
        return [_Part(edit.points[0], np.zeros(3), np.full(3, edit.radius), 0.0)]
    if edit.region == "area":
        # Its mask says where it ends, so until there it counts as a whole.
        if edit.area is None:
            raise DeformError("Nothing is marked")
        low, high = edit.area.box()
        return [_Part((low + high) / 2, (high - low) / 2, np.ones(3), 0.0)]
    numbers, fade = PLACES[edit.region]
    points = frame.landmarks[numbers]
    points = points[np.isfinite(points[:, 0])]
    middle = frame.head[0]
    groups = [(0.0, points)]
    if edit.region in PAIRED:
        groups = [(1.0, points[points[:, 0] > middle]), (-1.0, points[points[:, 0] <= middle])]
        groups = [g for g in groups if edit.side == "both" or (g[0] > 0) == (edit.side == "left")]
    out = []
    for sign, group in groups:
        if len(group) < 2:
            raise DeformError("This part of the face was not found on the model")
        lo, hi = group.min(axis=0), group.max(axis=0)
        out.append(_Part((lo + hi) / 2, (hi - lo) / 2, np.array(fade) * REACH[edit.reach], sign))
    return out


def field_of(frame: Frame, edit: Edit, mask: Mask | None = None) -> Field:
    """The displacement a change stands for. Not for those of the surface."""
    if edit.area is None:
        return _whole_field(frame, edit, None)
    mask = mask or Mask(frame, edit.area)
    whole = _whole_field(frame, edit, mask)

    def at(p: Vec) -> Vec:
        return np.asarray(whole.at(p) * mask.weight(p)[:, None])

    low, high = np.maximum(whole.low, mask.low), np.minimum(whole.high, mask.high)
    if (low >= high).any():
        raise DeformError("This lies outside the marked area")
    # The box is mostly air, so look at the surface and close to it.
    count = 6000
    places = mask.points[np.linspace(0, len(mask.points) - 1, count).astype(int)]
    return _field(at, low, high, places + 2.0 * (_spread(count) - 0.5))


def _whole_field(frame: Frame, edit: Edit, mask: Mask | None) -> Field:
    if edit.change == "match_outline":
        return _outline_field(edit)
    if edit.region == "seam":
        raise DeformError("The seam can only be smoothed")
    parts = _parts(frame, edit)
    if edit.change in ("apart", "together") and edit.region not in PAIRED:
        raise DeformError("Only parts that come in pairs can move apart or together")

    def one(part: _Part) -> Callable[[Vec], Vec]:
        if edit.change in MOVES or edit.change in ("apart", "together"):
            way = np.array(MOVES.get(edit.change, (part.sign * (1 if edit.change == "apart" else -1), 0, 0)))
            return lambda p: part.weight(p)[:, None] * way
        if edit.change in RESIZES:
            axis, sense = RESIZES[edit.change]

            def stretch(p: Vec) -> Vec:
                u = np.zeros_like(p)
                u[:, axis] = part.weight(p) * (p[:, axis] - part.middle[axis])
                return u

            size = 2 * part.half[axis]
            if size < 1:
                raise DeformError("This part has no size in that direction")
            return lambda p: stretch(p) * (sense / size)
        sense = 1.0 if edit.change == "fuller" else -1.0
        if mask is not None:
            outwards = mask.outwards(frame)
            return lambda p: sense * part.weight(p)[:, None] * outwards(p)

        def swell(p: Vec) -> Vec:
            out = p - frame.head
            return (sense * part.weight(p) / np.maximum(np.linalg.norm(out, axis=1), 20.0))[:, None] * out

        return swell

    each = [one(part) for part in parts]
    low = np.min([p.middle - p.half - p.fade for p in parts], axis=0)
    high = np.max([p.middle + p.half + p.fade for p in parts], axis=0)
    return _field(lambda p: np.sum([f(p) for f in each], axis=0), low, high)


def _outline_field(edit: Edit) -> Field:
    if edit.points is None or edit.moves is None or len(edit.points) < 3:
        raise DeformError("The outline of this region can't be seen in the photo")
    points, reach = edit.points, 28.0 * REACH[edit.reach]
    moves = edit.moves / max(float(np.linalg.norm(edit.moves, axis=1).max()), 1e-9)

    def at(p: Vec) -> Vec:
        q2 = ((p[:, None, :] - points[None]) ** 2).sum(axis=2) / reach**2
        w = _bump(q2)
        total = w.sum(axis=1)
        # The average of the nearby moves, fading out away from the outline.
        return np.asarray((w @ moves) / (total + 0.35 * own)[:, None])

    apart = ((points[:, None] - points[None]) ** 2).sum(axis=2) / reach**2
    own = float(np.median(_bump(apart).sum(axis=1)))
    return _field(at, points.min(axis=0) - reach, points.max(axis=0) + reach)


def _off_path(p: Vec, points: Vec, radius: float) -> Vec:
    """Squared distance from a path. It runs straight from point to point, except across a gap wider than
    the brush, where the hand jumped to another part of the surface."""
    out = np.empty(len(p))
    step = np.diff(points, axis=0)
    linked = np.linalg.norm(step, axis=1) <= radius
    start, step = np.r_[points, points[:-1][linked]], np.r_[np.zeros_like(points), step[linked]]
    length2 = np.maximum((step**2).sum(axis=1), 1e-12)
    for i in range(0, len(p), 10_000):
        away = p[i : i + 10_000, None, :] - start[None]
        along = np.clip((away * step).sum(axis=2) / length2, 0, 1)
        out[i : i + 10_000] = ((away - along[..., None] * step) ** 2).sum(axis=2).min(axis=1)
    return out


def stroke_field(stroke: Stroke) -> Field:
    """Pushes everything near the path. The app's preview does the same, see `retouch.ts`."""
    points, ways, radius = stroke.points, stroke.ways, stroke.radius
    if ways is None or len(ways) != len(points):
        raise DeformError("A stroke needs a direction at each point")

    def at(p: Vec) -> Vec:
        out = np.empty_like(p)
        for i in range(0, len(p), 10_000):
            part = p[i : i + 10_000]
            w = _bump(((part[:, None, :] - points[None]) ** 2).sum(axis=2) / radius**2)
            out[i : i + 10_000] = (w @ ways) / np.maximum(w.sum(axis=1), 1e-12)[:, None]
        # As strong as the nearest part of the path makes it, however often the path passes.
        return out * _bump(_off_path(p, points, radius) / radius**2)[:, None]

    # A long stroke fills little of its box, so look around the path instead.
    count = 6000
    ball = 2 * _spread(2 * count) - 1
    ball = ball[(ball**2).sum(axis=1) < 1]
    places = points[np.arange(len(ball)) % len(points)] + radius * ball
    return _field(at, points.min(axis=0) - radius, points.max(axis=0) + radius, places)


def _field(at: Callable[[Vec], Vec], low: Vec, high: Vec, places: Vec | None = None) -> Field:
    """Measures how steep a displacement is, by its derivative at many places."""
    if places is None:
        places = low + (high - low) * _spread(6000)
    h = 0.25
    slopes = np.stack([(at(places + h * e) - at(places - h * e)) / (2 * h) for e in np.eye(3)], axis=2)
    steep = float(np.linalg.norm(slopes, ord=2, axis=(1, 2)).max())
    return Field(at, low, high, 1.1 * steep)  # the samples may miss the very steepest place


def _spread(count: int) -> Vec:
    """Evenly spread points in a unit cube, the same ones every time."""
    from scipy.stats import qmc

    return np.asarray(qmc.Halton(3, scramble=False).random(count))


def _surface(frame: Frame, edit: Edit, vertices: Vec, faces: Faces, start: Vec) -> Vec:
    """Smooth away bumps, or deepen what is there. `start` is the model before any change."""
    from scipy.spatial import cKDTree

    if edit.area is not None:
        mask = Mask(frame, edit.area).weight(start)
        if edit.change == "even":
            return _evened(vertices, faces, mask, edit.mm)
        if edit.region == "spot":
            mask *= _parts(frame, edit)[0].weight(start)
        size = float(np.clip(edit.area.thickness() / 2, 2.0, 5.0)) if edit.change == "smooth" else 2.0
        most = min(edit.mm, SMOOTH_MOST_MM if edit.change == "smooth" else 1.0)
        return _relax(vertices, faces, mask, size, most, deepen=edit.change == "sharpen")
    if edit.region == "seam":
        gap = cKDTree(frame.seam).query(vertices, distance_upper_bound=SEAM_REACH_MM)[0]
        weight = _bump(np.minimum(gap / SEAM_REACH_MM, 1.0) ** 2)
    else:
        weight = np.max([part.weight(vertices) for part in _parts(frame, edit)], axis=0)
    if edit.change == "smooth":
        return _relax(vertices, faces, weight, 3.0, min(edit.mm, SMOOTH_MOST_MM))
    return _relax(vertices, faces, weight, 2.0, min(edit.mm, 1.0), deepen=True)


def _relax(vertices: Vec, faces: Faces, weight: Vec, size: float, most: float, deepen: bool = False) -> Vec:
    """Moves points towards the average around them, or away from it. `size` in mm is how large the bumps
    are that this reaches, and no point moves by more than `most`."""
    from scipy.sparse import coo_matrix, diags, identity

    near = weight > 0
    for _ in range(2):  # neighbours are needed to smooth the edge, but don't move themselves
        grown = np.zeros(len(vertices), bool)
        grown[faces[near[faces].any(axis=1)]] = True
        near = grown | near
    part = np.flatnonzero(near)
    inner = (np.cumsum(near) - 1)[faces[near[faces].all(axis=1)]]
    if not len(inner):
        return vertices
    points, n = vertices[part], len(part)
    i, j = inner.ravel(), np.roll(inner, -1, axis=1).ravel()
    links = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    links.data[:] = 1.0
    count = np.asarray(links.sum(axis=1)).ravel()
    blend = 0.5 * identity(n) + 0.5 * diags(1 / np.maximum(count, 1)) @ links
    edge = median_edge(Mesh(points, inner.astype(np.int32)))
    blurred = points
    for _ in range(int(np.clip(4 * (size / edge) ** 2, 1, 400))):
        blurred = blend @ blurred
    move = points - blurred if deepen else blurred - points
    length = np.linalg.norm(move, axis=1)
    move *= (weight[part] * np.minimum(1.0, most / np.maximum(length, 1e-9)))[:, None]
    out = vertices.copy()
    out[part] += move
    return out


def _evened(vertices: Vec, faces: Faces, weight: Vec, most: float) -> Vec:
    """Replaces a part of the surface by the smoothest one that continues what is around it, like a skin
    stretched over the gap. No point moves by more than `most`."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    free = weight > 0
    if free.sum() > MOST_EVEN_POINTS:
        raise DeformError("The marked area is too large")
    near = free
    for _ in range(2):  # the surface around it decides how it goes on inside
        grown = np.zeros(len(vertices), bool)
        grown[faces[near[faces].any(axis=1)]] = True
        near = grown | near
    part = np.flatnonzero(near)
    inner = (np.cumsum(near) - 1)[faces[near[faces].all(axis=1)]]
    if not len(inner) or not free.any():
        return vertices
    points, n = vertices[part], len(part)
    i: list[NDArray[np.int64]] = []
    j: list[NDArray[np.int64]] = []
    w: list[Vec] = []
    area = np.zeros(n)
    for c in range(3):
        a, b, o = inner[:, c], inner[:, (c + 1) % 3], inner[:, (c + 2) % 3]
        u, v = points[a] - points[o], points[b] - points[o]
        double = np.linalg.norm(np.cross(u, v), axis=1)
        # Slivers would outweigh everything else.
        cot = np.clip((u * v).sum(axis=1) / np.maximum(double, 1e-9), 0.05, 5.0) / 2
        i += [a.astype(np.int64), b.astype(np.int64)]
        j += [i[-1], i[-2]]
        w += [cot, cot]
        np.add.at(area, a, double / 6)
    links = coo_matrix((np.concatenate(w), (np.concatenate(i), np.concatenate(j))), shape=(n, n)).tocsr()
    bend = diags(np.asarray(links.sum(axis=1)).ravel()) - links
    area = np.maximum(area, 1e-3 * area.mean())
    stiff = (bend @ diags(1 / area) @ bend).tocsr()
    f = np.flatnonzero(free[part])
    fixed = np.flatnonzero(~free[part])
    share = weight[part][f]
    hold = area[f] / EVEN_SIZE_MM**4 * ((1 - share) / np.maximum(share, 1e-3)) ** 2
    left = (stiff[f][:, f] + diags(hold)).tocsc()
    right = hold[:, None] * points[f] - stiff[f][:, fixed] @ points[fixed]
    move = splu(left, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(right) - points[f]
    move *= np.minimum(1.0, most / np.maximum(np.linalg.norm(move, axis=1), 1e-9))[:, None]
    out = vertices.copy()
    out[part[f]] += move
    return out


def most_of(edit: Edit) -> float:
    """The largest amount in mm that makes sense, apart from what the shape itself allows."""
    if edit.change == "even":
        return MOST_BY_HAND_MM
    if edit.change in SURFACE:
        return SMOOTH_MOST_MM
    return MOST_PER_CHANGE_MM if edit.area is None else MOST_MARKED_MM


def apply(frame: Frame, edits: list[Edit], vertices: Vec, faces: Faces) -> Vec:
    """All changes in order. Each is limited to what its field allows."""
    start = vertices
    for edit in edits:
        if edit.change in SURFACE:
            vertices = _surface(frame, edit, vertices, faces, start)
            continue
        field = field_of(frame, edit)
        mm = min(edit.mm, field.most, most_of(edit))
        if edit.area is None:
            vertices = field.displace(vertices, mm)
        else:
            vertices = vertices + (field.displace(start, mm) - start)
    return vertices


def retouch(vertices: Vec, faces: Faces, stroke: Stroke) -> Vec:
    if stroke.ways is not None:
        field = stroke_field(stroke)
        return field.displace(vertices, min(stroke.amount, field.most))
    low, high = stroke.points.min(axis=0) - stroke.radius, stroke.points.max(axis=0) + stroke.radius
    near = np.flatnonzero(((vertices > low) & (vertices < high)).all(axis=1))
    if not len(near):
        return vertices
    off = _off_path(vertices[near], stroke.points, stroke.radius)
    weight = np.zeros(len(vertices))
    weight[near] = min(stroke.amount, 1.0) * _bump(off / stroke.radius**2)
    return _relax(vertices, faces, weight, smoothing_size(stroke.radius), SMOOTH_MOST_MM)


def smoothing_size(radius: float) -> float:
    """A larger brush also removes larger bumps."""
    return float(np.clip(radius / 4, 1.5, 6.0))


def head_part(mesh: Mesh, head: Vec, radius: float = 260.0) -> tuple[Mesh, NDArray[np.int64]]:
    """The head on its own, and which vertices of the model it consists of."""
    keep = (np.linalg.norm(mesh.vertices - head, axis=1) < radius)[mesh.faces].all(axis=1)
    used = np.zeros(len(mesh.vertices), bool)
    used[mesh.faces[keep]] = True
    return mesh.submesh(keep), np.flatnonzero(used)
