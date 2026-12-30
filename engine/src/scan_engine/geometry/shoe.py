"""The shape of a shoe, and where the shoes of a scan are.

A shoe has its own space: `along` runs from the heel (0) to the toe (1), and `around` from the ground on the
outer side (0) over the top to the ground on the inner side (1). All shapes are described for a left shoe; a
right one is its mirror image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .cut import chain
from .floor import drop_islands
from .mesh import Mesh, Vec
from .repair import relax_crossings

if TYPE_CHECKING:
    import manifold3d

# An ordinary shoe, as shares of its length: outline on the outer and the inner side, and height at the top.
STATIONS = np.array([0, 0.02, 0.06, 0.13, 0.25, 0.4, 0.55, 0.68, 0.77, 0.86, 0.93, 0.975, 0.995, 1.0])
OUTER = np.array([0, 0.055, 0.092, 0.118, 0.128, 0.134, 0.155, 0.176, 0.178, 0.156, 0.117, 0.072, 0.034, 0])
INNER = np.array([0, 0.055, 0.092, 0.118, 0.126, 0.120, 0.138, 0.172, 0.180, 0.164, 0.126, 0.078, 0.036, 0])
HIGH = np.array([0.27, 0.29, 0.31, 0.33, 0.35, 0.34, 0.30, 0.255, 0.225, 0.195, 0.17, 0.145, 0.125, 0.115])
SOLE = np.array([1.25, 1.25, 1.25, 1.22, 1.18, 1.1, 1.03, 1, 0.98, 0.95, 0.9, 0.85, 0.8, 0.8])
SOLE_MM, SPRING_MM = 24.0, 9.0
SOLE_SHARE = 0.16  # of the way around that each wall of the sole takes up


@dataclass(slots=True)
class Shoe:
    """The shape of one shoe in its own space, in mm."""

    length: float
    outer: Vec  # half widths and height at each of STATIONS
    inner: Vec
    high: Vec
    sole: Vec  # top of the sole at each station
    spring: float = SPRING_MM
    tuck: float = 0.0  # the heel, hidden by trousers, is this much further forward

    def surface(self, along: Vec, around: Vec) -> Vec:
        """Points on the shoe: x to the outside, y up, z to the toe, with the origin below the heel."""
        out, inn = _curve(self.outer, along), _curve(self.inner, along)
        lift = self.spring * np.clip((along - 0.72) / 0.28, 0, 1) ** 2
        sole = lift + _curve(self.sole, along, ends=False)
        high = np.maximum(_curve(self.high, along, ends=False), sole + 2)
        side = np.where(around < 0.5, 1.0, -1.0)
        wide = np.where(around < 0.5, out, inn)
        up = np.minimum(around, 1 - around)
        wall = np.clip(up / SOLE_SHARE, 0, 1)
        # The wall of the sole bulges a little, and the upper starts just inside of it.
        x = wide * (0.95 + 0.05 * np.sin(np.pi * np.clip(1.15 * wall, 0, 1)))
        y = lift + wall * (sole - lift)
        t = np.clip((up - SOLE_SHARE) / (0.5 - SOLE_SHARE), 0, 1)
        angle = 0.5 * np.pi * t
        above = up > SOLE_SHARE
        x = np.where(above, (0.95 * wide - np.minimum(1.5, 0.2 * wide)) * np.cos(angle) ** 0.75, x)
        y = np.where(above, sole + (high - sole) * np.sin(angle) ** 0.85, y)
        z = along * self.length + self.tuck * np.clip(1 - along / 0.55, 0, 1)
        return np.stack([side * x, y, z], axis=-1)

    def outline(self, along: Vec) -> tuple[Vec, Vec]:
        return _curve(self.outer, along), _curve(self.inner, along)


def _curve(values: Vec, along: Vec, ends: bool = True) -> Vec:
    """Smooth between the stations. Towards the ends a shoe is round, so its width falls like a circle's."""
    from scipy.interpolate import PchipInterpolator

    if not ends:
        return np.asarray(PchipInterpolator(STATIONS, values)(along))
    squared = PchipInterpolator(STATIONS, values**2)(along)
    return np.asarray(np.sqrt(np.maximum(squared, 0)))


def ordinary(length: float, width: float) -> Shoe:
    wide = width / (OUTER + INNER).max()
    return Shoe(length, wide * OUTER, wide * INNER, length * HIGH, SOLE_MM * SOLE)


@dataclass(slots=True)
class Stand:
    """Where a shoe stands: its heel, and the way it points, turned from the front to the person's left."""

    x: float
    z: float
    yaw: float
    left: bool
    y: float = 0.0

    @property
    def axes(self) -> Vec:
        """Rows are the shoe's own axes in the world."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        side = 1.0 if self.left else -1.0
        return np.array([[side * c, 0, -side * s], [0, 1, 0], [s, 0, c]])

    def place(self, points: Vec) -> Vec:
        return points @ self.axes + [self.x, self.y, self.z]

    def back(self, points: Vec) -> Vec:
        return (points - [self.x, self.y, self.z]) @ self.axes.T


def slice_loops(mesh: Mesh, height: float) -> list[Vec]:
    """Closed outlines (x, z) of a mesh at one height, the longest first."""
    above = mesh.vertices[:, 1] > height
    crossed = mesh.faces[above[mesh.faces].any(axis=1) & ~above[mesh.faces].all(axis=1)].astype(np.int64)
    if not len(crossed):
        return []
    n = len(mesh.vertices)
    pairs = []
    for k in range(3):
        a, b = crossed[:, k], crossed[:, (k + 1) % 3]
        cut = above[a] != above[b]
        pairs.append(np.where(cut, np.minimum(a, b) * n + np.maximum(a, b), -1))
    keys = np.stack(pairs, axis=1)
    ends = np.sort(keys, axis=1)[:, 1:]
    # Each triangle carries on from the edge where the surface rises to the one where it falls.
    rises = np.stack([~above[crossed[:, k]] & above[crossed[:, (k + 1) % 3]] for k in range(3)], axis=1)
    first = keys[np.arange(len(keys)), np.argmax(rises, axis=1)]
    second = np.where(ends[:, 0] == first, ends[:, 1], ends[:, 0])
    known, place = np.unique(np.r_[first, second], return_inverse=True)
    a, b = known // n, known % n
    share = (height - mesh.vertices[a, 1]) / (mesh.vertices[b, 1] - mesh.vertices[a, 1])
    points = mesh.vertices[a] + share[:, None] * (mesh.vertices[b] - mesh.vertices[a])
    loops = chain(place.reshape(2, -1).T)
    out = [points[loop][:, [0, 2]] for loop in loops]
    return sorted(out, key=lambda p: -np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


class ShoeError(ValueError):
    """The shoes can't be found or rebuilt. The message is shown to the user."""


SLICE_MM = 18.0  # height at which the outline is read: above the rounding at the ground, still on the sole
VISIBLE = 0.6  # the scan is trusted from here to the toe; further back trousers may hide the shoe


def find_shoes(mesh: Mesh) -> tuple[Shoe, list[Stand]]:
    """The shoe that both feet of a standing person wear, and where the left and the right one stand.

    `mesh` stands on y = 0 and faces +z. Only the front of each shoe has to be visible.
    """
    height = float(mesh.vertices[:, 1].max())
    loops = [p for p in slice_loops(mesh, SLICE_MM) if min(np.ptp(p, axis=0)) > 0.03 * height]
    if len(loops) != 2:
        raise ShoeError("The two shoes can't be told apart in the scan, so they can't be rebuilt.")
    loops.sort(key=lambda p: -p[:, 0].mean())  # the person's left is +x
    fits = [_place(loop, left) for loop, left in zip(loops, (True, False), strict=True)]
    # Both shoes are of the same size, and each foot hides something else.
    length = float(np.mean([f[3] for f in fits]))
    width = float(np.mean([f[4] for f in fits]))
    shoe = ordinary(length, width)
    stands = []
    for f, left in zip(fits, (True, False), strict=True):
        reach = f[3] - length  # the toe is what was seen, so it stays where it is
        stands.append(Stand(f[0] + reach * np.sin(f[2]), f[1] + reach * np.cos(f[2]), f[2], left))
    shoe.high = _heights(mesh, shoe, stands)
    shoe.tuck = _tuck(loops, shoe, stands)
    return shoe, stands


def _even(loop: Vec, step: float) -> Vec:
    closed = np.vstack([loop, loop[:1]])
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    at = np.arange(0, way[-1], step)
    return np.stack([np.interp(at, way, closed[:, k]) for k in range(2)], axis=1)


def _place(loop: Vec, left: bool) -> Vec:
    """Heel (x, z), direction, length and width that make the front of an ordinary shoe fit an outline."""
    from scipy.optimize import least_squares
    from scipy.spatial import cKDTree

    edge = _even(loop, 1.0)
    tree = cKDTree(edge)
    along = np.linspace(VISIBLE, 1, 40)

    def miss(p: Vec) -> Vec:
        shoe, stand = ordinary(p[3], p[4]), Stand(p[0], p[1], p[2], left)
        out, inn = shoe.outline(along)
        flat = np.zeros(len(along))
        sides = [np.column_stack([x, flat, along * p[3]]) for x in (out, -inn)]
        far = tree.query(stand.place(np.concatenate(sides))[:, [0, 2]])[0]
        # Nothing of the scan lies ahead of the toe.
        ahead = stand.back(np.column_stack([edge[:, 0], 0 * edge[:, 0], edge[:, 1]]))[:, 2].max() - p[3]
        size = [(p[3] - 2.72 * p[4]) / 2, (p[4] - 95) / 8]
        return np.r_[soften(far, 3.0), 2 * ahead, size]

    best = None
    for yaw in np.radians([-45, -30, -15, 0, 15, 30, 45]):
        way = np.array([np.sin(yaw), np.cos(yaw)])
        reach = edge @ way
        heel = edge[reach > reach.max() - 25].mean(axis=0) - 250 * way
        start = [*heel, yaw, 260, 95]
        found = least_squares(miss, start, x_scale=[10, 10, 0.1, 10, 5], diff_step=1e-3)
        if best is None or found.cost < best.cost:
            best = found
    assert best is not None
    x, z, yaw, length, width = best.x
    if not (150 < length < 380 and 50 < width < 150) or np.median(miss(best.x)[:-3]) > 5:
        raise ShoeError("The shoes in the scan don't look like shoes, so they can't be rebuilt.")
    return np.asarray(best.x)


def soften(miss: Vec, scale: float) -> Vec:
    """Like the miss itself while it is small, and growing slowly beyond."""
    return np.asarray(scale * np.sign(miss) * np.sqrt(2 * (np.sqrt(1 + (miss / scale) ** 2) - 1)))


def _heights(mesh: Mesh, shoe: Shoe, stands: list[Stand]) -> Vec:
    """The top of the shoe as scanned. Where a trouser leg covers it, it goes on as in an ordinary shoe."""
    seen = []
    for stand in stands:
        p = stand.back(mesh.vertices[mesh.vertices[:, 1] < 150])
        near = (np.abs(p[:, 0]) < 0.12 * shoe.length) & (p[:, 1] > SLICE_MM)
        along = p[:, 2] / shoe.length
        tops = np.full(len(STATIONS), np.nan)
        for i in np.flatnonzero((STATIONS > 0.7) & (STATIONS < 0.98)):
            here = near & (np.abs(along - STATIONS[i]) < 0.012)
            if here.any():
                tops[i] = p[here, 1].max()
        seen.append(tops / shoe.high)
    ratio = np.fmin(seen[0], seen[1])  # a fold of cloth only ever makes it higher
    known = np.isfinite(ratio) & (ratio > 0.7) & (ratio < 1.35)
    if not known.any():
        return shoe.high
    return np.asarray(shoe.high * np.interp(STATIONS, STATIONS[known], ratio[known]))


def _tuck(loops: list[Vec], shoe: Shoe, stands: list[Stand]) -> float:
    """How far a heel would stick out of the back of the scan."""
    out = 0.0
    for loop, stand in zip(loops, stands, strict=True):
        edge = stand.back(np.column_stack([loop[:, 0], 0 * loop[:, 0], loop[:, 1]]))
        behind = edge[(np.abs(edge[:, 0]) < 0.08 * shoe.length) & (edge[:, 2] < 0.5 * shoe.length)]
        if len(behind):
            out = max(out, float(behind[:, 2].min()) + 4)
    return float(np.clip(out, 0, 0.2 * shoe.length))


@dataclass(slots=True)
class Skin:
    """A grid over the surface of a shoe, with rows from heel to toe and columns around it."""

    along: Vec
    around: Vec
    points: Vec  # (rows, columns, 3)
    normals: Vec


def skin(shoe: Shoe, step: float) -> Skin:
    """Evenly spaced points on the surface."""
    fine = np.linspace(0, 1, 4000)
    out, _ = shoe.outline(fine)
    way = np.r_[0, np.cumsum(np.hypot(np.diff(out), np.diff(fine) * shoe.length))]
    along = np.interp(np.linspace(0, way[-1], int(way[-1] / step)), way, fine)
    fine = np.linspace(0, 1, 4000)
    ring = shoe.surface(np.full(4000, 0.8), fine)
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ring, axis=0), axis=1))]
    around = np.interp(np.linspace(0, way[-1], int(way[-1] / step)), way, fine)
    around = (around + 1 - around[::-1]) / 2  # both sides alike, so that the ends can be closed
    points = shoe.surface(*np.meshgrid(along, around, indexing="ij"))
    # A real edge is rounded, and a surface that folds sharply would run through itself.
    from scipy.ndimage import gaussian_filter1d

    side = np.minimum(around, 1 - around)
    edge = np.exp(-(((side - SOLE_SHARE) / 0.03) ** 2))[:, None]
    points += edge * (gaussian_filter1d(points, 1.2 / step, axis=1, mode="nearest") - points)
    # The very ends would be a line without width.
    points[..., 0] += 0.4 * np.where(around < 0.5, 1, -1) * np.exp(-np.abs(points[..., 0]))
    a, b = np.gradient(points, axis=0), np.gradient(points, axis=1)
    normals = np.cross(b, a)
    normals /= np.maximum(np.linalg.norm(normals, axis=2, keepdims=True), 1e-9)
    return Skin(along, around, points, normals)


def closed(points: Vec, stand: Stand) -> Mesh:
    """A solid from a grid over its surface."""
    rows, columns, _ = points.shape
    number = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = number[:-1, :-1], number[1:, :-1], number[1:, 1:], number[:-1, 1:]
    faces: list[Any] = [np.stack([a, c, b], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)]
    first, last = number[:, 0], number[:, -1]  # the bottom
    faces += [
        np.stack([first[:-1], first[1:], last[1:]], -1),
        np.stack([first[:-1], last[1:], last[:-1]], -1),
    ]
    half = columns // 2
    for row, turn in ((number[0], 1), (number[-1], -1)):  # heel and toe
        p, q = row[:half], row[::-1][:half]
        end = [np.stack([p[:-1], q[:-1], q[1:]], -1), np.stack([p[:-1], q[1:], p[1:]], -1)]
        if columns % 2:
            end.append(np.array([[p[-1], q[-1], row[half]]]))
        faces += [e[:, ::turn] for e in end]
    out = Mesh(stand.place(points.reshape(-1, 3)), np.concatenate(faces).astype(np.int32))
    return out if out.volume() > 0 else Mesh(out.vertices, out.faces[:, ::-1])


CLEAR_MM = 14.0  # what is left of the old shoe is removed this far around the new one
CLOTH_MM = 5.0  # what lies this far above the new shoe is trousers
MOST_SHOWN = 0.86  # trousers never cover the toe itself
GROUND_MM = 10.0  # below this height the scan is mostly floor


def put_on(mesh: Mesh, grid: Skin, points: Vec, stands: list[Stand]) -> Mesh:
    """Replaces what the scan shows of the shoes. Trouser legs stay, and the new shoes go on inside them."""
    import manifold3d
    from scipy.ndimage import gaussian_filter

    whole = _tidy_ground(_solid(mesh))
    # Under the trousers the shoe ends a little above the ground: two soles in one plane can't be told apart.
    points = points.copy()
    hidden = 2 * np.clip((0.5 - grid.along) / 0.1, 0, 1)[:, None]
    points[..., 1] += hidden * np.clip(1 - points[..., 1] / 10, 0, 1)
    # The space for the shoe has no edges, or growing it would make it run through itself.
    plain, way = grid.points.copy(), grid.normals.copy()
    for k in range(3):
        plain[..., k] = gaussian_filter(plain[..., k], 5, mode="nearest")
        way[..., k] = gaussian_filter(way[..., k], 5, mode="nearest")
    way /= np.maximum(np.linalg.norm(way, axis=2, keepdims=True), 1e-9)
    for stand in stands:
        hem = _hem(mesh, grid, stand)
        # In front of the hem all of the old shoe goes. Behind it the new one has to be a little larger
        # than the space made for it, so that nothing hollow is left.
        ahead = np.clip((grid.along[:, None] - hem) * float(np.ptp(grid.points[..., 2])) / 4, -1, 1)
        room = np.where(ahead > 0, CLEAR_MM * ahead, 3 * ahead) - 1.5
        out = plain + room[..., None] * way
        toe = np.clip((grid.along[:, None] - 0.9) / 0.1, 0, 1)
        out[..., 2] += 2 * CLEAR_MM * toe  # an old toe can be longer
        out[..., 1] -= 8 * np.clip(ahead, 0, 1) * np.clip(1 - out[..., 1] / 12, 0, 1)
        whole = whole - _solid(closed(out, stand)) + _solid(closed(points, stand))
    if whole.status() != manifold3d.Error.NoError or whole.is_empty():
        raise ShoeError("The new shoes could not be joined with the model.")
    result = whole.simplify(0.002).to_mesh64()  # joining leaves slivers thinner than that
    joined = Mesh(np.asarray(result.vert_properties)[:, :3], np.asarray(result.tri_verts).astype(np.int32))
    joined = drop_islands(joined)[0]
    # Where trousers and shoe meet, slivers can be left that seem to run through one another.
    return relax_crossings(joined, np.concatenate([t.place(points[::4, ::4].reshape(-1, 3)) for t in stands]))


def _solid(mesh: Mesh) -> manifold3d.Manifold:
    import manifold3d

    solid = manifold3d.Manifold(manifold3d.Mesh64(mesh.vertices, mesh.faces.astype(np.uint64)))
    if solid.status() != manifold3d.Error.NoError:
        raise ShoeError("The new shoes could not be joined with the model.")
    return solid


def _tidy_ground(whole: manifold3d.Manifold) -> manifold3d.Manifold:
    """Trouser legs that touch the floor get straight edges in place of slivers of floor."""
    import manifold3d

    section = whole.trim_by_plane((0, 1, 0), GROUND_MM)
    # Slices are taken along z, so the model lies on its back for a moment.
    flat = whole.rotate((90, 0, 0)).slice(GROUND_MM)
    foot = manifold3d.Manifold.extrude(flat, GROUND_MM + 0.01).rotate((-90, 0, 0))
    return section + foot


def _hem(mesh: Mesh, grid: Skin, stand: Stand) -> Vec:
    """How far along the shoe the trousers begin, for each column of the grid."""
    from scipy.ndimage import gaussian_filter1d, median_filter

    from ..vision.render import Renderer

    near = (mesh.vertices[:, 1] < 200)[mesh.faces].any(axis=1)
    rays = Renderer(mesh.submesh(near))
    rows = np.flatnonzero(grid.along > 0.3)[::3]
    start = stand.place(grid.points[rows].reshape(-1, 3))
    way = stand.place(grid.normals[rows].reshape(-1, 3)) - stand.place(np.zeros((1, 3)))
    # From outside, because trousers can lie over the shoe in several folds.
    reach = 45.0
    far, _, _ = rays.shoot(start + reach * way, -way)
    above = (reach - np.where(np.isfinite(far), far, reach)).reshape(len(rows), -1)
    # The old shoe may be wider than the new one on one side. Only what comes on top of that is cloth.
    toe = (grid.along[rows] > 0.82) & (grid.along[rows] < 0.96)
    wider = gaussian_filter1d(np.median(above[toe], axis=0), 6, mode="nearest")
    over = above > CLOTH_MM + np.clip(wider, 0, 12)
    over = median_filter(over.astype(np.uint8), 5) > 0
    along = grid.along[rows]
    # Going back from the toe, trousers begin where cloth stays above the shoe for a while.
    run = max(2, round(15 / float(np.linalg.norm(np.diff(start.reshape(len(rows), -1, 3)[:2, 0], axis=0)))))
    hem = np.full(over.shape[1], along[0])
    for column in range(over.shape[1]):
        cloth = (over[:, column] & (along < MOST_SHOWN)).astype(int)
        steady = np.convolve(cloth, np.ones(run), "valid") >= run  # of rows i to i + run - 1
        if steady.any():
            hem[column] = along[np.flatnonzero(steady)[-1] + run - 1]
    # Under the shoe there is only floor to be seen, so the edge at the sides goes on there.
    sides = (grid.around > 0.07) & (grid.around < 0.93)
    hem = np.interp(np.arange(len(hem)), np.flatnonzero(sides), hem[sides])
    usual = float(np.median(hem))
    hem = np.clip(hem, usual - 0.15, usual + 0.1)
    return np.asarray(gaussian_filter1d(median_filter(hem, 15, mode="nearest"), 4, mode="nearest"))
