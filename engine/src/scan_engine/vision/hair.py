"""Gives the hair of the model the strands that the photos show.

A scanner sees hair as a smooth lump. Photos show which way the strands run and where one lock ends and the
next begins, so both are carried over to the surface: a photo's fine light and dark lines become raised and
sunken ones. Where no photo shows the hair, such as at the back, the strands go on in the direction their
neighbours run, and what lies between them there is made up.

Only the surface of the hair moves, by about a millimetre. Its outline stays that of the scan.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..geometry.align import vertex_normals
from ..geometry.finer import split_long_edges
from ..geometry.floor import drop_islands
from ..geometry.holes import fill_holes
from ..geometry.mesh import Mesh, Vec
from ..geometry.prepare import view_proxy
from ..geometry.repair import crossing_faces, crossing_near
from .detect import BACKGROUND, HAIR
from .paint import EDGE_MM, Shot, sight
from .render import Renderer

ROUGH_TRIANGLES = 100_000  # enough for what changes slowly: where the hair is and which way it runs
REACH_MM = 600.0  # hair further from the head than this isn't looked for
LOCK_MM, STRAND_MM = 5.0, 1.6  # width of a lock and of the finest lines that can be shown
LOCK_HIGH, STRAND_HIGH = 0.75, 0.4  # typical height in mm at normal strength
FINE_EDGE_MM = 0.8  # triangles have to be smaller than a strand
RUN_MM = 22.0  # how far a line runs before it becomes another
MOST_MM = 2.5
TOP_MM, STICKS_OUT_MM, MOST_CARVED = 160.0, 4.0, 0.15
STEEPEST = 8.0  # per mm, for the triangles in the equations
LEAST_AREA = 2_000.0  # mm²; less than this is a beard, or a mistake


def carve(mesh: Mesh, shots: list[Shot], head: Vec) -> Mesh:
    """Removes what sticks out of the hair where the photos show nothing but the room behind.

    Scanners like to grow horns from loose hair. Only the top of the head is looked at: a ponytail swings.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates

    out = np.zeros(len(mesh.vertices), bool)
    top = np.flatnonzero(
        (np.linalg.norm(mesh.vertices - head, axis=1) < TOP_MM) & (mesh.vertices[:, 1] > head[1] + 25)
    )
    for shot in shots:
        gap = distance_transform_edt(shot.labels == BACKGROUND)
        place = (shot.head.project(mesh.vertices[top]) - 0.5).T[::-1]
        out[top] |= map_coordinates(gap, place, order=1, cval=0) > STICKS_OUT_MM * shot.head.scale
    faces = out[mesh.faces].any(axis=1)
    if not faces.any():
        return mesh
    if out[top].mean() > MOST_CARVED:
        return mesh  # the photo is matched badly, or the hair was worn differently
    for _ in range(4):  # the rim is ragged
        out[mesh.faces[faces]] = True
        faces = out[mesh.faces].any(axis=1)
    rest = mesh.submesh(~faces)
    rest, _ = drop_islands(rest)
    return fill_holes(rest)[0]


class HairError(ValueError):
    """The hair can't be reproduced. The message is shown to the user."""


@dataclass(slots=True)
class Combed:
    mesh: Mesh
    area: float  # mm² of hair on the model
    seen: float  # share of it that a photo shows


def comb(
    mesh: Mesh,
    rays: Renderer,
    shots: list[Shot],
    head: Vec,
    neck: Vec,
    strength: float = 1.0,
    progress: Callable[[float, str], None] = lambda *_: None,
    model: Renderer | None = None,
) -> Combed:
    """Raises the strands of the hair. `rays` is a renderer of `mesh`.

    `model` shows another model of the same head, whose locks are used where it has any.
    """
    progress(0.0, "Finding the hair")
    near = (np.linalg.norm(mesh.vertices - head, axis=1) < REACH_MM)[mesh.faces].all(axis=1)
    part, _ = _cut(mesh, near)
    v, f = view_proxy(part, ROUGH_TRIANGLES)
    rough = Mesh(v.astype(np.float64), f.astype(np.int32))
    normals = vertex_normals(rough)
    views = [_read(rays, s, mesh, head, neck) for s in shots]
    sure = np.zeros(len(v))
    share = np.zeros(len(v))
    way = np.zeros((len(v), 3, 3))
    for view in views:
        weight, hair, run, clear, _ = view.at(rough.vertices, normals)
        weight *= view.person_at(rough.vertices)  # beside the person, the photo says nothing about hair
        sure += weight
        share += weight * hair
        # At a glancing angle a small mistake in the photo turns the direction by a lot.
        way += (weight**2 * hair * clear)[:, None, None] * run[:, :, None] * run[:, None, :]
    share /= np.maximum(sure, 1e-9)
    spread = _Spread(rough)
    is_hair = spread.fill(share[:, None], np.minimum(sure, 1) * 2)[:, 0]
    way += 0.25 * is_hair[:, None, None] * _ridges(rough, normals)
    strong = np.trace(way, axis1=1, axis2=2)
    flat = way.reshape(-1, 9) / np.maximum(strong, 1e-9)[:, None]
    way = spread.fill(flat, np.minimum(strong, 1) ** 2 * is_hair).reshape(-1, 3, 3)

    from scipy.spatial import cKDTree

    progress(0.3, "Following the strands")
    if not (is_hair > 0.3).any():
        raise HairError("No hair was found on the model.")
    # The full surface takes over what changes slowly from the rough one.
    lo, hi = rough.vertices[is_hair > 0.3].min(axis=0) - 5, rough.vertices[is_hair > 0.3].max(axis=0) + 5
    tree = cKDTree(rough.vertices)

    def nearby(points: Vec) -> tuple[Vec, NDArray[np.int64]]:
        gap, which = tree.query(points, k=4, workers=-1)
        share = 1 / (gap + 0.3)
        return share / share.sum(axis=1, keepdims=True), which

    box = np.flatnonzero(((mesh.vertices > lo) & (mesh.vertices < hi)).all(axis=1))
    mask = np.zeros(len(mesh.vertices))
    blend, which = nearby(mesh.vertices[box])
    mask[box] = np.einsum("ij,ij->i", blend, is_hair[which])
    old = len(mesh.vertices)
    mesh = split_long_edges(mesh, (mask > 0.3)[mesh.faces].any(axis=1), FINE_EDGE_MM)
    blend, which = nearby(mesh.vertices[old:])
    mask = np.r_[mask, np.einsum("ij,ij->i", blend, is_hair[which])]
    part, used = _cut(mesh, (mask > 0.3)[mesh.faces].any(axis=1))
    mask = mask[used]
    blend, which = nearby(part.vertices)
    normal = vertex_normals(part)
    tensor = np.einsum("ij,ijkl->ikl", blend, way[which])
    run = _along(tensor, normal)
    grown = _Grown(part, run)
    # The strands rise over a few millimetres, so that the hairline doesn't become a step.
    edge = np.clip((grown.blur(mask, 2.5) - 0.5) / 0.35, 0, 1)
    edge = edge * edge * (3 - 2 * edge)
    size = _areas(part)
    area = float((size * edge).sum())
    if area < LEAST_AREA:
        raise HairError("No hair was found on the model.")

    progress(0.45, "Reading strands from the photos")
    # Each photo says something about its side. The best one decides, or two views of a lock would blur.
    evidence, total = np.zeros((len(part.vertices), 2)), np.zeros(len(part.vertices))
    for view in views:
        weight, hair, _, _, lines = view.at(part.vertices, normal)
        w = (weight * hair * view.scale) ** 4
        evidence += w[:, None] * lines
        total += w
    evidence /= np.maximum(total, 1e-12)[:, None]
    known = np.clip(np.max([v.at(part.vertices, normal)[0] for v in views], axis=0) / 0.3, 0, 1)
    known *= total > 1e-9

    progress(0.6, "Raising the strands")
    rng = np.random.default_rng(0)
    height = np.zeros(len(part.vertices))
    for k, (width, high) in enumerate(((LOCK_MM, LOCK_HIGH), (STRAND_MM, STRAND_HIGH))):
        noise = grown.blur(rng.normal(size=len(part.vertices)) / np.sqrt(size), width / 3)
        noise /= noise.std()
        # Photos have fewer fine lines than hair has, so some are always made up.
        trust = known * (0.9 if k == 0 else 0.6)
        lines = grown.along(np.sqrt(trust) * evidence[:, k] + np.sqrt(1 - trust) * noise, RUN_MM)
        lines -= grown.blur(lines, 1.2 * width)
        even = np.sqrt(np.maximum(grown.blur(lines**2, 3 * width), 1e-12))
        height += high * np.clip(lines / even, -2.2, 2.2)
    if model is not None:
        locks, there = _borrowed(model, part.vertices, normal, grown)
        height += there * (locks - height)
    height = np.clip(strength * height, -MOST_MM, MOST_MM) * edge

    progress(0.85, "Checking the surface")
    moved = _raised(part, grown, normal, height)
    vertices = mesh.vertices.copy()
    vertices[used] = moved
    return Combed(Mesh(vertices, mesh.faces), area, float((size * edge * (known > 0.3)).sum() / area))


REACH = 14.0  # mm; the other model's hair may lie this far from the scan's
BROAD_MM = 7.0  # wider shapes than this stay as scanned


def _borrowed(model: Renderer, points: Vec, normals: Vec, grown: _Grown) -> tuple[Vec, Vec]:
    """Height of the other model's locks, and where (0-1) it has some."""
    far, facing, _ = model.shoot(points + REACH * normals, -normals)
    gap: Vec = REACH - far.astype(np.float64)
    seen = np.isfinite(gap) & (np.abs(gap) < REACH) & ((facing * normals).sum(axis=1) > 0.3)
    gap = np.where(seen, gap, 0)
    share = np.maximum(grown.blur(seen.astype(float), BROAD_MM), 1e-3)
    fine = (gap - grown.blur(gap, BROAD_MM) / share) * seen
    # Next to an edge the average says little, and a cliff isn't a lock.
    there = np.clip((grown.blur(seen.astype(float), 1.5) - 0.6) / 0.35, 0, 1)
    return np.clip(grown.blur(fine, 0.4), -MOST_MM, MOST_MM), there


def _cut(mesh: Mesh, faces: NDArray[np.bool_]) -> tuple[Mesh, NDArray[np.int64]]:
    used = np.zeros(len(mesh.vertices), bool)
    used[mesh.faces[faces]] = True
    return mesh.submesh(faces), np.flatnonzero(used)


def _areas(mesh: Mesh) -> Vec:
    """How much of the surface belongs to each vertex."""
    each = np.linalg.norm(mesh.face_cross(), axis=1) / 6
    return np.asarray(np.bincount(mesh.faces.ravel(), np.repeat(each, 3), len(mesh.vertices))) + 1e-9


def _along(tensor: Vec, normal: Vec) -> Vec:
    """The main direction of each tensor within the surface."""
    flat = np.eye(3) - normal[:, :, None] * normal[:, None, :]
    return np.asarray(np.linalg.eigh(flat @ tensor @ flat)[1][:, :, 2])


@dataclass(slots=True)
class _View:
    """What one photo says about hair."""

    shot: Shot
    see: Callable[[Vec, Vec], tuple[Vec, Vec]]
    hair: Vec  # (h, w), soft
    turn: Vec  # (h, w, 2): twice the angle the strands run at, as cosine and sine, times how clear it is
    lines: Vec  # (h, w, 2): wide and fine lines, about 1 high

    @property
    def scale(self) -> float:
        return self.shot.head.scale

    def person_at(self, points: Vec) -> Vec:
        from scipy.ndimage import map_coordinates

        person = (self.shot.labels != BACKGROUND).astype(np.float64)
        place = (self.shot.head.project(points) - 0.5).T[::-1]
        return np.asarray(map_coordinates(person, place, order=1) > 0.99, float)

    def at(self, points: Vec, normals: Vec) -> tuple[Vec, Vec, Vec, Vec, Vec]:
        """Weight, share of hair, direction in space, its clearness and the lines at each point."""
        from scipy.ndimage import map_coordinates

        spot, weight = self.see(points, normals)
        place = (spot - 0.5).T[::-1]

        def read(layer: Vec) -> Vec:
            return np.asarray(map_coordinates(layer, place, order=1))

        c, s = read(self.turn[..., 0]), read(self.turn[..., 1])
        clear, angle = np.hypot(c, s), 0.5 * np.arctan2(s, c)
        camera = self.shot.head.camera()
        right, down, _ = camera.basis()
        across = np.cos(angle)[:, None] * right + np.sin(angle)[:, None] * down
        run = np.cross(np.cross(points - camera.eye, across), normals)
        run /= np.maximum(np.linalg.norm(run, axis=1, keepdims=True), 1e-9)
        lines = np.stack([read(self.lines[..., k]) for k in range(2)], axis=1)
        return weight, read(self.hair), run, np.clip(clear, 0, 1), lines


def _read(rays: Renderer, shot: Shot, mesh: Mesh, head: Vec, neck: Vec) -> _View:
    from scipy.ndimage import binary_erosion, gaussian_filter, map_coordinates

    scale = shot.head.scale
    hair = (shot.labels == HAIR).astype(np.float64)
    light = np.log(shot.light.mean(axis=2) + 0.01).astype(np.float64)
    inner = binary_erosion(hair > 0, iterations=max(1, round(1.5 * scale))).astype(np.float64)

    def within(x: Vec, size: float) -> Vec:
        """An average over the hair only."""
        return np.asarray(gaussian_filter(x * inner, size) / np.maximum(gaussian_filter(inner, size), 1e-3))

    even = np.where(inner > 0, light, within(light, 3 * scale))
    even = np.where(gaussian_filter(inner, 3 * scale) > 0.02, even, 0)
    gx = gaussian_filter(even, 1.0, order=(0, 1)) * inner
    gy = gaussian_filter(even, 1.0, order=(1, 0)) * inner
    size = 4.0 * scale
    xx, yy, xy = within(gx * gx, size), within(gy * gy, size), within(gx * gy, size)
    # Strands run across the steepest change. Doubled angles, because a strand has no front and back.
    total = np.maximum(xx + yy, 1e-9)
    turn = np.stack([(yy - xx) / total, -2 * xy / total], axis=-1)

    angle = 0.5 * np.arctan2(turn[..., 1], turn[..., 0])
    ys, xs = np.nonzero(gaussian_filter(inner, 2) > 0.01)
    dx, dy = np.cos(angle[ys, xs]), np.sin(angle[ys, xs])
    lines = np.zeros((*hair.shape, 2))
    for k, width in enumerate((LOCK_MM * scale, max(STRAND_MM * scale, 1.6))):
        fine = within(light, width / 5) if k == 0 else np.where(inner > 0, light, 0)
        band = (fine - within(light, 0.8 * width)) * inner
        # Averaging along the strand removes the noise of the photo and keeps the strand.
        reach = np.arange(-5 * scale, 5 * scale + 0.5)
        found = np.zeros(len(ys))
        for step in reach:
            found += map_coordinates(band, [ys + step * dy, xs + step * dx], order=1)
        smooth = np.zeros(hair.shape)
        smooth[ys, xs] = found
        typical = np.sqrt(np.maximum(within(smooth**2, 12 * scale), 1e-9))
        lines[..., k] = np.clip(smooth / typical, -2.5, 2.5) * inner
    see = sight(rays, shot.head, EDGE_MM, mesh)
    return _View(shot, see, hair, turn, lines)


def _links(mesh: Mesh) -> tuple[Vec, Vec]:
    """Gradient of each corner's hat function on each triangle, and the triangles' areas."""
    cross = mesh.face_cross()
    double = np.maximum(np.linalg.norm(cross, axis=1), 1e-12)
    normal = cross / double[:, None]
    t = mesh.triangles
    grad = np.stack([np.cross(normal, t[:, (k + 2) % 3] - t[:, (k + 1) % 3]) for k in range(3)], axis=1)
    return grad / double[:, None, None], double / 2


def _ridges(mesh: Mesh, normals: Vec) -> Vec:
    """Directions of the ridges that the scan has, as tensors with a trace up to 1."""
    grown = _Grown(mesh, None)
    relief = np.einsum("ij,ij->i", mesh.vertices - grown.blur(mesh.vertices, 4.0), normals)
    grad, area = _links(mesh)
    slope = np.einsum("fk,fkx->fx", relief[mesh.faces], grad)
    n = mesh.face_normals()
    run = np.cross(n, slope)
    each = area[:, None, None] * run[:, :, None] * run[:, None, :]
    out = np.zeros((len(mesh.vertices), 9))
    for c in range(9):
        out[:, c] = np.bincount(mesh.faces.ravel(), np.repeat(each.reshape(-1, 9)[:, c], 3), len(out))
    out = grown.blur(out / _areas(mesh)[:, None], 5.0)
    trace = out[:, [0, 4, 8]].sum(axis=1)
    return np.asarray((out / (trace + np.median(trace) + 1e-9)[:, None]).reshape(-1, 3, 3))


class _Spread:
    """Fills gaps on a surface smoothly from what is known around them."""

    def __init__(self, mesh: Mesh) -> None:
        from scipy.sparse import coo_matrix

        n = len(mesh.vertices)
        i, j = mesh.faces.ravel(), np.roll(mesh.faces, -1, axis=1).ravel()
        self._links = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self._links.data[:] = 1.0
        # A ponytail lies on a shirt with a crease between them, and little should pass across that.
        normals = vertex_normals(mesh)
        turn = 1 - np.einsum("ij,ij->i", normals[i], normals[j])
        weight = coo_matrix((np.tile(np.exp(-5 * turn), 2), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
        self._links = self._links.multiply(weight / 2).tocsr()

    def fill(self, values: Vec, sure: Vec) -> Vec:
        from scipy.sparse import diags

        hold = np.maximum(sure, 0) + 1e-6
        system = diags(np.asarray(self._links.sum(axis=1)).ravel() + hold) - self._links
        return _solve(system, hold[:, None] * values)


class _Grown:
    """Smooths values on a surface, evenly or along the strands."""

    def __init__(self, mesh: Mesh, run: Vec | None) -> None:
        from scipy.sparse import coo_matrix, diags

        n = len(mesh.vertices)
        grad, area = _links(mesh)
        # Slivers would make the system stiff without adding anything. Each is weakened as a whole, or it
        # would pull on values that are the same all around.
        steep = np.linalg.norm(grad, axis=2).max(axis=1)
        grad *= np.minimum(1, STEEPEST / np.maximum(steep, 1e-12))[:, None, None]
        i = np.repeat(mesh.faces, 3, axis=1).ravel()
        j = np.tile(mesh.faces, 3).ravel()

        def stiff(g: Vec) -> object:
            each = area[:, None, None] * np.einsum("fax,fbx->fab", g, g)
            return coo_matrix((each.ravel(), (i, j)), shape=(n, n)).tocsr()

        self._even = stiff(grad)
        self._mass = _areas(mesh)
        self._diag = diags(self._mass)
        if run is not None:
            d = run[mesh.faces]
            d = d * np.sign(np.einsum("fkx,fx->fk", d, d[:, 0]))[:, :, None]
            mean = d.sum(axis=1)
            mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-9)
            self._run = stiff(np.einsum("fkx,fx->fk", grad, mean)[:, :, None])

    def blur(self, values: Vec, size: float) -> Vec:
        return self._smooth(values, self._even, size)

    def along(self, values: Vec, size: float) -> Vec:
        return self._smooth(values, self._run, size)

    def _smooth(self, values: Vec, stiff: object, size: float) -> Vec:
        flat = values.reshape(len(values), -1)
        # Solving for the change keeps the error small compared to it, however large the values are.
        push: Any = 0.5 * size**2 * stiff  # type: ignore[operator, unused-ignore]
        solve = _solve if len(flat) < 2 * ROUGH_TRIANGLES else _iterate
        return np.asarray((flat + solve(self._diag + push, -(push @ flat))).reshape(values.shape))


def _iterate(system: object, right: Vec) -> Vec:
    """Conjugate gradients. On a large surface this is many times faster than solving exactly, and enough."""
    from scipy.sparse.linalg import LinearOperator, cg

    system = system.tocsr()  # type: ignore[attr-defined]
    inverse = 1 / system.diagonal()
    rough = LinearOperator(system.shape, matvec=lambda x: inverse * x.ravel(), dtype=np.float64)
    return np.stack(
        [cg(system, right[:, k], rtol=3e-4, maxiter=400, M=rough)[0] for k in range(right.shape[1])],
        axis=1,
    )


def _solve(system: object, right: Vec) -> Vec:
    import cholespy

    entries = system.tocoo()  # type: ignore[attr-defined]
    solver = cholespy.CholeskySolverD(
        entries.shape[0],
        entries.row.astype(np.int32),
        entries.col.astype(np.int32),
        entries.data.astype(np.float64),
        cholespy.MatrixType.COO,
    )
    out = np.zeros_like(right)
    for start in range(0, right.shape[1], 128):
        piece = np.ascontiguousarray(right[:, start : start + 128])
        found = np.zeros_like(piece)
        solver.solve(piece, found)
        out[:, start : start + 128] = found
    return out


def _raised(part: Mesh, grown: _Grown, normal: Vec, height: Vec) -> Vec:
    """Moves the surface outwards and inwards, and less where it would run through itself."""
    # In a narrow fold there is no room for strands.
    a, b = part.faces.ravel(), np.roll(part.faces, -1, axis=1).ravel()
    gap = np.maximum(np.linalg.norm(part.vertices[a] - part.vertices[b], axis=1), 0.05)
    turn = np.linalg.norm(normal[a] - normal[b], axis=1) / gap
    bend = np.zeros(len(normal))
    np.maximum.at(bend, a, turn)
    room = np.minimum(1, 0.6 / np.maximum(grown.blur(bend, 1.0) * np.abs(height), 1e-9))
    way = grown.blur(normal, 0.8)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    step = (grown.blur(room, 1.0) * height)[:, None] * way
    moved = part.vertices + step
    bad = crossing_faces(Mesh(moved, part.faces))
    for attempt in range(10):
        if not bad.any():
            break
        centres = moved[part.faces[bad]].mean(axis=1)
        touched = np.zeros(len(part.vertices))
        touched[part.faces[bad]] = 1
        calm = np.clip(4 * grown.blur(touched, 1.5), touched, 1)[:, None]
        step *= 1 - (0.5 if attempt < 6 else 1.0) * calm
        moved = part.vertices + step
        bad = crossing_near(Mesh(moved, part.faces), centres, 8.0)
    return np.asarray(moved)
