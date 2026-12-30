"""Replaces the face of the body scan with the face scan.

1. Search for a closed seam around the face where both scans agree and both have intact surface.
2. Bend the face scan gently towards the body near the seam, so it arrives there without a step.
3. Cut both along the seam, a hair's breadth apart, and stitch the two edges together.

Away from the seam every point of both scans stays where it was.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .align import OUTLINE_DEG, HeadFrame, MergeError, vertex_normals
from .cut import chain, select, split
from .mesh import Mesh, Vec
from .repair import Repaired, repair
from .topology import components

BLEND_MM = 25.0  # width over which the face scan bends to meet the body
GAP_MM = 0.4  # each side stops this far from the seam, which leaves room for well-shaped triangles


@dataclass(slots=True)
class Seam:
    frame: HeadFrame
    away: Vec  # angle from forward for each degree around the face
    reach: float  # nothing further from the centre than this belongs to the face
    mismatch: float  # typical distance between the scans along it, in mm

    def distance(self, points: Vec) -> Vec:
        """Signed distance to the seam along the surface, roughly in mm. Negative is inside the face."""
        away, around, r = self.frame.polar(points)
        limit = np.interp(around, np.arange(360 + 1), np.r_[self.away, self.away[0]])
        return np.asarray(np.maximum(np.radians(away - limit) * r, r - self.reach))


def _smooth_ring(values: Vec, sigma: float) -> Vec:
    from scipy.ndimage import gaussian_filter1d

    return np.asarray(gaussian_filter1d(values, sigma, mode="wrap"))


def find_seam(frame: HeadFrame, body: Any, face: Any, offset_mm: float = 0.0) -> Seam:
    """`body` and `face` are renderers of the aligned meshes. A positive offset takes in more face scan."""
    from scipy.ndimage import maximum_filter

    ring = np.arange(360)
    per_mm = float(np.degrees(1 / frame.radius))
    wanted = OUTLINE_DEG + per_mm * offset_mm
    steps = np.arange(-24, 5)  # millimetres from the wanted line
    grid = wanted[:, None] + per_mm * steps

    rays = -frame.direction(grid, np.broadcast_to(ring[:, None], grid.shape))
    origins = frame.centre - rays * 0.85 * frame.face_height  # outside the head, but not inside a shoulder
    seen = [r.shoot(origins.reshape(-1, 3), rays.reshape(-1, 3)) for r in (body, face)]
    flat = rays.reshape(-1, 3)
    solid = [(np.einsum("ij,ij->i", n, flat) < -0.1) & np.isfinite(t) for t, n, _ in seen]
    both = (solid[0] & solid[1]).reshape(grid.shape)
    # Along the body's normal, so slanted skin isn't mistaken for a gap.
    slant = np.abs(np.einsum("ij,ij->i", seen[0][1], flat))
    with np.errstate(invalid="ignore"):
        apart = (np.abs(seen[0][0] - seen[1][0]) * slant).reshape(grid.shape)
    turned = 1 - np.einsum("ij,ij->i", seen[0][1], seen[1][1]).reshape(grid.shape)
    # Blending absorbs small differences, so only larger ones are worth a detour.
    step = np.clip(np.nan_to_num(apart, nan=9.0, posinf=9.0) - 0.6, 0, 9)
    bad = np.where(both, step + 6 * np.clip(turned - 0.04, 0, None), 60.0)
    cost = maximum_filter(bad, size=(5, 5), mode=("wrap", "nearest"))
    cost = cost + 0.04 * np.abs(steps)  # everything else equal, keep to the wanted line

    path = _cheapest_ring(cost)
    if not both[ring, path].all():
        raise MergeError(
            "The face scan has holes all the way around the face, so there is nowhere to join it."
        )
    line = _smooth_ring(grid[ring, path], 2.5)
    return Seam(frame, line, 0.95 * frame.face_height, float(np.median(apart[ring, path])))


def _cheapest_ring(cost: Vec) -> NDArray[np.int64]:
    """Cheapest closed path through all rows, moving at most one column per row."""
    n, m = cost.shape
    best, best_path = np.inf, np.zeros(n, np.int64)
    # The path must end where it began. Try each start column; there are only a few dozen.
    for start in range(m):
        total = np.full(m, np.inf)
        total[start] = cost[0, start]
        back = np.zeros((n, m), np.int8)
        for i in range(1, n):
            padded = np.r_[np.inf, total, np.inf]
            options = np.stack([padded[:-2] + 0.05, padded[1:-1], padded[2:] + 0.05])
            pick = np.argmin(options, axis=0)
            back[i] = pick - 1
            total = options[pick, np.arange(m)] + cost[i]
        ends = [e for e in (start - 1, start, start + 1) if 0 <= e < m]
        end = min(ends, key=lambda e: float(total[e]))
        if total[end] < best:
            best = float(total[end])
            best_path = np.zeros(n, np.int64)
            best_path[-1] = end
            for i in range(n - 1, 0, -1):
                best_path[i - 1] = best_path[i] + back[i, best_path[i]]
    return best_path


def _bend(face: Mesh, near: Vec, body: Mesh, body_near: Vec) -> Mesh:
    """Move the face scan onto the body at the seam, fading to nothing `BLEND_MM` inside it."""
    from scipy.spatial import cKDTree

    band = np.flatnonzero((near > -BLEND_MM) & (near < 8))
    target = np.flatnonzero((body_near > -BLEND_MM - 5) & (body_near < 14))
    if len(band) == 0 or len(target) == 0:
        raise MergeError("The two faces do not overlap after lining them up.")
    normals, target_normals = vertex_normals(face)[band], vertex_normals(body)[target]
    p, q = face.vertices[band], body.vertices[target]
    distance, index = cKDTree(q).query(p, distance_upper_bound=8.0, workers=-1)
    hit = np.isfinite(distance)
    n = target_normals[index[hit]]
    offset = np.zeros(len(band))
    offset[hit] = np.einsum("ij,ij->i", q[index[hit]] - p[hit], n)
    good = hit.copy()
    good[hit] &= (np.einsum("ij,ij->i", normals[hit], n) > 0.7) & (np.abs(offset[hit]) < 6)
    if good.sum() < 50:
        raise MergeError("The two faces do not touch along the seam.")
    move = np.zeros((len(band), 3))
    move[hit] = offset[hit, None] * n

    # Average over a few millimetres: the two scans meet, but pores and noise are not copied across.
    tree = cKDTree(p[good])
    near_distance, near_index = tree.query(p, k=min(160, int(good.sum())), workers=-1)
    w = np.exp(-0.5 * (near_distance / 2.5) ** 2) + 1e-12
    smooth = np.einsum("ij,ijk->ik", w, move[good][near_index]) / w.sum(axis=1, keepdims=True)
    t = np.clip(1 + near[band] / BLEND_MM, 0, 1)
    vertices = face.vertices.copy()
    vertices[band] += smooth * (t * t * (3 - 2 * t))[:, None]
    return Mesh(vertices, face.faces)


def _piece_at(mesh: Mesh, side: NDArray[np.bool_], point: Vec) -> NDArray[np.bool_]:
    """The connected piece of `side` that contains the surface nearest to `point`."""
    ids = np.flatnonzero(side)
    if len(ids) == 0:
        raise MergeError("The two faces do not overlap after lining them up.")
    part = Mesh(mesh.vertices, mesh.faces[ids])
    _, label = components(part)
    nearest = int(np.argmin(((part.triangles.mean(axis=1) - point) ** 2).sum(axis=1)))
    chosen = np.zeros(len(mesh.faces), bool)
    chosen[ids[label == label[nearest]]] = True
    return chosen


def _longest_loop(mesh: Mesh, rim: NDArray[np.int64]) -> NDArray[np.int64]:
    loops = chain(rim)
    lengths = [
        np.linalg.norm(np.diff(mesh.vertices[np.r_[loop, loop[:1]]], axis=0), axis=1).sum() for loop in loops
    ]
    if not loops or max(lengths) < 200:
        raise MergeError("The seam around the face is interrupted by holes.")
    return loops[int(np.argmax(lengths))]


def zip_loops(vertices: Vec, a: NDArray[np.int64], b: NDArray[np.int64]) -> NDArray[np.int64]:
    """Triangles joining two closed loops of vertex numbers that run the same way round.

    Finds the pairing with the least total bridge length, so neither loop can run ahead of the other.
    """
    from scipy.spatial import cKDTree

    distance, index = cKDTree(vertices[b]).query(vertices[a])
    first = int(np.argmin(distance))
    a = np.roll(a, -first)
    b = np.roll(b, -int(index[first]))
    n, m = len(a), len(b)
    ring_a, ring_b = np.r_[a, a[:1]], np.r_[b, b[:1]]
    bridge = np.linalg.norm(vertices[ring_a][:, None] - vertices[ring_b][None], axis=2)
    total = np.full((n + 1, m + 1), np.inf)
    total[0, 0] = 0.0
    from_a = np.zeros((n + 1, m + 1), bool)
    for d in range(1, n + m + 1):
        i = np.arange(max(0, d - m), min(n, d) + 1)
        j = d - i
        step_a = np.where(i > 0, total[np.maximum(i - 1, 0), j], np.inf)
        step_b = np.where(j > 0, total[i, np.maximum(j - 1, 0)], np.inf)
        from_a[i, j] = step_a <= step_b
        total[i, j] = np.minimum(step_a, step_b) + bridge[i, j]
    triangles = []
    u, v = n, m
    while u or v:
        if from_a[u, v]:
            triangles.append((ring_a[u], ring_a[u - 1], ring_b[v]))
            u -= 1
        else:
            triangles.append((ring_b[v - 1], ring_b[v], ring_a[u]))
            v -= 1
    return np.array(triangles)


def _relax(mesh: Mesh, where: NDArray[np.int64], strength: Vec, rounds: int = 12) -> Mesh:
    """Even out the stitched strip. `strength` (0-1) fades the effect towards its edges."""
    from scipy.sparse import coo_matrix

    touched = np.zeros(len(mesh.vertices), bool)
    touched[where] = True
    f = mesh.faces[touched[mesh.faces].any(axis=1)]
    ids, local = np.unique(f, return_inverse=True)
    local = local.reshape(-1, 3)
    i = np.concatenate([local[:, k] for k in (0, 1, 2, 1, 2, 0)])
    j = np.concatenate([local[:, k] for k in (1, 2, 0, 0, 1, 2)])
    link = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(ids), len(ids))).tocsr()
    link.data[:] = 1.0
    degree = np.asarray(link.sum(axis=1)).ravel()
    w = np.zeros(len(mesh.vertices))
    w[where] = strength
    k = w[ids][:, None]
    v = mesh.vertices[ids].copy()
    for _ in range(rounds):
        for factor in (0.5, -0.52):  # the second, opposite step keeps the surface from shrinking
            v += factor * k * ((link @ v) / degree[:, None] - v)
    vertices = mesh.vertices.copy()
    vertices[ids] = v
    return Mesh(vertices, mesh.faces)


@dataclass(slots=True)
class Merged:
    mesh: Mesh
    from_face: NDArray[np.bool_]  # per vertex
    seam_line: Vec  # closed polyline
    seam: Seam


def merge(body: Mesh, face: Mesh, seam: Seam) -> Merged:
    """`face` must already be aligned with `body`."""
    nose = seam.frame.nose
    body_near = seam.distance(body.vertices)
    face_near = seam.distance(face.vertices)
    bent = _bend(face, face_near, body, body_near)

    # The part of the body to replace, and what remains around it.
    cut_body, outside, _, rim = split(body, body_near - GAP_MM)
    hole = _piece_at(cut_body, ~outside, nose)
    edge = np.zeros(len(cut_body.vertices), bool)
    edge[cut_body.faces[hole]] = True
    rest, rim = select(cut_body, ~hole, rim[edge[rim].all(axis=1)])
    outer = _longest_loop(rest, rim)

    # The matching part of the face scan. Flipping the sign makes its rim run with its own faces.
    cut_face, inside, _, rim = split(bent, -(seam.distance(bent.vertices) + GAP_MM))
    patch, rim = select(cut_face, _piece_at(cut_face, inside, nose), rim)
    inner = _longest_loop(patch, rim)

    start = len(rest.vertices)
    vertices = np.concatenate([rest.vertices, patch.vertices])
    # The outer rim runs the opposite way round, so turn it before joining.
    strip = zip_loops(vertices, inner + start, outer[::-1])
    faces = np.concatenate([rest.faces, patch.faces + start, strip]).astype(np.int32)
    joined = Mesh(vertices, faces)
    near = np.abs(seam.distance(vertices))
    band = np.flatnonzero(near < 2.5)
    joined = _relax(joined, band, 1 - near[band] / 2.5)
    from_face = np.arange(len(vertices)) >= start
    return Merged(joined, from_face, joined.vertices[outer], seam)


@dataclass(slots=True)
class Joined:
    repaired: Repaired
    seam_line: Vec
    seam: Seam


def join(
    body: Mesh,
    face: Mesh,
    frame: HeadFrame,
    body_rays: Any,
    face_rays: Any,
    offset_mm: float,
    progress: Callable[[float, str], None],
) -> Joined:
    """Merge and repair, moving the seam inwards if it doesn't give one closed surface at first."""
    problem = "The scans could not be joined into one closed surface."
    for attempt, tighter in enumerate((0, 4, 8, 12)):
        start = attempt / 4
        progress(start, "Finding the best seam" if attempt == 0 else "Trying a tighter seam")
        try:
            seam = find_seam(frame, body_rays, face_rays, offset_mm - tighter)
            progress(start + 0.02, "Joining the scans")
            merged = merge(body, face, seam)
        except MergeError as e:
            problem = str(e)
            continue
        done = repair(merged.mesh, lambda p, m, s=start: progress(s + 0.05 + 0.2 * p, m))  # type: ignore[misc]
        if done.printable:
            return Joined(done, merged.seam_line, seam)
    raise MergeError(problem)
