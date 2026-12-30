"""Closes holes with a smooth patch of evenly sized triangles that continues the surrounding surface."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .cut import chain
from .mesh import Mesh, Vec
from .topology import edges_of

LONG_LOOP = 400  # above this the exact triangulation takes too long and a flat one is used

Faces = list[tuple[int, int, int]]
Pairs = set[tuple[int, int]]  # smaller number first


def open_borders(mesh: Mesh) -> list[NDArray[np.int64]]:
    """Loops around each hole, in the direction a filling triangle must run."""
    edges = edges_of(mesh.faces)
    ends = edges.ends[edges.boundary]
    forward = edges.forward[edges.boundary] == 1
    directed = np.where(forward[:, None], ends[:, ::-1], ends)  # against the faces that are there
    return chain(directed)


def trim_pinches(mesh: Mesh) -> Mesh:
    """Remove faces where a border touches itself at one point, so that every border is a simple loop."""
    for _ in range(10):
        edges = edges_of(mesh.faces)
        times = np.bincount(edges.ends[edges.boundary].ravel(), minlength=len(mesh.vertices))
        if not (times > 2).any():
            break
        mesh = mesh.submesh(~(times > 2)[mesh.faces].any(axis=1))
    return mesh


def fill_holes(mesh: Mesh) -> tuple[Mesh, int]:
    """Close every hole. Returns the mesh and the number of holes closed."""
    mesh = trim_pinches(mesh)
    loops = open_borders(mesh)
    if not loops:
        return mesh, 0
    vertices, faces = mesh.vertices, mesh.faces
    first_new = len(vertices)
    # A patch must not repeat an edge that is already there, or three faces would share it.
    border = np.zeros(len(vertices), bool)
    border[np.concatenate(loops)] = True
    ends = edges_of(faces).ends
    taken = {(int(a), int(b)) for a, b in np.sort(ends[border[ends].all(axis=1)], axis=1)}
    for loop in loops:
        patch, added = _patch(vertices, loop, taken)
        taken |= {(min(e), max(e)) for a, b, c in patch for e in ((a, b), (b, c), (c, a))}
        vertices = np.concatenate([vertices, added])
        faces = np.concatenate([faces, np.array(patch, dtype=np.int32)])
    filled = Mesh(vertices, faces)
    return _fair(filled, np.arange(first_new, len(vertices))), len(loops)


def _patch(vertices: Vec, loop: NDArray[np.int64], taken: Pairs) -> tuple[Faces, Vec]:
    ring = vertices[loop]
    n = len(loop)
    place = {int(v): i for i, v in enumerate(loop)}
    known = [(place[a], place[b]) for a, b in taken if a in place and b in place]
    blocked = {(min(e), max(e)) for e in known if abs(e[0] - e[1]) not in (1, n - 1)}
    if len(loop) > LONG_LOOP:
        triangles = _flat(ring)
    else:
        triangles = _least_area(ring, blocked)
    points = [p for p in ring]
    target = float(np.median(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)))
    triangles = _refine(points, triangles, blocked, max(target, 1e-9))
    start = len(vertices)
    number = np.r_[loop, np.arange(start, start + len(points) - len(ring))]
    faces = [(int(number[a]), int(number[b]), int(number[c])) for a, b, c in triangles]
    return faces, np.array(points[len(ring) :]).reshape(-1, 3)


def _least_area(ring: Vec, blocked: Pairs) -> Faces:
    """Triangulation of a 3D polygon with the smallest total area (dynamic programming)."""
    n = len(ring)
    cost = np.zeros((n, n))
    pick = np.zeros((n, n), np.int64)
    for span in range(2, n):
        for i in range(n - span):
            k = i + span
            m = np.arange(i + 1, k)
            area = np.linalg.norm(np.cross(ring[m] - ring[i], ring[k] - ring[i]), axis=1)
            total = cost[i, m] + cost[m, k] + area
            best = int(np.argmin(total))
            cost[i, k], pick[i, k] = total[best] + (1e9 if (i, k) in blocked else 0), m[best]
    out: Faces = []
    stack = [(0, n - 1)]
    while stack:
        i, k = stack.pop()
        if k - i < 2:
            continue
        apex = int(pick[i, k])
        out.append((i, apex, k))
        stack += [(i, apex), (apex, k)]
    return out


def _flat(ring: Vec) -> Faces:
    import manifold3d

    middle = ring.mean(axis=0)
    _, _, axes = np.linalg.svd(ring - middle, full_matrices=False)
    flat = (ring - middle) @ axes[:2].T
    x, y = flat.T
    backwards = float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) < 0
    if backwards:
        flat = flat * [1, -1]
    triangles = np.asarray(manifold3d.triangulate([flat]))
    return [(int(a), int(b), int(c)) for a, b, c in triangles]


def _refine(points: list[Vec], triangles: Faces, blocked: Pairs, target: float) -> Faces:
    """Split long inner edges and flip poorly shaped pairs until edges are about `target` long."""

    def by_edge(tris: Faces) -> dict[tuple[int, int], list[int]]:
        table: dict[tuple[int, int], list[int]] = {}
        for t, (a, b, c) in enumerate(tris):
            for i, j in ((a, b), (b, c), (c, a)):
                table.setdefault((min(i, j), max(i, j)), []).append(t)
        return table

    def length(e: tuple[int, int]) -> float:
        return float(np.linalg.norm(points[e[0]] - points[e[1]]))

    def widest(a: int, b: int, c: int) -> float:
        """Cosine of the angle at c."""
        u, v = points[a] - points[c], points[b] - points[c]
        return float(u @ v / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-30))

    def other(t: tuple[int, int, int], e: tuple[int, int]) -> int:
        return next(v for v in t if v not in e)

    def oriented(t: tuple[int, int, int], e: tuple[int, int]) -> tuple[int, int]:
        """The edge in the direction this triangle runs along it."""
        i = t.index(e[0])
        return e if t[(i + 1) % 3] == e[1] else (e[1], e[0])

    for _ in range(14):
        changed = False
        table = by_edge(triangles)
        long = sorted((e for e, ts in table.items() if len(ts) == 2 and length(e) > 1.5 * target), key=length)
        busy: set[int] = set()
        extra: Faces = []
        for e in reversed(long):
            t1, t2 = table[e]
            if t1 in busy or t2 in busy:
                continue
            busy |= {t1, t2}
            middle = len(points)
            points.append((points[e[0]] + points[e[1]]) / 2)
            for t in (t1, t2):
                p, q = oriented(triangles[t], e)
                r = other(triangles[t], e)
                triangles[t] = (p, middle, r)
                extra.append((middle, q, r))
            changed = True
        triangles = triangles + extra
        for _ in range(4):
            table = by_edge(triangles)
            busy = set()
            flipped = False
            for e, ts in table.items():
                if len(ts) != 2 or ts[0] in busy or ts[1] in busy:
                    continue
                p, q = oriented(triangles[ts[0]], e)
                r, s = other(triangles[ts[0]], e), other(triangles[ts[1]], e)
                # Delaunay test: opposite angles adding up to more than 180 degrees.
                angles = np.arccos(np.clip([widest(p, q, r), widest(p, q, s)], -1, 1)).sum()
                new = (min(r, s), max(r, s))
                if angles <= np.pi + 1e-6 or r == s or new in table or new in blocked:
                    continue
                triangles[ts[0]], triangles[ts[1]] = (p, s, r), (s, q, r)
                busy |= set(ts)
                flipped = True
            if not flipped:
                break
        if not changed:
            break
    return triangles


def _fair(mesh: Mesh, free: NDArray[np.int64]) -> Mesh:
    """Place new vertices so the patch continues the curvature around it (discrete thin plate)."""
    if len(free) == 0:
        return mesh
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu

    # Three rings of faces give the patch its surroundings.
    reached = np.zeros(len(mesh.vertices), bool)
    reached[free] = True
    for _ in range(3):
        reached[mesh.faces[reached[mesh.faces].any(axis=1)]] = True
    f = mesh.faces[reached[mesh.faces].all(axis=1)]
    ids, local = np.unique(f, return_inverse=True)
    local = local.reshape(-1, 3)
    i = np.concatenate([local[:, k] for k in (0, 1, 2, 1, 2, 0)])
    j = np.concatenate([local[:, k] for k in (1, 2, 0, 0, 1, 2)])
    link = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(ids), len(ids))).tocsr()
    link.data[:] = 1.0
    laplacian = diags(1 / np.asarray(link.sum(axis=1)).ravel()) @ link - diags(np.ones(len(ids)))
    unknown = np.isin(ids, free)
    # Only rows whose neighbourhood is complete say something about curvature.
    ring = np.asarray(link @ unknown.astype(float)).ravel() > 0
    rows = laplacian.tocsr()[ring | unknown]
    a, b = rows[:, unknown], rows[:, ~unknown]
    known = mesh.vertices[ids[~unknown]]
    solver = splu((a.T @ a).tocsc())
    vertices = mesh.vertices.copy()
    vertices[ids[unknown]] = solver.solve(-(a.T @ (b @ known)))
    return Mesh(vertices, mesh.faces)
