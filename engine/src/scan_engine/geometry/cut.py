"""Cutting a mesh along the ground and closing the cut."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .mesh import Mesh


def split(mesh: Mesh, s: NDArray[np.float64]) -> tuple[Mesh, NDArray[np.bool_], int, NDArray[np.int64]]:
    """Divide faces along the line where a value given per vertex changes sign.

    Returns the mesh with those faces divided exactly, which faces are on the positive side, the number
    of the first new vertex, and the directed edges of the positive side along the cut. The surface
    itself is unchanged, so an intact mesh stays intact.
    """
    s = np.where(s == 0, 1e-9, s)  # no vertex sits on the cut, so there are no special cases
    up = s > 0
    n_up = up[mesh.faces].sum(axis=1)

    def crossing(count: int) -> NDArray[np.int64]:
        """Faces with `count` vertices above, rotated so the odd one out comes first."""
        f = mesh.faces[n_up == count].astype(np.int64)
        odd = up[f] if count == 1 else ~up[f]
        k = np.argmax(odd, axis=1)
        return np.column_stack([np.take_along_axis(f, ((k + i) % 3)[:, None], 1)[:, 0] for i in range(3)])

    one, two = crossing(1), crossing(2)
    # The same mesh edge must give the same new vertex from both of its faces.
    ends = np.concatenate([one[:, [0, 1]], one[:, [0, 2]], two[:, [0, 1]], two[:, [0, 2]]])
    pairs, index = np.unique(np.sort(ends, axis=1), axis=0, return_inverse=True)
    a, b = pairs[:, 0], pairs[:, 1]
    # Staying clear of the ends avoids needle triangles where the cut passes next to a vertex.
    t = np.clip(s[a] / (s[a] - s[b]), 0.02, 0.98)[:, None]
    fresh = mesh.vertices[a] * (1 - t) + mesh.vertices[b] * t
    index = index.ravel() + len(mesh.vertices)
    i1, i2, j1, j2 = np.split(index, np.cumsum([len(one), len(one), len(two)]))

    def corner(f: NDArray[np.int64], p: NDArray[np.int64], q: NDArray[np.int64]) -> NDArray[np.int64]:
        return np.column_stack([f[:, 0], p, q])

    def rest(f: NDArray[np.int64], p: NDArray[np.int64], q: NDArray[np.int64]) -> NDArray[np.int64]:
        return np.concatenate([np.column_stack([f[:, 1], f[:, 2], q]), np.column_stack([f[:, 1], q, p])])

    positive: list[NDArray[Any]] = [mesh.faces[n_up == 3], corner(one, i1, i2), rest(two, j1, j2)]
    negative: list[NDArray[Any]] = [mesh.faces[n_up == 0], corner(two, j1, j2), rest(one, i1, i2)]
    faces = np.concatenate([*positive, *negative]).astype(np.int32)
    side = np.arange(len(faces)) < sum(len(part) for part in positive)
    rim = np.concatenate([np.column_stack([i1, i2]), np.column_stack([j2, j1])])
    return Mesh(np.concatenate([mesh.vertices, fresh]), faces), side, len(mesh.vertices), rim


def select(mesh: Mesh, faces: NDArray[np.bool_], edges: NDArray[np.int64]) -> tuple[Mesh, NDArray[np.int64]]:
    """Keep some faces, renumbering `edges` with them and dropping edges that lost a vertex."""
    used = np.zeros(len(mesh.vertices), bool)
    used[mesh.faces[faces]] = True
    remap = np.cumsum(used) - 1
    return mesh.submesh(faces), remap[edges[used[edges].all(axis=1)]]


def keep_above(mesh: Mesh, level: float | NDArray[np.float64]) -> tuple[Mesh, NDArray[np.int64]]:
    """Remove everything below a height, given once or per vertex for an uneven ground.

    Returns the rest and its directed edges along the cut.
    """
    ground = np.broadcast_to(np.asarray(level, dtype=np.float64), len(mesh.vertices))
    divided, above, first_new, rim = split(mesh, mesh.vertices[:, 1] - ground)
    if np.ndim(level) == 0:
        divided.vertices[first_new:, 1] = float(level)
    return select(divided, above, rim)


def chain(rim: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Join directed edges into closed loops. Open chains, which come from holes in the scan, are skipped."""
    following: dict[int, list[int]] = {}
    for a, b in rim.tolist():
        following.setdefault(a, []).append(b)
    loops = []
    while following:
        start = next(iter(following))
        loop, at = [start], start
        while at in following:
            nexts = following[at]
            to = nexts.pop()
            if not nexts:
                del following[at]
            if to == start:
                if len(loop) >= 3:
                    loops.append(np.array(loop))
                break
            loop.append(to)
            at = to
    return loops


def _area(polygon: NDArray[np.float64]) -> float:
    x, y = (polygon - polygon[0]).T
    return float(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def cap(mesh: Mesh, rim: NDArray[np.int64]) -> Mesh:
    """Close the cut from below with flat triangles, using the existing rim vertices."""
    import manifold3d

    loops = chain(rim)
    if not loops:
        return mesh
    polygons = [mesh.vertices[loop][:, [0, 2]] for loop in loops]
    # The triangulator wants outer loops counter-clockwise and holes clockwise. The largest is an outer one.
    if max((_area(p) for p in polygons), key=abs) < 0:
        loops = [loop[::-1] for loop in loops]
        polygons = [p[::-1] for p in polygons]
    flat = manifold3d.triangulate(polygons)
    ids = np.concatenate(loops)
    tris = ids[np.asarray(flat, dtype=np.int64)]
    # Match the winding of the surface: a cap edge must run opposite to the rim edge it closes.
    directed = set(map(tuple, rim.tolist()))
    same = sum((a, b) in directed or (b, c) in directed or (c, a) in directed for a, b, c in tris.tolist())
    against = sum((b, a) in directed or (c, b) in directed or (a, c) in directed for a, b, c in tris.tolist())
    if same > against:
        tris = tris[:, ::-1]
    return Mesh(mesh.vertices, np.concatenate([mesh.faces, tris.astype(np.int32)]))
