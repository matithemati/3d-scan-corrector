"""Finds everything that is wrong with a scan's surface. Written for meshes of several million faces."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .mesh import Mesh

Ints = NDArray[np.int64]


@dataclass(slots=True)
class Edges:
    """Each undirected edge once. Direction counts tell whether neighbouring faces agree on winding."""

    ends: Ints  # (E, 2), smaller vertex first
    count: Ints  # faces using the edge
    forward: Ints  # of those, how many run from ends[0] to ends[1]

    @property
    def boundary(self) -> NDArray[np.bool_]:
        return self.count == 1

    @property
    def non_manifold(self) -> NDArray[np.bool_]:
        return self.count > 2

    @property
    def inconsistent(self) -> NDArray[np.bool_]:
        return (self.count == 2) & (self.forward != 1)


def edges_of(faces: NDArray[np.integer]) -> Edges:
    f = faces.astype(np.uint64)
    start = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    end = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    keep = start != end
    start, end = start[keep], end[keep]
    # Vertex ids stay below 2^31, so an edge and its direction bit fit one 64-bit key.
    key = (np.minimum(start, end) << np.uint64(32)) | (np.maximum(start, end) << np.uint64(1))
    key |= (start < end).astype(np.uint64)
    key.sort()
    edge = key >> np.uint64(1)
    if len(edge) == 0:
        empty = np.zeros(0, np.int64)
        return Edges(np.zeros((0, 2), np.int64), empty, empty)
    first = np.flatnonzero(np.r_[True, edge[1:] != edge[:-1]])
    count = np.diff(np.r_[first, len(edge)])
    forward = np.add.reduceat((key & np.uint64(1)).astype(np.int64), first)
    unique = edge[first]
    ends = np.column_stack([unique >> np.uint64(31), unique & np.uint64(0x7FFFFFFF)]).astype(np.int64)
    return Edges(ends, count, forward)


def components(mesh: Mesh, edges: Edges | None = None) -> tuple[int, Ints]:
    """Connected pieces. Returns their number and a label per face, largest piece first."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = (edges or edges_of(mesh.faces)).ends
    n = len(mesh.vertices)
    graph = coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    _, by_vertex = connected_components(graph, directed=False)
    by_face = by_vertex[mesh.faces[:, 0]]
    size = np.bincount(by_face)
    order = np.argsort(-size, kind="stable")
    rank = np.empty(len(size), np.int64)
    rank[order] = np.arange(len(size))
    return int((size > 0).sum()), rank[by_face]


def boundary_loops(edges: Edges) -> int:
    """Number of separate open borders. Borders that touch at a vertex count as one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ends = edges.ends[edges.boundary]
    if len(ends) == 0:
        return 0
    ids, local = np.unique(ends, return_inverse=True)
    local = local.reshape(-1, 2)
    n = len(ids)
    graph = coo_matrix((np.ones(len(local), np.int8), (local[:, 0], local[:, 1])), shape=(n, n))
    return int(connected_components(graph, directed=False)[0])


def duplicate_faces(faces: NDArray[np.integer]) -> int:
    """Faces repeating the same three vertices, in any order."""
    f = np.sort(faces, axis=1).astype(np.uint64)
    # Hash to one key, then confirm on the few hits. Sorting full rows takes several times longer.
    with np.errstate(over="ignore"):
        key = f[:, 0] * np.uint64(0x9E3779B97F4A7C15)
        key ^= f[:, 1] * np.uint64(0xC2B2AE3D27D4EB4F)
        key += f[:, 2] * np.uint64(0x165667B19E3779F9)
    s = np.sort(key)
    repeated = np.unique(s[1:][s[1:] == s[:-1]])
    if len(repeated) == 0:
        return 0
    rows = f[np.isin(key, repeated)]
    return int(len(rows) - len(np.unique(rows, axis=0)))


@dataclass(slots=True)
class Topology:
    degenerate_faces: int
    duplicate_faces: int
    boundary_edges: int
    boundary_loops: int
    non_manifold_edges: int
    inconsistent_edges: int
    components: int
    small_components: int  # floating islands
    inside_out: bool
    watertight: bool


ISLAND_SHARE = 0.01  # pieces with less than 1% of the largest piece's faces are islands


def collapsed(faces: NDArray[np.integer]) -> NDArray[np.bool_]:
    """Faces that joining points has reduced to a line. Removing them leaves the surface unchanged."""
    a, b, c = faces.T
    return (a == b) | (b == c) | (c == a)


def analyse(mesh: Mesh) -> Topology:
    f = mesh.faces
    repeated = collapsed(f)
    edges = edges_of(f[~repeated])  # a collapsed face would make its healthy neighbours look faulty
    area2 = np.linalg.norm(mesh.face_cross(), axis=1)
    lo, hi = mesh.bounds
    tiny = 1e-14 * float(np.linalg.norm(hi - lo)) ** 2
    count, label = components(mesh, edges)
    size = np.bincount(label)
    open_edges = int(edges.boundary.sum())
    bad_edges = int(edges.non_manifold.sum())
    flipped = int(edges.inconsistent.sum())
    # Measured from the centre, an open shell still has a clear sign when it is mostly closed.
    centred = Mesh(mesh.vertices - (lo + hi) / 2, mesh.faces)
    return Topology(
        degenerate_faces=int((repeated | (area2 <= tiny)).sum()),
        duplicate_faces=duplicate_faces(f),
        boundary_edges=open_edges,
        boundary_loops=boundary_loops(edges),
        non_manifold_edges=bad_edges,
        inconsistent_edges=flipped,
        components=count,
        small_components=int((size[1:] < ISLAND_SHARE * size[0]).sum()),
        inside_out=open_edges == 0 and flipped == 0 and centred.volume() < 0,
        watertight=open_edges == 0 and bad_edges == 0 and flipped == 0,
    )


def non_manifold_vertices(mesh: Mesh) -> int:
    """Vertices where separate surfaces touch at a single point. Slow on large meshes."""
    import igl

    ok = np.asarray(igl.is_vertex_manifold(mesh.faces)).ravel()
    used = np.unique(mesh.faces)
    return int((~ok[used].astype(bool)).sum())
