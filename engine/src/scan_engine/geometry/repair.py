"""Makes a mesh printable: one closed surface without crossings.

This is the only place that imports the GPL/AGPL libraries (PyMeshLab, PyMeshFix).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .holes import fill_holes
from .mesh import Mesh
from .topology import analyse, collapsed, components, edges_of, non_manifold_vertices

MOST_LOST = 0.001  # crumbs may go, a finger may not


def crossing_faces(mesh: Mesh) -> NDArray[np.bool_]:
    """Faces that pass through other faces."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    ms.compute_selection_by_self_intersections_per_face()
    return np.asarray(ms.current_mesh().face_selection_array(), dtype=bool)


def simplify_carefully(mesh: Mesh, triangles: int) -> Mesh:
    """Slow, but a closed surface stays closed and without shared edges however far it goes."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=triangles, preservetopology=True, preservenormal=True, preserveboundary=True
    )
    small = ms.current_mesh()
    return Mesh(small.vertex_matrix(), small.face_matrix())


@dataclass(slots=True)
class Repaired:
    mesh: Mesh
    holes_filled: int
    crossings_fixed: int
    crossings_left: int
    closed: bool  # watertight, consistently wound, one piece, no pinched points
    lost: float  # share of the surface in pieces that came loose and were dropped

    @property
    def printable(self) -> bool:
        return self.closed and self.crossings_left == 0 and self.lost < MOST_LOST


def _grow(mesh: Mesh, faces: NDArray[np.bool_], rings: int) -> NDArray[np.bool_]:
    for _ in range(rings):
        touched = np.zeros(len(mesh.vertices), bool)
        touched[mesh.faces[faces]] = True
        faces = touched[mesh.faces].any(axis=1)
    return faces


def _main_piece(mesh: Mesh) -> tuple[Mesh, float]:
    """The largest piece, and the share of the surface in the others."""
    count, label = components(mesh)
    if count <= 1:
        return mesh, 0.0
    area = np.linalg.norm(mesh.face_cross(), axis=1)
    return mesh.submesh(label == 0), float(area[label != 0].sum() / max(float(area.sum()), 1e-20))


def _drop_bad_edges(mesh: Mesh) -> Mesh:
    """Remove faces around edges that more than two faces share or that disagree about direction."""
    mesh = mesh.submesh(~collapsed(mesh.faces))
    for _ in range(5):
        edges = edges_of(mesh.faces)
        bad = edges.ends[edges.non_manifold | edges.inconsistent]
        if len(bad) == 0:
            break
        marked = np.zeros(len(mesh.vertices), bool)
        marked[bad] = True
        mesh = mesh.submesh(marked[mesh.faces].sum(axis=1) < 2)
    return mesh


def repair(mesh: Mesh, progress: Callable[[float, str], None] = lambda _p, _m: None) -> Repaired:
    """Close holes and replace crossing triangles with a smooth patch. The rest stays untouched."""
    progress(0.0, "Closing holes")
    mesh, lost = _main_piece(_drop_bad_edges(mesh))
    mesh, holes = fill_holes(mesh)
    progress(0.1, "Looking for surfaces that cross")
    crossing = crossing_faces(mesh)
    found = int(crossing.sum())
    for attempt in range(5):
        if not crossing.any():
            break
        progress(0.45 + 0.05 * attempt, "Untangling crossing surfaces")
        centres = mesh.vertices[mesh.faces[crossing]].mean(axis=1)
        mesh, more = _main_piece(mesh.submesh(~_grow(mesh, crossing, 1 + attempt)))
        lost += more
        mesh, _ = fill_holes(mesh)
        crossing = crossing_near(mesh, centres, 15.0 + 5 * attempt)
    progress(0.7, "Checking the result")
    # The rest was checked above and hasn't changed since, so the checks around the patches are enough.
    left = int(crossing.sum())
    state = analyse(mesh)
    closed = state.watertight and state.components == 1 and not state.inside_out
    progress(0.9, "Checking the result")
    return Repaired(mesh, holes, found, left, closed and non_manifold_vertices(mesh) == 0, lost)


def relax_crossings(mesh: Mesh, near: NDArray[np.float64]) -> Mesh:
    """Evens out the surface where it runs through itself, without opening it.

    Made for the slivers that are left where two solids were joined. `near` are places to look at.
    """
    from scipy.sparse import coo_matrix

    crossing = crossing_near(mesh, near, 6.0)
    vertices = mesh.vertices.copy()
    for attempt in range(12):
        if not crossing.any():
            break
        around = _grow(mesh, crossing, 6 + attempt)
        i, j = mesh.faces[around].ravel(), np.roll(mesh.faces[around], -1, axis=1).ravel()
        used, place = np.unique(np.r_[i, j], return_inverse=True)
        a, b = place[: len(i)], place[len(i) :]
        links = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a]))).tocsr()
        links.data[:] = 1
        count = np.asarray(links.sum(axis=1)).ravel()[:, None]
        moving = np.isin(used, np.unique(mesh.faces[_grow(mesh, crossing, 1 + attempt // 2)]))[:, None]
        points = vertices[used]
        for _ in range(5 + 5 * attempt):
            points = np.where(moving, 0.5 * points + 0.5 * (links @ points) / count, points)
        vertices[used] = points
        mesh = Mesh(vertices.copy(), mesh.faces)
        crossing = crossing_near(mesh, points, 6.0)
    return mesh


def crosses_after(mesh: Mesh, moved: NDArray[np.bool_], reach: float = 6.0) -> bool:
    """Whether points that were moved made the surface run through itself. It didn't before."""
    if not moved.any():
        return False
    # A long triangle can cross something that is far from all of its corners.
    corners = mesh.vertices[mesh.faces[moved[mesh.faces].any(axis=1)]]
    if len(corners):
        reach = max(reach, float(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max()))
    cells = np.unique(np.floor(mesh.vertices[moved] / 2.0).astype(np.int64), axis=0)
    return bool(crossing_near(mesh, 2.0 * cells + 1.0, reach + 2.0).any())


def crossing_near(mesh: Mesh, points: NDArray[np.float64], reach: float) -> NDArray[np.bool_]:
    """Repeat the crossing check only around places that were changed."""
    from scipy.spatial import cKDTree

    distance, _ = cKDTree(points).query(mesh.vertices, distance_upper_bound=reach, workers=-1)
    near = np.isfinite(distance)[mesh.faces].any(axis=1)
    out = np.zeros(len(mesh.faces), bool)
    out[np.flatnonzero(near)] = crossing_faces(mesh.submesh(near))
    return out
