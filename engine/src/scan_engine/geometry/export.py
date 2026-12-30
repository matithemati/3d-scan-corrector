"""Prepares a finished model for printing: emphasise the face, simplify, check, resize and write.

Everything that changes the shape happens at life size in millimetres. Resizing comes last, so one set
of tolerances works for a miniature and for a statue.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .align import vertex_normals
from .io import Encoding, weld, write_stl_soup
from .mesh import Mesh, Vec
from .prepare import median_edge
from .repair import repair, simplify_carefully
from .topology import analyse, collapsed

FINE_MM, COARSE_MM = 0.8, 4.0  # facial detail is what lies between these sizes; finer is scanner noise
LOST_MM = 15.0  # a point further than this from the simplified surface belonged to a part that is gone
MOST_MM = 1.5  # emphasis never moves a point further than this
Z_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # slicers stand models on XY; the face points to -Y


class ExportError(ValueError):
    """The model can't be exported like this. The message is shown to the user."""


def face_weight(points: Vec, centre: Vec, seam: Vec) -> Vec:
    """1 well inside the seam around the face, falling to 0 at the seam and everywhere outside it."""
    rays = seam - centre
    reach = np.linalg.norm(rays, axis=1)
    forward = (rays / reach[:, None]).mean(axis=0)
    forward /= np.linalg.norm(forward)
    across = np.cross([0.0, 1.0, 0.0], forward)
    across /= np.linalg.norm(across)
    axes = np.stack([across, np.cross(forward, across), forward])

    def polar(v: Vec) -> tuple[Vec, Vec, Vec]:
        x, y, z = (v @ axes.T).T
        return np.arctan2(np.hypot(x, y), z), np.arctan2(y, x), np.sqrt(x * x + y * y + z * z)

    limit, around, _ = polar(rays)
    order = np.argsort(around)
    away, position, r = polar(points - centre)
    inside = (np.interp(position, around[order], limit[order], period=2 * np.pi) - away) * r
    inside = np.where(r < 1.6 * np.median(reach), inside, 0.0)
    t = np.clip((inside - 2) / 13, 0, 1)
    return np.asarray(t * t * (3 - 2 * t))


def emphasise_face(mesh: Mesh, centre: Vec, seam: Vec, amount: float) -> Mesh:
    """Deepen creases and raise ridges, so they survive shrinking. `amount` 1 doubles them."""
    from scipy.sparse import coo_matrix, diags, identity

    weight = face_weight(mesh.vertices, centre, seam)
    near = np.zeros(len(mesh.vertices), bool)
    near[mesh.faces[(weight[mesh.faces] > 0).any(axis=1)]] = True
    if amount <= 0 or not near.any():
        return mesh
    part = np.flatnonzero(near)
    faces = (np.cumsum(near) - 1)[mesh.faces[near[mesh.faces].all(axis=1)]]
    points = mesh.vertices[part]
    n = len(points)
    i, j = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    links = coo_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n)).tocsr()
    links.data[:] = 1.0
    count = np.asarray(links.sum(axis=1)).ravel()
    spread = 0.5 * identity(n) + 0.5 * diags(1 / np.maximum(count, 1)) @ links
    edge = median_edge(Mesh(points, faces.astype(np.int32)))
    blurred, done, levels = points, 0, []
    for size in (FINE_MM, COARSE_MM):
        steps = max(1, round(4 * (size / edge) ** 2))  # each step spreads by half an edge length
        for _ in range(steps - done):
            blurred = spread @ blurred
        done = steps
        levels.append(blurred)
    normals = vertex_normals(mesh)[part]
    relief = np.einsum("ij,ij->i", levels[0] - levels[1], normals)
    vertices = mesh.vertices.copy()
    vertices[part] += (np.clip(amount * relief, -MOST_MM, MOST_MM) * weight[part])[:, None] * normals
    return Mesh(vertices, mesh.faces)


def simplify(mesh: Mesh, triangles: int) -> Mesh:
    import fast_simplification

    if triangles >= len(mesh.faces):
        return mesh
    v, f = fast_simplification.simplify(
        mesh.vertices, mesh.faces, target_reduction=1 - triangles / len(mesh.faces)
    )
    return Mesh(v, f)


def deviation(original: Mesh, changed: Mesh, samples: int = 100_000) -> tuple[float, float]:
    """How far the original surface is from the changed one: 99% of it is closer than this, and the most."""
    import igl

    points = original.vertices[:: max(1, len(original.vertices) // samples)]
    squared = igl.point_mesh_squared_distance(points, changed.vertices, changed.faces)[0]
    return float(np.sqrt(np.quantile(squared, 0.99))), float(np.sqrt(squared.max()))


def wall_thickness(mesh: Mesh, rays: Any, points: NDArray[np.floating]) -> NDArray[np.float32]:
    """How thick the solid is below each point, in mm. `rays` is a renderer of `mesh`."""
    from scipy.spatial import cKDTree

    # Screen copies are off by a fraction of a millimetre, so start from the exact surface.
    nearest = cKDTree(mesh.vertices).query(points, workers=-1)[1]
    normals = vertex_normals(mesh)[nearest]
    origins = mesh.vertices[nearest] - 1e-3 * normals
    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0, 0]], [[0.0, 1, 0]])
    u = np.cross(normals, helper)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-20)
    w = np.cross(normals, u)
    # One ray can slip along a crease or out through a pore; the median of a narrow cone does not.
    found = []
    for k in range(7):
        side = 0.0 if k == 0 else 0.35
        a = k * np.pi / 3
        d = -normals + side * (np.cos(a) * u + np.sin(a) * w)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-20)
        found.append(rays.shoot(origins, d)[0])
    return np.asarray(np.median(found, axis=0), dtype=np.float32)


@dataclass(slots=True)
class Prepared:
    mesh: Mesh  # life size, Y up
    deviation: float  # mm at life size, from simplifying only


def prepare_export(
    mesh: Mesh,
    triangles: int | None,
    detail: float,
    centre: Vec,
    seam: Vec,
    progress: Callable[[float, str], None],
) -> Prepared:
    """`mesh` must already be printable. The result is too, or this raises."""
    full = mesh
    if detail > 0:
        progress(0.0, "Emphasising facial detail")
        full = emphasise_face(mesh, centre, seam, detail)
    if triangles is None or triangles >= len(mesh.faces):
        if full is mesh:
            return Prepared(mesh, 0.0)
        done = repair(full, lambda p, m: progress(0.1 + 0.9 * p, m))
        if not done.printable:
            raise ExportError("The facial detail is too strong for this model. Choose less of it.")
        return Prepared(done.mesh, 0.0)
    # The fast way damages a few edges now and then. Usually they can be mended; if not, take the slow way.
    for start, share, way in ((0.1, 0.3, simplify), (0.4, 0.6, simplify_carefully)):
        progress(start, "Simplifying" if way is simplify else "Simplifying more carefully")
        lighter = way(full, triangles)
        middle = start + share / 2
        done = repair(lighter, lambda p, m, a=middle, b=share / 2: progress(a + 0.9 * b * p, m))  # type: ignore[misc]
        if done.printable:
            typical, most = deviation(full, done.mesh)
            if most < LOST_MM:
                return Prepared(done.mesh, typical)
    raise ExportError("Simplifying this far breaks the surface. Choose more triangles.")


def placed(mesh: Mesh, scale: float, z_up: bool) -> Mesh:
    """Resize and stand the model on the origin."""
    lo, hi = mesh.bounds
    vertices = (mesh.vertices - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) * scale
    return Mesh(vertices @ Z_UP.T if z_up else vertices, mesh.faces)


def check_closed(mesh: Mesh) -> None:
    """For formats that say themselves which triangles belong together."""
    state = analyse(mesh)
    if not state.watertight or state.components != 1:
        raise ExportError("The surface is not closed, so it can't be exported.")


def write_checked(path: Path, mesh: Mesh, encoding: Encoding, progress: Callable[[float, str], None]) -> int:
    """Write the file, after checking that its 32-bit numbers still describe one closed surface.

    Returns the number of triangles written.
    """
    progress(0.0, "Checking the file's precision")
    # Read it the way a slicer does: corners belong together only if they are exactly equal. Triangles too
    # small for that have shrunk to a line or a point and can go.
    welded = weld(mesh.triangles)
    welded = welded.submesh(~collapsed(welded.faces))
    state = analyse(welded)
    if not state.watertight or state.components != 1:
        raise ExportError("At this size the triangles are too small for an STL file. Choose fewer triangles.")
    progress(0.4, "Writing the file")
    write_stl_soup(
        path,
        welded.triangles.astype(np.float32),
        encoding,
        lambda p: progress(0.4 + 0.6 * p, "Writing the file"),
    )
    return len(welded.faces)
