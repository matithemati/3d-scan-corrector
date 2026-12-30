"""Turns a raw scan into a clean one: millimetres, Y up, facing +Z, standing on y=0."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .floor import drop_islands, find_floor, remove_floor
from .mesh import Mesh, Vec
from .orient import MM_PER, Axis, Role, Unit, rotation
from .topology import collapsed


@dataclass(slots=True)
class Prepared:
    mesh: Mesh
    floor_found: bool
    floor_removed: bool
    islands_removed: int


def prepare(
    raw: Mesh, role: Role, up: Axis, facing: Axis, unit: Unit, correction: float, floor: bool, islands: bool
) -> Prepared:
    pose = rotation(up, facing)
    pose[:3, :3] *= MM_PER[unit] * correction
    mesh = raw.submesh(~collapsed(raw.faces)).transformed(pose)
    dropped = 0
    if islands:
        mesh, dropped = drop_islands(mesh)
    found = find_floor(mesh) if role == "body" else None
    if found and floor:
        mesh = remove_floor(mesh, found)
    lo, hi = mesh.bounds
    shift = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    return Prepared(Mesh(mesh.vertices - shift, mesh.faces), bool(found), bool(found and floor), dropped)


def view_proxy(mesh: Mesh, triangles: int = 500_000) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    """Lighter copy for the screen. The full mesh stays in the engine."""
    if len(mesh.faces) <= triangles:
        return mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32)
    import fast_simplification

    v, f = fast_simplification.simplify(
        mesh.vertices.astype(np.float32), mesh.faces, target_reduction=1 - triangles / len(mesh.faces)
    )
    return v.astype(np.float32), f.astype(np.uint32)


def median_edge(mesh: Mesh) -> float:
    f = mesh.faces[:: max(1, len(mesh.faces) // 200_000)]
    v: Vec = mesh.vertices
    return float(np.median(np.linalg.norm(v[f[:, 0]] - v[f[:, 1]], axis=1))) if len(f) else 0.0


def focused_proxy(
    mesh: Mesh, centre: Vec, radius: float, feet: float = 0.0, hands: list[tuple[Vec, float]] | None = None
) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    """Screen copy that keeps the head sharp and simplifies the rest. What lies below `feet`
    and around each of the `hands` (middle and radius) stays sharp as well."""
    near = (np.linalg.norm(mesh.vertices - centre, axis=1) < radius)[mesh.faces]
    # Both parts keep the faces between them, which hides the hairline gap that simplifying leaves.
    head_v, head_f = view_proxy(mesh.submesh(near.any(axis=1)), 600_000)
    rest = ~near.all(axis=1)
    if not rest.any():
        return head_v, head_f
    parts = [(head_v, head_f)]
    low = (mesh.vertices[:, 1] < feet)[mesh.faces]
    if low.any():
        parts.append(view_proxy(mesh.submesh(low.any(axis=1)), 200_000))
        rest &= ~low.all(axis=1)
    for middle, reach in hands or []:
        close = (np.linalg.norm(mesh.vertices - middle, axis=1) < reach)[mesh.faces]
        mine = close.any(axis=1) & rest
        if mine.any():
            parts.append(view_proxy(mesh.submesh(mine), 200_000))
            rest &= ~close.all(axis=1)
    parts.append(view_proxy(mesh.submesh(rest), 350_000))
    starts = np.cumsum([0, *(len(v) for v, _ in parts[:-1])])
    faces = [f + np.uint32(start) for (_, f), start in zip(parts, starts, strict=True)]
    return np.concatenate([v for v, _ in parts]), np.concatenate(faces)
