"""Smaller triangles where a surface is about to get finer detail."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .align import vertex_normals
from .mesh import Mesh

MOST_BEND = 0.06  # of the length of the edge


def split_long_edges(mesh: Mesh, faces: NDArray[np.bool_], longest: float) -> Mesh:
    """Halves the edges of the chosen triangles that are longer than this.

    A closed surface stays closed, because both triangles at an edge are cut in the same place. The new points
    follow the curve of the surface instead of lying flat between the old ones, which keep their numbers.
    """
    f = mesh.faces.astype(np.int64)
    count = len(mesh.vertices)
    ends = np.stack([f, np.roll(f, -1, axis=1)], axis=2)  # edge k runs from corner k to the next one
    key = ends.min(axis=2) * count + ends.max(axis=2)
    asked = np.unique(key[faces])
    a, b = asked // count, asked % count
    asked = asked[np.linalg.norm(mesh.vertices[a] - mesh.vertices[b], axis=1) > longest]
    if not len(asked):
        return mesh
    place = np.minimum(np.searchsorted(asked, key), len(asked) - 1)
    cut = asked[place] == key
    middle = np.where(cut, count + place, -1)
    a, b = asked // count, asked % count
    along, normals = mesh.vertices[b] - mesh.vertices[a], vertex_normals(mesh)
    bend = np.einsum("ij,ij->i", along, normals[b])[:, None] * normals[b]
    bend -= np.einsum("ij,ij->i", along, normals[a])[:, None] * normals[a]
    # At a sharp edge the normals say little about the curve.
    most = MOST_BEND * np.linalg.norm(along, axis=1) / np.maximum(np.linalg.norm(bend, axis=1), 1e-12)
    bend *= np.minimum(most, 0.125)[:, None]
    vertices = np.concatenate([mesh.vertices, (mesh.vertices[a] + mesh.vertices[b]) / 2 + bend])
    number = cut.sum(axis=1)
    out = [f[number == 0]]

    def turned(chosen: NDArray[np.bool_], first: NDArray[np.integer]) -> tuple[NDArray[np.int64], ...]:
        """Corners and middles, turned so that corner `first` comes first."""
        order = (first[:, None] + np.arange(3)) % 3
        rows = np.arange(int(chosen.sum()))[:, None]
        return (*f[chosen][rows, order].T, *middle[chosen][rows, order].T)

    one = number == 1
    p, q, r, m, _, _ = turned(one, np.argmax(cut[one], axis=1))
    out += [np.stack([p, m, r], axis=1), np.stack([m, q, r], axis=1)]
    two = number == 2
    # The uncut edge comes last, so the cut ones meet at the second corner.
    p, q, r, m, n, _ = turned(two, (np.argmin(cut[two], axis=1) + 1) % 3)
    v = vertices
    short = np.linalg.norm(v[p] - v[n], axis=1) < np.linalg.norm(v[m] - v[r], axis=1)
    out.append(np.stack([m, q, n], axis=1))
    out.append(np.where(short[:, None], np.stack([p, m, n], axis=1), np.stack([p, m, r], axis=1)))
    out.append(np.where(short[:, None], np.stack([p, n, r], axis=1), np.stack([m, n, r], axis=1)))
    three = number == 3
    p, q, r, m, n, o = turned(three, np.zeros(int(three.sum()), int))
    out += [np.stack(t, axis=1) for t in ((p, m, o), (m, q, n), (o, n, r), (m, n, o))]
    return Mesh(vertices, np.concatenate(out).astype(np.int32))
