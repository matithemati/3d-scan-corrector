"""Indexed triangle mesh used throughout the engine. Units are always millimetres after import."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Vec = NDArray[np.float64]
Faces = NDArray[np.int32]


@dataclass(slots=True)
class Mesh:
    vertices: Vec  # (V, 3) float64
    faces: Faces  # (F, 3) int32

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32).reshape(-1, 3)

    @property
    def bounds(self) -> tuple[Vec, Vec]:
        if len(self.vertices) == 0:
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def triangles(self) -> Vec:
        return self.vertices[self.faces]

    def face_cross(self) -> Vec:
        """Unnormalised face normals; length is twice the area."""
        v = self.vertices
        a = v[self.faces[:, 0]]
        return np.cross(v[self.faces[:, 1]] - a, v[self.faces[:, 2]] - a)

    def face_normals(self) -> Vec:
        c = self.face_cross()
        return c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-20)

    def volume(self) -> float:
        t = self.triangles
        return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)

    def transformed(self, matrix: Vec) -> Mesh:
        """Apply a 4x4 affine transform, flipping winding if it mirrors."""
        m = np.asarray(matrix, dtype=np.float64)
        mirrors = m[0, :3] @ np.cross(m[1, :3], m[2, :3]) < 0
        faces = self.faces[:, ::-1] if mirrors else self.faces
        return Mesh(self.vertices @ m[:3, :3].T + m[:3, 3], faces.copy())

    def submesh(self, face_mask: NDArray[np.bool_]) -> Mesh:
        """Keep the selected faces and drop vertices they no longer use."""
        faces = self.faces[face_mask]
        used = np.zeros(len(self.vertices), dtype=bool)
        used[faces] = True
        remap = np.cumsum(used, dtype=np.int64) - 1
        return Mesh(self.vertices[used], remap[faces].astype(np.int32))
