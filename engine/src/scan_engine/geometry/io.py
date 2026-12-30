"""STL reading and writing (binary and ASCII), and vertex welding.

STL is unindexed triangle soup: every triangle carries its own three corners. Nothing downstream
works until those corners are welded into shared vertices.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from .mesh import Mesh

Encoding = Literal["binary", "ascii"]

_BINARY_DTYPE = np.dtype([("normal", "<f4", 3), ("tri", "<f4", (3, 3)), ("attr", "<u2")])
_HEADER = 84


class StlError(ValueError):
    """The file isn't a readable STL. The message is safe to show to the user."""


@dataclass(slots=True)
class StlSoup:
    triangles: NDArray[np.float32]  # (F, 3, 3)
    encoding: Encoding


def detect_encoding(path: str | os.PathLike[str]) -> Encoding:
    """Decide by size, not by the word "solid": many binary exporters write "solid" in the header."""
    size = Path(path).stat().st_size
    with open(path, "rb") as f:
        head = f.read(1024)
    if len(head) >= _HEADER:
        count = int.from_bytes(head[80:84], "little")
        if size == _HEADER + 50 * count:
            return "binary"
    if head.lstrip()[:5].lower() == b"solid" and b"\0" not in head:
        return "ascii"
    if len(head) >= _HEADER and count > 0 and size > _HEADER + 50 * count:
        return "binary"  # trailing bytes after the declared triangles
    raise StlError("This file is not a valid STL, or it is cut short.")


def read_stl(path: str | os.PathLike[str]) -> StlSoup:
    encoding = detect_encoding(path)
    tris = _read_binary(path) if encoding == "binary" else _read_ascii(path)
    if len(tris) == 0:
        raise StlError("This STL contains no triangles.")
    if not np.isfinite(tris).all():
        raise StlError("This STL contains invalid (NaN or infinite) coordinates.")
    return StlSoup(tris, encoding)


def _read_binary(path: str | os.PathLike[str]) -> NDArray[np.float32]:
    with open(path, "rb") as f:
        f.seek(80)
        count = int.from_bytes(f.read(4), "little")
        data = np.fromfile(f, dtype=_BINARY_DTYPE, count=count)
    return data["tri"].copy()


def _read_ascii(path: str | os.PathLike[str]) -> NDArray[np.float32]:
    coords: list[bytes] = []
    with open(path, "rb") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4 and parts[0].lower() == b"vertex":
                coords.extend(parts[1:])
    if len(coords) % 9:
        raise StlError("This ASCII STL ends in the middle of a triangle.")
    try:
        return np.array(coords, dtype="S32").astype(np.float32).reshape(-1, 3, 3)
    except ValueError as e:
        raise StlError("This ASCII STL contains a coordinate that is not a number.") from e


def write_stl(
    path: str | os.PathLike[str], mesh: Mesh, encoding: Encoding = "binary", scale: float = 1.0
) -> None:
    write_stl_soup(path, (mesh.triangles * scale).astype(np.float32), encoding)


def write_stl_soup(
    path: str | os.PathLike[str],
    tris: NDArray[np.float32],
    encoding: Encoding = "binary",
    progress: Callable[[float], None] = lambda _p: None,
) -> None:
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    if encoding == "binary":
        rec = np.zeros(len(tris), dtype=_BINARY_DTYPE)
        rec["normal"], rec["tri"] = n, tris
        with open(path, "wb") as f:
            f.write(b"3D Scan Corrector".ljust(80, b" "))
            f.write(len(tris).to_bytes(4, "little"))
            rec.tofile(f)
        return
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("solid scan\n")
        # Nine digits restore a 32-bit number exactly, so shared corners stay equal.
        corner = "  vertex %.9g %.9g %.9g\n"
        facet = "facet normal %.6e %.6e %.6e\n outer loop\n" + 3 * corner + " endloop\nendfacet\n"
        numbers = np.concatenate([n, tris.reshape(-1, 9)], axis=1)
        for start in range(0, len(numbers), 50_000):
            block = numbers[start : start + 50_000]
            f.write((facet * len(block)) % tuple(block.ravel().tolist()))
            progress(start / len(numbers))
        f.write("endsolid scan\n")


def weld(triangles: NDArray[np.floating], tolerance: float = 0.0) -> Mesh:
    """Merge coincident corners. Faces are kept even if they become degenerate, so callers can count them.

    Exact duplicates merge first. With a tolerance, remaining vertices closer than it merge too
    (transitively), which grid snapping alone would miss across cell borders.
    """
    pts = np.ascontiguousarray(triangles, dtype=np.float32).reshape(-1, 3) + 0.0  # -0.0 becomes 0.0
    verts, inverse = _unique_rows(pts)
    vertices = verts.astype(np.float64)
    if tolerance > 0 and len(vertices) > 1:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        pairs = cKDTree(vertices).query_pairs(tolerance, output_type="ndarray")
        if len(pairs):
            n = len(vertices)
            graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
            count, label = connected_components(graph, directed=False)
            size = np.bincount(label, minlength=count)
            vertices = np.column_stack(
                [np.bincount(label, weights=vertices[:, k], minlength=count) / size for k in range(3)]
            )
            inverse = label[inverse]
    return Mesh(vertices, inverse.reshape(-1, 3).astype(np.int32))


def _unique_rows(pts: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """np.unique(axis=0) for float32 triples, about 10x faster on tens of millions of rows."""
    bits = pts.view(np.uint32).astype(np.uint64)
    key = (bits[:, 0] << np.uint64(32)) | bits[:, 1]
    order = np.lexsort((bits[:, 2], key))
    k, z = key[order], bits[order, 2]
    new = np.empty(len(pts), dtype=bool)
    new[0] = True
    new[1:] = (k[1:] != k[:-1]) | (z[1:] != z[:-1])
    inverse = np.empty(len(pts), dtype=np.int64)
    inverse[order] = np.cumsum(new) - 1
    return pts[order[new]], inverse
