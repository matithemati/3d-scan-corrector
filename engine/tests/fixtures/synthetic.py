"""Synthetic body and face scans with known ground truth.

A person is built as a smooth union of simple solids and meshed with marching cubes. Defect helpers
then reproduce what real scanners export, including the two traps found in the real sample: a scan
that is upside down, and a floor fused to the feet that still passes a watertight check.

Clean ground truth: millimetres, Y up, facing +Z, soles at y=0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import igl
import numpy as np
from numpy.typing import NDArray

from scan_engine.geometry.mesh import Mesh

Arr = NDArray[np.float64]

# name: (centre, radii) for the head's features; the centre's outermost point is the landmark.
HEIGHT = 1700.0
LANDMARKS: dict[str, tuple[float, float, float]] = {
    "nose_tip": (0.0, 1575.0, 118.0),
    "chin": (0.0, 1500.0, 88.0),
    "ear_left": (84.0, 1580.0, 0.0),
    "ear_right": (-84.0, 1580.0, 0.0),
    "crown": (0.0, 1700.0, 0.0),
}


@dataclass(slots=True)
class FaceShape:
    """Known proportions, so tests can distort a face and check it is recovered."""

    nose_length: float = 30.0
    nose_width: float = 13.0
    jaw_width: float = 52.0


@dataclass(slots=True)
class ScanSpec:
    face: FaceShape = field(default_factory=FaceShape)
    floor: bool = False


def _ellipsoid(p: Arr, c: tuple[float, ...], r: tuple[float, ...]) -> Arr:
    q = (p - np.array(c)) / np.array(r)
    k = np.linalg.norm(q, axis=1)
    return (k - 1.0) * min(r)


def _capsule(p: Arr, a: tuple[float, ...], b: tuple[float, ...], r: float) -> Arr:
    pa, ba = p - np.array(a), np.array(b) - np.array(a)
    h = np.clip(pa @ ba / (ba @ ba), 0, 1)
    return np.linalg.norm(pa - h[:, None] * ba, axis=1) - r


def _union(a: Arr, b: Arr, k: float) -> Arr:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _head(p: Arr, f: FaceShape) -> Arr:
    d = _ellipsoid(p, (0, 1605, 0), (78, 95, 95))
    d = _union(d, _ellipsoid(p, (0, 1540, 30), (f.jaw_width, 45, 58)), 25)
    d = _union(d, _ellipsoid(p, (0, 1580, 88), (f.nose_width, 22, f.nose_length)), 8)
    d = _union(d, _ellipsoid(p, (0, 1618, 84), (45, 8, 12)), 8)  # brow
    for s in (-1, 1):
        d = _union(d, _ellipsoid(p, (s * 78, 1580, 0), (8, 28, 16)), 4)  # ears
        d = -_union(-d, _ellipsoid(p, (s * 28, 1598, 98), (15, 9, 14)), 6)  # eye sockets
    return d


def _body(p: Arr) -> Arr:
    d = _capsule(p, (0, 1400, -5), (0, 1530, 0), 48)
    d = _union(d, _ellipsoid(p, (0, 1200, 0), (170, 260, 105)), 40)
    d = _union(d, _ellipsoid(p, (0, 930, 0), (155, 130, 105)), 40)
    for s in (-1, 1):
        d = _union(d, _capsule(p, (s * 150, 1380, 0), (s * 260, 880, 20), 40), 25)
        d = _union(d, _capsule(p, (s * 85, 900, 0), (s * 95, 70, 0), 62), 25)
        d = _union(d, _ellipsoid(p, (s * 95, 35, 40), (45, 35, 110)), 15)
    return d


def _floor(p: Arr) -> Arr:
    """A flat disc with a domed underside, as Poisson meshing leaves when it closes an open floor."""
    r = np.hypot(p[:, 0], p[:, 2])
    dome = -180 * np.sqrt(np.clip(1 - (r / 520) ** 2, 0, 1))
    return np.maximum.reduce([p[:, 1] - 6, dome - p[:, 1], r - 520])


def _mesh_field(fn, lo: Arr, hi: Arr, step: float) -> Mesh:
    axes = [np.arange(lo[k], hi[k] + step, step) for k in range(3)]
    nx, ny, nz = map(len, axes)
    zz, yy, xx = np.meshgrid(axes[2], axes[1], axes[0], indexing="ij")
    grid = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    v, f, *_ = igl.marching_cubes(fn(grid), grid, nx, ny, nz, 0.0)
    m = Mesh(v, f)
    return m if m.volume() > 0 else Mesh(m.vertices, m.faces[:, ::-1])


@cache
def body_scan(floor: bool = False, step: float = 12.0, jaw_width: float = 52.0) -> Mesh:
    face = FaceShape(jaw_width=jaw_width)

    def fn(p: Arr) -> Arr:
        d = _union(_body(p), _head(p, face), 20)
        return np.minimum(d, _floor(p)) if floor else d

    lo = np.array([-560.0, -200, -560]) if floor else np.array([-330.0, -20, -150])
    hi = np.array([560.0, 1730, 560]) if floor else np.array([330.0, 1730, 180])
    return _mesh_field(fn, lo, hi, step)


def face_scan(face: FaceShape | None = None, step: float = 4.0) -> Mesh:
    """Higher-detail open scan: the front of the head and neck, cut off cleanly at the back."""
    shape = face or FaceShape()
    m = _mesh_field(
        lambda p: _union(_body(p), _head(p, shape), 20),
        np.array([-110.0, 1420, -120]),
        np.array([110.0, 1720, 140]),
        step,
    )
    c = m.triangles.mean(axis=1)
    return m.submesh((c[:, 2] > -20) & (c[:, 1] > 1428))


# ---- defects -------------------------------------------------------------------------------------


def soup(mesh: Mesh) -> NDArray[np.float32]:
    """Unindexed triangles with every vertex repeated, exactly as STL stores them."""
    return mesh.triangles.astype(np.float32)


def transform(scale: float = 1.0, euler_deg=(0.0, 0.0, 0.0), offset=(0.0, 0.0, 0.0)) -> Arr:
    ax, ay, az = np.radians(euler_deg)
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = scale * rz @ ry @ rx
    m[:3, 3] = offset
    return m


UPSIDE_DOWN = transform(euler_deg=(180.0, 0.0, 0.0))  # how the real sample arrives


def add_islands(mesh: Mesh, count: int = 5, size: float = 6.0, seed: int = 0) -> Mesh:
    """Scatter small floating tetrahedra around the scan."""
    rng = np.random.default_rng(seed)
    lo, hi = mesh.bounds
    tet = np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], float) * size / 2
    tf = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    vs, fs, n = [mesh.vertices], [mesh.faces], len(mesh.vertices)
    for _ in range(count):
        side = rng.choice([-1.0, 1.0])
        x = (hi[0] + 40) if side > 0 else (lo[0] - 40)
        vs.append(tet + [x + side * rng.uniform(0, 30), rng.uniform(lo[1], hi[1]), rng.uniform(lo[2], hi[2])])
        fs.append(tf + n)
        n += 4
    return Mesh(np.vstack(vs), np.vstack(fs))


def punch_hole(mesh: Mesh, centre, radius: float) -> Mesh:
    c = mesh.triangles.mean(axis=1)
    return mesh.submesh(np.linalg.norm(c - np.asarray(centre), axis=1) > radius)


def jitter_soup(tris: NDArray[np.float32], amount: float, seed: int = 0) -> NDArray[np.float32]:
    """Move each corner independently, so exact matching fails and only tolerance welding works."""
    rng = np.random.default_rng(seed)
    return (tris + rng.uniform(-amount, amount, tris.shape)).astype(np.float32)
