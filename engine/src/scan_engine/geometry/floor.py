"""Finds a floor fused to the feet, removes it and closes the soles flat.

Scanners often capture the ground and close it into a slab. Such a mesh passes a watertight check
and is still wrong, so the floor is recognised by shape: a wide upward-facing surface near the bottom.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .cut import cap, keep_above, select
from .mesh import Mesh, Vec
from .topology import ISLAND_SHARE, components

MIN_AREA = 0.02  # of height squared; the tops of both feet together stay below 0.01
SOLE_BLEND_MM = 80.0  # height over which the ankle absorbs the floor's unevenness


@dataclass(slots=True)
class Floor:
    """Ground height as a quadratic in (x, z), because scanned floors tilt and bulge slightly."""

    centre: Vec
    size: float
    coefficients: Vec
    area: float
    noise: float  # typical distance of the scanned floor from the fitted one

    def height(self, x: Vec, z: Vec) -> Vec:
        return _basis((x - self.centre[0]) / self.size, (z - self.centre[1]) / self.size) @ self.coefficients


def _basis(u: Vec, v: Vec) -> Vec:
    return np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])


def find_floor(mesh: Mesh) -> Floor | None:
    """`mesh` must be upright. Works in any unit."""
    lo, hi = mesh.bounds
    height = float(hi[1] - lo[1])
    if height <= 0:
        return None
    cross = mesh.face_cross()
    double = np.linalg.norm(cross, axis=1)
    facing_up = cross[:, 1] > 0.9 * double
    centres = mesh.triangles[facing_up].mean(axis=1)
    area = double[facing_up] / 2
    low = centres[:, 1] < lo[1] + 0.25 * height
    centres, area = centres[low], area[low]
    if len(area) == 0:
        return None

    bin_size = height / 200
    level = ((centres[:, 1] - lo[1]) / bin_size).astype(int)
    per_level = np.bincount(level, weights=area, minlength=55)
    band = np.convolve(per_level, [1, 1, 1], "same")
    peak = int(np.argmax(band))
    if band[peak] < 0.5 * MIN_AREA * height**2:
        return None

    x, y, z = centres.T
    middle = np.array([np.median(x), np.median(z)])
    size = float(max(np.ptp(x), np.ptp(z)))
    basis = _basis((x - middle[0]) / size, (z - middle[1]) / size)
    fit = np.zeros(6)
    fit[0] = lo[1] + (peak + 0.5) * bin_size
    reach, noise = 3 * bin_size, bin_size
    for step in range(12):
        error = y - basis @ fit
        near = np.abs(error) < reach
        # Start with a plane; bending it too early lets it follow the feet.
        terms = 3 if step < 5 else 6
        w = np.sqrt(area[near])[:, None]
        solution = np.linalg.lstsq(basis[near, :terms] * w, y[near] * w[:, 0], rcond=1e-6)[0]
        fit = np.r_[solution, np.zeros(6 - terms)]
        noise = 1.4826 * float(np.median(np.abs(y[near] - basis[near] @ fit)))
        reach = float(np.clip(4 * noise, 0.6 * bin_size, 3 * bin_size))
    total = float(area[np.abs(y - basis @ fit) < reach].sum())
    if total < MIN_AREA * height**2:
        return None
    return Floor(middle, size, fit, total, noise)


def remove_floor(mesh: Mesh, floor: Floor) -> Mesh:
    """Cut the person off the ground, in millimetres, with flat soles at the ground's height at y=0."""
    # Just above the floor the scan rounds the corner between foot and ground, so cut a little higher.
    margin = float(np.clip(3 * floor.noise, 3.0, 10.0))
    x, y, z = mesh.vertices.T
    above, rim = keep_above(mesh, floor.height(x, z) + margin)
    if len(above.faces) == 0:
        raise ValueError("Nothing is left above the floor")

    # What the cut leaves of the floor are loose crumbs.
    _, label = components(above)
    keep = np.bincount(label) >= ISLAND_SHARE * np.bincount(label)[0]
    person, rim = select(above, keep[label], rim)
    closed = cap(person, rim)

    # Lower the cut to the ground and flatten it, fading out up the ankle.
    x, y, z = closed.vertices.T
    ground = floor.height(x, z)
    feet = np.unique(rim)
    base = float(np.mean(ground[feet])) if len(feet) else float(np.median(ground))
    over = y - ground - margin
    t = np.clip(over / SOLE_BLEND_MM, 0, 1)
    fade = t * t * (3 - 2 * t)
    y = fade * (y - base) + (1 - fade) * np.maximum(over, 0)
    y[feet] = 0.0
    return Mesh(np.column_stack([x, y, z]), closed.faces)


def drop_islands(mesh: Mesh) -> tuple[Mesh, int]:
    """Remove floating pieces. Returns the rest and how many pieces were dropped."""
    count, label = components(mesh)
    if count <= 1:
        return mesh, 0
    size: NDArray[np.int64] = np.bincount(label)
    keep = size >= ISLAND_SHARE * size[0]
    return mesh.submesh(keep[label]), int((~keep).sum())
