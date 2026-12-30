"""Deterministic CPU renders of a mesh, used for landmark detection, photo comparison and Claude.

Ray casting needs no GPU, window or OpenGL context, so results match in tests and on both platforms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from numpy.typing import NDArray

from ..geometry.mesh import Mesh


@dataclass(slots=True)
class Camera:
    """Pinhole or orthographic camera. World is Y-up; the camera looks from `eye` to `target`."""

    eye: NDArray[np.float64]
    target: NDArray[np.float64]
    width: int
    height: int
    focal_px: float | None = None  # perspective when set
    mm_per_px: float | None = None  # orthographic when set
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)
    centre: tuple[float, float] | None = None  # where the optical axis meets the image; None is the middle

    @property
    def middle(self) -> tuple[float, float]:
        return self.centre or (self.width / 2, self.height / 2)

    def window(self, box: tuple[float, float, float, float], step: float = 1.0) -> Camera:
        """The same camera, showing part of its image. `step` is how many old pixels a new one covers."""
        assert self.focal_px is not None
        x0, y0, x1, y1 = box
        cx, cy = self.middle
        return Camera(
            self.eye,
            self.target,
            max(1, round((x1 - x0) / step)),
            max(1, round((y1 - y0) / step)),
            focal_px=self.focal_px / step,
            up=self.up,
            centre=((cx - x0) / step, (cy - y0) / step),
        )

    def basis(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        fwd = np.asarray(self.target, float) - np.asarray(self.eye, float)
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.asarray(self.up, float))
        right /= np.linalg.norm(right)
        return right, np.cross(fwd, right), fwd  # image x, image y (down), depth

    def rays(self) -> NDArray[np.float32]:
        right, down, fwd = self.basis()
        cx, cy = self.middle
        x = np.arange(self.width) + 0.5 - cx
        y = np.arange(self.height) + 0.5 - cy
        gx, gy = np.meshgrid(x, y)
        out = np.empty((self.height, self.width, 6), dtype=np.float32)
        if self.focal_px is not None:
            out[..., :3] = self.eye
            out[..., 3:] = gx[..., None] * right / self.focal_px + gy[..., None] * down / self.focal_px + fwd
        elif self.mm_per_px is not None:
            s = self.mm_per_px
            out[..., :3] = np.asarray(self.eye) + gx[..., None] * right * s + gy[..., None] * down * s
            out[..., 3:] = fwd
        else:
            raise ValueError("Camera needs focal_px or mm_per_px")
        return out

    def project(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """World points to pixel coordinates."""
        right, down, fwd = self.basis()
        d = np.atleast_2d(points) - np.asarray(self.eye)
        x, y, z = d @ right, d @ down, d @ fwd
        if self.focal_px is not None:
            x, y = self.focal_px * x / z, self.focal_px * y / z
        else:
            assert self.mm_per_px is not None
            x, y = x / self.mm_per_px, y / self.mm_per_px
        cx, cy = self.middle
        return np.column_stack([x + cx, y + cy])


@dataclass(slots=True)
class Hit:
    mask: NDArray[np.bool_]  # (H, W)
    depth: NDArray[np.float32]  # distance along the view axis, inf where empty
    normal: NDArray[np.float32]  # (H, W, 3) world space, facing the camera
    points: NDArray[np.float32]  # (H, W, 3) world space, nan where empty
    face: NDArray[np.int64]  # triangle index, -1 where empty
    back: NDArray[np.bool_]  # True where the surface was seen from behind


class Renderer:
    """Holds the acceleration structure so many views of one mesh are cheap."""

    def __init__(self, mesh: Mesh) -> None:
        self._scene = EmbreeScene()
        # Embree reads these arrays in place, so they must live as long as the scene.
        self._buffers = mesh.vertices.astype(np.float32), mesh.faces.astype(np.int32)
        self._geometry = TriangleMesh(self._scene, *self._buffers)

    def shoot(
        self, origins: NDArray[np.floating], directions: NDArray[np.floating]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int64]]:
        """First hit along each ray: distance (inf if none), unit normal as wound, and triangle (-1)."""
        o = np.ascontiguousarray(origins, dtype=np.float32)
        d = np.ascontiguousarray(directions, dtype=np.float32)
        res = self._scene.run(o.copy(), d.copy(), query="INTERSECT", output=True)
        face = res["primID"].astype(np.int64)
        mask = face >= 0
        normal = res["Ng"].astype(np.float32)
        normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-20)
        normal[~mask] = 0
        return np.where(mask, res["tfar"], np.inf).astype(np.float32), normal, np.where(mask, face, -1)

    def cast(self, camera: Camera) -> Hit:
        rays = camera.rays()
        shape = rays.shape[:2]
        dirs = rays[..., 3:]
        flat_t, flat_normal, flat_face = self.shoot(rays[..., :3].reshape(-1, 3), dirs.reshape(-1, 3))
        t, normal, face = flat_t.reshape(shape), flat_normal.reshape(*shape, 3), flat_face.reshape(shape)
        mask = face >= 0
        back = mask & (np.einsum("...i,...i", normal, dirs) > 0)
        normal[back] *= -1
        points = np.full((*shape, 3), np.nan, dtype=np.float32)
        points[mask] = rays[..., :3][mask] + t[mask, None] * dirs[mask]
        return Hit(mask, t, normal, points, face, back)


# Light directions fixed to the camera (x right, y up, z towards the viewer) with their strength.
Lights = list[tuple[tuple[float, float, float], float]]
STUDIO: Lights = [((-0.45, 0.55, 0.70), 0.72), ((0.70, 0.10, 0.70), 0.26), ((0.0, 0.9, -0.2), 0.12)]


def shade_clay(
    hit: Hit, camera: Camera, background: int = 255, lights: Lights = STUDIO, ambient: float = 0.12
) -> NDArray[np.uint8]:
    """Matte clay look, by default with a soft key, fill and rim light."""
    right, down, fwd = camera.basis()
    n = hit.normal
    view = np.stack([n @ right, -(n @ down), -(n @ fwd)], axis=-1)  # x right, y up, z to viewer
    lum = np.full(hit.mask.shape, ambient, dtype=np.float32)
    for direction, power in lights:
        d = np.asarray(direction, dtype=np.float32)
        lum += power * np.clip(view @ (d / np.linalg.norm(d)), 0, None)
    colour = np.clip(lum, 0, 1)[..., None] ** (1 / 1.6) * np.array([226, 205, 190], dtype=np.float32)
    img = np.where(hit.mask[..., None], colour, float(background))
    return img.astype(np.uint8)


def shade_normals(hit: Hit, camera: Camera) -> NDArray[np.uint8]:
    right, down, fwd = camera.basis()
    n = hit.normal
    view = np.stack([n @ right, -(n @ down), -(n @ fwd)], axis=-1)
    return np.where(hit.mask[..., None], (view * 0.5 + 0.5) * 255, 255).astype(np.uint8)


def orthographic_view(
    lo: NDArray[np.float64], hi: NDArray[np.float64], yaw_deg: float, height_px: int, margin: float = 0.05
) -> Camera:
    """Orthographic camera framing a box. Yaw 0 looks at the front (+Z side), 90 at the +X side."""
    centre = (np.asarray(lo) + np.asarray(hi)) / 2
    size = np.asarray(hi) - np.asarray(lo)
    a = np.radians(yaw_deg)
    out = np.array([np.sin(a), 0.0, np.cos(a)])
    span = abs(np.cos(a)) * size[0] + abs(np.sin(a)) * size[2]
    mm = size[1] * (1 + 2 * margin) / height_px
    width = max(64, int(np.ceil(span * (1 + 2 * margin) / mm)))
    return Camera(centre + out * (np.linalg.norm(size) + 100), centre, width, height_px, mm_per_px=mm)
