"""Exercises every native library once. Run it on a packaged app to prove nothing is missing."""

from __future__ import annotations

import io
import time
import traceback
from collections.abc import Callable

import numpy as np

from .geometry.mesh import Mesh


def _sphere() -> Mesh:
    import igl

    x = np.linspace(-1.2, 1.2, 40)
    zz, yy, xx = np.meshgrid(x, x, x, indexing="ij")
    grid = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    v, f, *_ = igl.marching_cubes(np.linalg.norm(grid, axis=1) - 1, grid, 40, 40, 40, 0.0)
    m = Mesh(v, f)
    return m if m.volume() > 0 else Mesh(m.vertices, m.faces[:, ::-1])


def _render() -> None:
    from .vision.render import Renderer, orthographic_view

    m = _sphere()
    lo, hi = m.bounds
    hit = Renderer(m).cast(orthographic_view(lo, hi, 0, 200))
    assert hit.mask.any() and not hit.back.any()


def _repair() -> None:
    import manifold3d
    import pymeshfix
    import pymeshlab

    m = _sphere()
    holed = m.submesh(m.triangles.mean(axis=1)[:, 2] < 0.8)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(holed.vertices, holed.faces))
    ms.meshing_close_holes(maxholesize=500)
    fix = pymeshfix.MeshFix(holed.vertices, holed.faces)
    fix.repair()
    whole = manifold3d.Manifold(manifold3d.Mesh(m.vertices.astype(np.float32), m.faces.astype(np.uint32)))
    assert whole.status() == manifold3d.Error.NoError


def _deform() -> None:
    import cholespy
    import fast_simplification
    import robust_laplacian
    from scipy import sparse

    m = _sphere()
    lap, _ = robust_laplacian.mesh_laplacian(m.vertices, m.faces)
    a = (lap + 1e-3 * sparse.eye(lap.shape[0])).tocoo()
    solver = cholespy.CholeskySolverD(
        a.shape[0], a.row.astype(np.int32), a.col.astype(np.int32), a.data, cholespy.MatrixType.COO
    )
    x = np.zeros((a.shape[0], 1))
    solver.solve(np.ones((a.shape[0], 1)), x)
    assert np.isfinite(x).all()
    _, f = fast_simplification.simplify(m.vertices.astype(np.float32), m.faces, 0.5)
    assert len(f) < len(m.faces)


def _texture() -> None:
    import xatlas

    m = _sphere()
    _, _, uv = xatlas.parametrize(m.vertices.astype(np.float32), m.faces.astype(np.uint32))
    assert uv.min() >= 0


def _photos() -> None:
    import cv2
    import pillow_heif
    from PIL import Image

    pillow_heif.register_heif_opener()
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(buf, "HEIF")
    red = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    assert cv2.GaussianBlur(red, (0, 0), 2.0).shape == (64, 64, 3)


def _detect() -> None:
    from .vision.detect import detect_face, detect_hands, segment

    blank = np.full((256, 256, 3), 255, dtype=np.uint8)
    assert detect_face(blank) is None
    assert detect_hands(blank) == []
    assert segment(blank).shape == (256, 256, 6)


def _claude() -> None:
    import anthropic

    client = anthropic.Anthropic(api_key="not-a-key")
    assert client.default_headers["anthropic-version"] == "2026-10-21"


def _keychain() -> None:
    import keyring

    name = type(keyring.get_keyring()).__module__
    assert "fail" not in name and "null" not in name, name


CHECKS: dict[str, Callable[[], None]] = {
    "render": _render,
    "repair": _repair,
    "deform": _deform,
    "texture": _texture,
    "photos": _photos,
    "detect": _detect,
    "claude": _claude,
    "keychain": _keychain,
}


def run() -> int:
    failed = 0
    for name, check in CHECKS.items():
        t = time.perf_counter()
        try:
            check()
            print(f"ok    {name} ({time.perf_counter() - t:.1f}s)", flush=True)
        except Exception:
            failed += 1
            print(f"FAIL  {name}\n{traceback.format_exc()}", flush=True)
    return 1 if failed else 0
