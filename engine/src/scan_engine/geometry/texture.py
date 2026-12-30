"""Lays the surface out flat, paints it into an image, and writes files that can hold colours."""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .align import vertex_normals
from .mesh import Mesh, Vec

PIECE = 5_000  # triangles; the time to lay a piece out grows much faster than its size
MOST_TRIANGLES = 500_000
GAP = 4  # pixels between neighbours in the image, so that colours don't mix at a distance

Paint = Callable[[Vec, Vec], NDArray[np.uint8]]  # points and normals to colours


@dataclass(slots=True)
class Unwrapped:
    """The surface cut into flat pieces. Vertices along the cuts exist more than once."""

    source: NDArray[np.int64]  # the vertex of the mesh that each one is a copy of
    faces: NDArray[np.uint32]
    uv: Vec  # 0 to 1, from the top left corner of the image


def _pieces(centres: Vec, ids: NDArray[np.int64]) -> list[NDArray[np.int64]]:
    """Compact groups of neighbouring triangles."""
    if len(ids) <= PIECE:
        return [ids] if len(ids) else []
    axis = np.ptp(centres[ids], axis=0).argmax()
    order = ids[np.argsort(centres[ids, axis], kind="stable")]
    half = len(order) // 2
    return _pieces(centres, order[:half]) + _pieces(centres, order[half:])


def unwrap(
    mesh: Mesh,
    size: int,
    head: NDArray[np.bool_],
    head_share: float,
    progress: Callable[[float], None] = lambda _: None,
) -> Unwrapped:
    """`head` marks the triangles that get `head_share` times as many pixels per millimetre."""
    import xatlas

    centres = mesh.triangles.mean(axis=1)
    groups = [(p, big) for big in (True, False) for p in _pieces(centres, np.flatnonzero(head == big))]
    points = mesh.vertices.astype(np.float32)

    def flatten(
        group: tuple[NDArray[np.int64], bool],
    ) -> tuple[NDArray[np.int64], NDArray[np.uint32], Vec, float]:
        ids, big = group
        used, faces = np.unique(mesh.faces[ids], return_inverse=True)
        atlas = xatlas.Atlas()
        atlas.add_mesh(points[used], faces.reshape(-1, 3).astype(np.uint32))
        atlas.generate()
        copies, flat, uv = atlas[0]
        return used[copies], flat, uv * [atlas.width, atlas.height], head_share if big else 1.0

    done = []
    with ThreadPoolExecutor(os.cpu_count() or 4) as pool:
        for i, piece in enumerate(pool.map(flatten, groups)):
            done.append(piece)
            progress(0.9 * (i + 1) / len(groups))
    atlas = xatlas.Atlas()
    for source, flat, uv, larger in done:
        # Each piece gets as many pixels as its surface needs, so the head is passed on enlarged.
        atlas.add_mesh(points[source] * np.float32(larger), flat, uvs=uv.astype(np.float32))
    charts, pack = xatlas.ChartOptions(), xatlas.PackOptions()
    charts.use_input_mesh_uvs = True
    pack.resolution, pack.padding = size, GAP
    atlas.generate(charts, pack)
    whole = max(atlas.width, atlas.height)
    sources, faces, uvs, count = [], [], [], 0
    for i, (source, *_) in enumerate(done):
        copies, flat, uv = atlas[i]
        sources.append(source[copies])
        faces.append(flat + np.uint32(count))
        uvs.append(uv * [atlas.width, atlas.height] / whole)
        count += len(copies)
    return Unwrapped(np.concatenate(sources), np.concatenate(faces), np.concatenate(uvs))


def bake(
    mesh: Mesh, flat: Unwrapped, size: int, paint: Paint, progress: Callable[[float], None] = lambda _: None
) -> NDArray[np.uint8]:
    """The image that belongs to the flat pieces."""
    from scipy.ndimage import distance_transform_edt

    from ..vision.render import Renderer

    normals = vertex_normals(mesh)[flat.source]
    points = mesh.vertices[flat.source]
    # The flat surface is looked at from above; each pixel sees the triangle it belongs to.
    plane = np.column_stack([flat.uv * size, np.zeros(len(flat.uv))])
    rays = Renderer(Mesh(plane, flat.faces.astype(np.int32)))
    image = np.zeros((size, size, 3), np.uint8)
    drawn = np.zeros((size, size), bool)
    rows = 256
    for y in range(0, size, rows):
        gy, gx = np.mgrid[y : min(y + rows, size), 0:size]
        spots = np.column_stack([gx.ravel() + 0.5, gy.ravel() + 0.5, np.ones(gx.size)])
        face = rays.shoot(spots, np.tile([0.0, 0, -1], (len(spots), 1)))[2]
        hit = np.flatnonzero(face >= 0)
        if len(hit):
            corners = flat.faces[face[hit]]
            a, b, c = (plane[corners[:, k], :2] for k in range(3))
            u, v, w = b - a, c - a, spots[hit, :2] - a
            whole = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            s = (w[:, 0] * v[:, 1] - w[:, 1] * v[:, 0]) / whole
            t = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / whole
            share = np.column_stack([1 - s - t, s, t])
            at = np.einsum("ij,ijk->ik", share, points[corners])
            way = np.einsum("ij,ijk->ik", share, normals[corners])
            way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
            image[y + hit // size, hit % size] = paint(at, way)
            drawn[y + hit // size, hit % size] = True
        progress(min(1.0, (y + rows) / size))
    # Between the pieces the nearest colour goes on, or their edges would show.
    near = distance_transform_edt(~drawn, return_distances=False, return_indices=True)
    return np.asarray(image[near[0], near[1]])


def jpeg(image: NDArray[np.uint8]) -> bytes:
    from PIL import Image

    out = BytesIO()
    Image.fromarray(image).save(out, "JPEG", quality=93, subsampling=0)
    return out.getvalue()


def write_glb(path: Path, mesh: Mesh, flat: Unwrapped | None = None, picture: bytes | None = None) -> None:
    """A single file with everything in it. The format prescribes metres and Y up."""
    source = flat.source if flat else np.arange(len(mesh.vertices))
    points = mesh.vertices[source].astype("<f4")
    faces = (flat.faces if flat else mesh.faces).astype("<u4")
    arrays: list[tuple[str, NDArray[np.generic], str, int]] = [
        ("POSITION", points, "VEC3", 5126),
        ("NORMAL", vertex_normals(mesh)[source].astype("<f4"), "VEC3", 5126),
    ]
    if flat:
        arrays.append(("TEXCOORD_0", flat.uv.astype("<f4"), "VEC2", 5126))
    arrays.append(("", faces.reshape(-1), "SCALAR", 5125))
    data, views, accessors = bytearray(), [], []
    for name, array, kind, component in arrays:
        views.append(
            {
                "buffer": 0,
                "byteOffset": len(data),
                "byteLength": array.nbytes,
                "target": 34962 if name else 34963,
            }
        )
        accessor = {
            "bufferView": len(views) - 1,
            "componentType": component,
            "count": len(array),
            "type": kind,
        }
        if name == "POSITION":
            accessor |= {"min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()}
        accessors.append(accessor)
        data += array.tobytes()
    look: dict[str, object] = {"metallicFactor": 0.0, "roughnessFactor": 0.9}
    scene: dict[str, object] = {}
    if picture is not None:
        views.append({"buffer": 0, "byteOffset": len(data), "byteLength": len(picture)})
        data += picture
        data += bytes(-len(data) % 4)
        look["baseColorTexture"] = {"index": 0}
        scene = {
            "images": [{"bufferView": len(views) - 1, "mimeType": "image/jpeg"}],
            "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
            "textures": [{"source": 0, "sampler": 0}],
        }
    names = [name for name, *_ in arrays[:-1]]
    text = json.dumps(
        {
            "asset": {"version": "2.0", "generator": "3D Scan Corrector"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {name: i for i, name in enumerate(names)},
                            "indices": len(names),
                            "material": 0,
                        }
                    ]
                }
            ],
            "materials": [{"pbrMetallicRoughness": look}],
            "buffers": [{"byteLength": len(data)}],
            "bufferViews": views,
            "accessors": accessors,
            **scene,
        },
        separators=(",", ":"),
    ).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(data)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(data), b"BIN\0"))
        f.write(data)


def write_obj(
    path: Path,
    mesh: Mesh,
    material: str | None = None,
    flat: Unwrapped | None = None,
    progress: Callable[[float], None] = lambda _: None,
) -> None:
    """Vertices are written once, so the surface stays closed even where the image has a cut."""
    chunk = 100_000
    total = len(mesh.vertices) + (len(flat.uv) if flat else 0) + len(mesh.faces)
    done = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:

        def rows(pattern: str, values: NDArray[np.generic]) -> None:
            nonlocal done
            for i in range(0, len(values), chunk):
                part = values[i : i + chunk]
                f.write((pattern * len(part)) % tuple(part.ravel().tolist()))
                done += len(part)
                progress(done / total)

        f.write("# 3D Scan Corrector\n")
        if material:
            f.write(f"mtllib {material}\n")
        rows("v %.8g %.8g %.8g\n", mesh.vertices)
        if flat:
            rows("vt %.6f %.6f\n", np.column_stack([flat.uv[:, 0], 1 - flat.uv[:, 1]]))
            f.write("usemtl person\n")
            corners = np.stack([flat.source[flat.faces], flat.faces.astype(np.int64)], axis=2) + 1
            rows("f %d/%d %d/%d %d/%d\n", corners.reshape(-1, 6))
        else:
            rows("f %d %d %d\n", mesh.faces.astype(np.int64) + 1)


def write_mtl(path: Path, picture: str) -> None:
    path.write_text(
        f"newmtl person\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {picture}\n",
        encoding="utf-8",
        newline="\n",
    )
