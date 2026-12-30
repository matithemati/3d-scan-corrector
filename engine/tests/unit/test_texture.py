"""Files with colours, read back by an independent library."""

from functools import cache

import numpy as np
import trimesh

from scan_engine.api.schemas import ExportedModel, ExportSettings
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.texture import (
    Unwrapped,
    _pieces,
    bake,
    jpeg,
    unwrap,
    write_glb,
    write_mtl,
    write_obj,
)
from scan_engine.geometry.topology import analyse
from scan_engine.jobs.tasks import Context, _with_picture
from scan_engine.project.store import Store
from tests.fixtures import synthetic as syn

SIZE = 1024


@cache
def body() -> Mesh:
    return syn.body_scan(step=12.0)


@cache
def flat() -> Unwrapped:
    head = body().triangles.mean(axis=1)[:, 1] > 1480
    return unwrap(body(), SIZE, head, 2.0)


def colour(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Changes slowly, so that any mix-up of places shows."""
    lo, hi = body().bounds
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
    return (40 + 170 * np.clip((points - lo) / (hi - lo), 0, 1)).astype(np.uint8)


@cache
def image() -> np.ndarray:
    return bake(body(), flat(), SIZE, colour)


def looked_up(uv: np.ndarray, picture: np.ndarray) -> np.ndarray:
    """`uv` from the top left corner."""
    x, y = np.minimum((uv * SIZE).astype(int), SIZE - 1).T
    return picture[y, x].astype(int)


def test_every_triangle_has_its_own_place():
    mesh, f = body(), flat()
    assert len(f.faces) == len(mesh.faces) and f.uv.min() >= 0 and f.uv.max() <= 1
    same = np.sort(np.sort(f.source[f.faces], axis=1), axis=0) == np.sort(np.sort(mesh.faces, axis=1), axis=0)
    assert same.all()
    corners = f.uv[f.faces] * SIZE
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    pixels = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    assert 0.3 < pixels.sum() / SIZE**2 < 0.95
    # If two triangles shared a place, one of them would show the colour of the other.
    points = mesh.vertices[f.source[f.faces]].mean(axis=1)
    large = pixels > 6
    found = looked_up(f.uv[f.faces].mean(axis=1)[large], image())
    want = colour(points, np.tile([0.0, 0, 1], (len(points), 1)))[large]
    assert (np.abs(found - want).max(axis=1) <= 4).mean() > 0.995
    # The head is drawn twice as large.
    real = Mesh(mesh.vertices, f.source[f.faces])
    share = np.sqrt(2 * pixels / np.linalg.norm(real.face_cross(), axis=1))
    y = points[:, 1]
    assert 1.8 < np.median(share[y > 1500]) / np.median(share[y < 1400]) < 2.2


def test_pieces_cover_everything_once():
    centres = np.random.default_rng(0).normal(size=(23_000, 3))
    ids = np.arange(3, 23_000)
    found = _pieces(centres, ids)
    assert (np.sort(np.concatenate(found)) == ids).all() and max(map(len, found)) <= 5000
    assert _pieces(centres, ids[:0]) == []


def test_glb_holds_the_model_and_its_colours(tmp_path):
    write_glb(tmp_path / "a.glb", body(), flat(), jpeg(image()))
    (read,) = trimesh.load(tmp_path / "a.glb").geometry.values()
    assert len(read.faces) == len(body().faces)
    np.testing.assert_allclose(read.bounds, body().bounds, atol=1e-3)
    uv = read.visual.uv * [1, -1] + [0, 1]  # trimesh counts from the bottom
    picture = np.asarray(read.visual.material.baseColorTexture)
    points = read.triangles.mean(axis=1)
    found = looked_up(uv[read.faces].mean(axis=1), picture)
    want = colour(points, np.tile([0.0, 0, 1], (len(points), 1)))
    assert np.median(np.abs(found - want).max(axis=1)) <= 3

    write_glb(tmp_path / "plain.glb", body())
    (plain,) = trimesh.load(tmp_path / "plain.glb").geometry.values()
    assert plain.is_watertight and len(plain.vertices) == len(body().vertices)


def test_obj_stays_closed_and_finds_its_image(tmp_path):
    write_obj(tmp_path / "a.obj", body(), "a.mtl", flat())
    write_mtl(tmp_path / "a.mtl", "a-texture.jpg")
    (tmp_path / "a-texture.jpg").write_bytes(jpeg(image()))
    rows = [line.split() for line in (tmp_path / "a.obj").read_text().splitlines()]
    v = np.array([r[1:] for r in rows if r[0] == "v"], float)
    f = np.array([[c.split("/")[0] for c in r[1:]] for r in rows if r[0] == "f"], int) - 1
    assert analyse(Mesh(v, f)).watertight and len(f) == len(body().faces)
    read = trimesh.load(tmp_path / "a.obj")
    picture = np.asarray(read.visual.material.image)
    points = read.triangles.mean(axis=1)
    found = looked_up(read.visual.uv[read.faces].mean(axis=1) * [1, -1] + [0, 1], picture)
    want = colour(points, np.tile([0.0, 0, 1], (len(points), 1)))
    assert np.median(np.abs(found - want).max(axis=1)) <= 3

    write_obj(tmp_path / "plain.obj", body())
    assert trimesh.load(tmp_path / "plain.obj").is_watertight


def test_an_obj_never_replaces_files_of_others(tmp_path):
    ctx = Context(Store.create(tmp_path / "p.scanproj"), lambda *_: None)
    folder = tmp_path / "draft"
    folder.mkdir()
    target = tmp_path / "Zażółć Łucja.obj"
    first = _with_picture(ctx, folder, target, b"image")
    assert [f.name for f in first] == ["Zazoc_Lucja.mtl", "Zazoc_Lucja-texture.jpg"] or [
        f.name for f in first
    ] == ["Zazolc_Lucja.mtl", "Zazolc_Lucja-texture.jpg"]
    assert first[1].name in (folder / first[0].name).read_text()
    first[1].write_bytes(b"a photo of someone else")
    second = _with_picture(ctx, folder, target, b"image")
    assert second[0].stem.endswith("-2") and not set(first) & set(second)

    # Unless this app wrote them for the same model.
    (tmp_path / "p.scanproj" / "export").mkdir()
    ctx.store.save_exported(
        ExportedModel(
            revision="a",
            merged_revision="b",
            settings=ExportSettings(format="obj", textured=True),
            path=str(target),
            others=[str(f) for f in first],
            file_bytes=1,
            triangles=1,
            size_mm=(1, 1, 1),
            scale=1,
            deviation_mm=0,
        )
    )
    assert _with_picture(ctx, folder, target, b"image") == first
