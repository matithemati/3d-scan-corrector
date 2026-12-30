import errno
import os
from functools import cache

import numpy as np
import pytest

from scan_engine.geometry.export import (
    ExportError,
    deviation,
    emphasise_face,
    face_weight,
    placed,
    prepare_export,
    wall_thickness,
    write_checked,
)
from scan_engine.geometry.holes import fill_holes
from scan_engine.geometry.io import read_stl, weld
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import repair, simplify_carefully
from scan_engine.geometry.topology import analyse
from scan_engine.jobs.tasks import _deliver
from scan_engine.project.store import beside
from scan_engine.vision.render import Renderer
from tests.fixtures import synthetic as syn

CENTRE = np.array([0.0, 1580, 30])


def quiet(*_: object) -> None:
    pass


@cache
def body() -> Mesh:
    return syn.body_scan(step=4.0)


def seam() -> np.ndarray:
    """A ring around the front of the head, 60 degrees from straight ahead."""
    a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    away = np.radians(60)
    ring = np.stack([np.sin(away) * np.cos(a), np.sin(away) * np.sin(a), np.full(90, np.cos(away))], axis=1)
    return CENTRE + 90 * ring


@pytest.mark.parametrize("triangles", [40_000, 10_000])
def test_simplified_export_stays_printable_and_close(triangles):
    done = prepare_export(body(), triangles, 0.0, CENTRE, seam(), quiet)
    state = analyse(done.mesh)
    assert state.watertight and state.components == 1 and not state.inside_out
    assert len(done.mesh.faces) <= triangles
    assert 0 < done.deviation < 3
    assert np.ptp(done.mesh.vertices[:, 1]) == pytest.approx(np.ptp(body().vertices[:, 1]), abs=4)


def test_the_careful_way_is_used_when_the_fast_one_fails(monkeypatch):
    torn = lambda mesh, n: Mesh(mesh.vertices, mesh.faces[: len(mesh.faces) // 50])  # noqa: E731
    monkeypatch.setattr("scan_engine.geometry.export.simplify", torn)
    done = prepare_export(body(), 30_000, 0.0, CENTRE, seam(), quiet)
    assert analyse(done.mesh).watertight and done.deviation < 3
    monkeypatch.setattr("scan_engine.geometry.export.simplify_carefully", torn)
    with pytest.raises(ExportError, match="more triangles"):
        prepare_export(body(), 30_000, 0.0, CENTRE, seam(), quiet)


def test_nothing_changes_without_a_reason():
    done = prepare_export(body(), None, 0.0, CENTRE, seam(), quiet)
    assert done.mesh is body() and done.deviation == 0


def test_deviation_measures_a_known_distance():
    moved = Mesh(body().vertices * 1.0 + [0, 0, 0], body().faces)
    assert deviation(body(), moved)[1] < 1e-6
    ball = syn._mesh_field(lambda p: np.linalg.norm(p, axis=1) - 30, np.full(3, -36.0), np.full(3, 36.0), 1.5)
    assert deviation(ball, Mesh(ball.vertices * 1.1, ball.faces)) == pytest.approx((3, 3), abs=0.1)


def test_emphasis_deepens_small_relief_only_on_the_face():
    n = np.array([0.0, 0, 1])
    v = body().vertices.copy()
    # A soft bump of 1 mm on the forehead, about as wide as a wrinkle.
    front = v[np.argmin(np.linalg.norm(v[:, :2] - [0, 1620], axis=1) - v[:, 2])]
    bump = np.exp(-(np.linalg.norm(v - front, axis=1) ** 2) / (2 * 5.0**2))
    mesh = Mesh(v + bump[:, None] * n, body().faces)
    strong = emphasise_face(mesh, CENTRE, seam(), 1.0)
    top = int(np.argmax(bump))
    gain = float((strong.vertices - mesh.vertices)[top] @ n)
    assert 0.15 < gain < 1.5
    moved = np.linalg.norm(strong.vertices - mesh.vertices, axis=1)
    assert moved.max() <= 1.5 + 1e-9
    assert moved[face_weight(mesh.vertices, CENTRE, seam()) == 0].max() == 0
    assert emphasise_face(mesh, CENTRE, seam(), 0.0) is mesh


def test_thickness_of_known_solids():
    def box(p):
        q = np.abs(p) - [30, 30, 2]
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)

    plate = syn._mesh_field(box, np.array([-34.0, -34, -6]), np.array([34.0, 34, 6]), 1.0)
    flat = np.array(
        [[0.0, 0, 2.1], [10.0, 5, 2.0], [-12.0, 8, -1.95]]
    )  # a little off the surface, as on screen
    assert wall_thickness(plate, Renderer(plate), flat) == pytest.approx(4 * 1.05, abs=0.35)


@pytest.mark.parametrize(("encoding", "scale"), [("binary", 0.1), ("ascii", 0.1), ("binary", 0.001)])
def test_written_file_is_closed_upright_and_the_right_size(tmp_path, encoding, scale):
    v = body().vertices
    nose = v[(np.abs(v[:, 1] - 1578) < 15) & (np.abs(v[:, 0]) < 15)][:, 2]
    middle = (v[:, 2].min() + v[:, 2].max()) / 2
    front, back = (nose.max() - middle) * scale, (middle - nose.min()) * scale
    mesh = placed(simplify_carefully(body(), 20_000), scale, z_up=True)
    written = write_checked(tmp_path / "x.stl", mesh, encoding, quiet)
    soup = read_stl(tmp_path / "x.stl")
    again = weld(soup.triangles)
    assert soup.encoding == encoding and written == len(soup.triangles)
    state = analyse(again)
    assert state.watertight and not state.inside_out
    lo, hi = again.bounds
    assert lo[2] == pytest.approx(0, abs=1e-5) and hi[2] == pytest.approx(
        np.ptp(body().vertices[:, 1]) * scale, rel=0.003
    )
    # The nose points towards the person using the slicer.
    level = np.abs(again.vertices[:, 2] - 0.928 * hi[2]) < 0.01 * hi[2]
    middle = again.vertices[level & (np.abs(again.vertices[:, 0]) < 0.01 * hi[2])]
    assert -middle[:, 1].min() - middle[:, 1].max() == pytest.approx(front - back, rel=0.1)


def test_patch_never_repeats_an_existing_edge():
    """A four-sided hole where the shorter diagonal is already an edge on the far side of the solid."""
    v = np.array([[0, 0, 0], [2, 0, 0], [2.2, 1, 0], [0, 1, 0], [1, 0.5, -1.0]], float)
    # The far side is two walls that meet along the line from corner 1 to corner 3.
    far = np.array([[0, 1, 4], [1, 3, 4], [3, 0, 4]])
    far2 = np.array([[1, 2, 5], [2, 3, 5], [3, 1, 5]])
    solid = Mesh(np.vstack([v, [1.4, 0.7, -1.0]]), np.vstack([far, far2])[:, ::-1])
    filled, count = fill_holes(solid)
    assert count >= 1
    state = analyse(filled)
    assert state.non_manifold_edges == 0 and state.boundary_edges == 0


def test_repair_does_not_pass_off_a_leftover_piece_as_the_model():
    v, f = body().vertices, body().faces
    middle = v[f].mean(axis=1)
    cut = Mesh(v, f[np.abs(middle[:, 1] - 1000) > 6])  # sawn in half at the waist
    done = repair(cut)
    assert done.lost > 0.2 and not done.printable


def test_delivery_to_another_drive_never_shows_half_a_file(tmp_path, monkeypatch):
    draft, target = tmp_path / "draft.stl", tmp_path / "x.stl"
    draft.write_text("new")
    target.write_text("old")
    real = os.replace

    def replace(a, b):
        if a == draft:
            raise OSError(errno.EXDEV, "another drive")
        assert target.read_text() == "old"
        real(a, b)

    monkeypatch.setattr(os, "replace", replace)
    _deliver(draft, target)
    assert target.read_text() == "new" and not beside(target).exists()
