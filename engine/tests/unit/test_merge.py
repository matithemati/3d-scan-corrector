from functools import cache

import numpy as np
import pytest
from scipy.spatial import cKDTree

from scan_engine.geometry.align import HeadFrame, MergeError, align, apply, fit_points
from scan_engine.geometry.holes import fill_holes
from scan_engine.geometry.merge import find_seam, join, merge, zip_loops
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import crossing_faces, repair
from scan_engine.geometry.topology import analyse
from scan_engine.vision.render import Renderer
from tests.fixtures import synthetic as syn

MOVED = syn.transform(euler_deg=(7, -5, 4), offset=(15, -30, 22))
PIN_PLACES = {"eye_right": (-43.0, 1598, 80), "eye_left": (43.0, 1598, 80), "nose": (0.0, 1578, 119)}
PIN_PLACES |= {"chin": (0.0, 1503, 78)}


def quiet(_p: float, _m: str) -> None:
    pass


@cache
def body() -> Mesh:
    return syn.body_scan(step=5.0)


@cache
def rays() -> Renderer:
    return Renderer(body())


@cache
def aligned(nose_length: float = 30.0):
    face = syn.face_scan(syn.FaceShape(nose_length=nose_length), step=3.0).transformed(MOVED)
    fit = align(body(), face, rays(), Renderer(face))
    return fit, face.transformed(fit.matrix)


def off_by(matrix) -> float:
    """Largest movement left on the face after undoing the known transform."""
    p = np.array([*PIN_PLACES.values(), (60.0, 1560, 40)], dtype=float)
    return float(np.linalg.norm(apply(matrix @ MOVED, p) - p, axis=1).max())


def test_alignment_recovers_a_known_movement():
    fit, _ = aligned()
    assert off_by(fit.matrix) < 0.6
    assert fit.scale == pytest.approx(1) and fit.error < 0.3


def test_alignment_ignores_a_face_that_differs_in_one_place():
    fit, _ = aligned(38.0)
    assert off_by(fit.matrix) < 1.0


def test_pins_replace_detection_and_may_be_placed_roughly():
    face = syn.face_scan(step=3.0).transformed(MOVED)
    rng = np.random.default_rng(3)
    pins = {
        name: (apply(MOVED, np.array(p)) + rng.uniform(-3, 3, 3), np.array(p) + rng.uniform(-3, 3, 3))
        for name, p in PIN_PLACES.items()
    }
    fit = align(body(), face, None, None, pins)
    assert off_by(fit.matrix) < 0.8
    joined = join(
        body(),
        face.transformed(fit.matrix),
        fit.frame,
        rays(),
        Renderer(face.transformed(fit.matrix)),
        0,
        quiet,
    )
    assert joined.repaired.printable

    swapped = (
        pins
        | {"nose": pins["chin"], "chin": pins["nose"]}
        | {"eye_left": (pins["eye_left"][0], pins["chin"][1])}
    )
    with pytest.raises(MergeError, match="don't match"):
        align(body(), face, None, None, swapped)
    with pytest.raises(MergeError, match="first"):
        align(body(), face, None, None, {"nose": pins["nose"]})


def test_scale_is_only_changed_when_the_scans_clearly_disagree():
    p = np.random.default_rng(0).normal(size=(200, 3)) * 50
    for k, expected in ((1.02, 1.0), (1.2, 1.2)):
        m, wanted = fit_points(p, p * k)
        assert wanted == pytest.approx(k, rel=1e-3)
        assert np.cbrt(np.linalg.det(m[:3, :3])) == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("scale", [1.0, 1.15])
def test_imprecise_pins_do_not_resize_the_face(scale):
    """Pins that suggest 5% too much must not win over what the surfaces show."""
    face = syn.face_scan(step=3.0).transformed(syn.transform(scale=1 / scale))
    middle = np.mean(list(PIN_PLACES.values()), axis=0)
    pins = {
        name: (np.array(p) / scale, middle + 1.05 * (np.array(p) - middle)) for name, p in PIN_PLACES.items()
    }
    fit = align(body(), face, None, None, pins)
    assert fit.scale == pytest.approx(scale, abs=0.01 if scale > 1 else 0)
    probe = np.array(list(PIN_PLACES.values()))
    assert np.linalg.norm(apply(fit.matrix, probe / scale) - probe, axis=1).max() < 1.2


def test_a_face_that_differs_all_over_is_not_resized():
    wide = syn.face_scan(step=3.0)
    wide = Mesh(wide.vertices * [1.1, 1, 1], wide.faces)
    fit = align(body(), wide, rays(), Renderer(wide))
    assert fit.scale == 1 and fit.error_most > 1.5


def test_different_people_are_refused():
    big = syn.face_scan(step=3.0)
    v = big.vertices.copy()
    v[:, 0] *= 1.35
    stretched = Mesh(v, big.faces)
    with pytest.raises(MergeError):
        align(body(), stretched, rays(), Renderer(stretched))


def test_merge_takes_the_face_and_leaves_the_rest():
    fit, face = aligned(38.0)  # the face scan has a nose 8 mm longer than the body scan
    joined = join(body(), face, fit.frame, rays(), Renderer(face), 0, quiet)
    mesh = joined.repaired.mesh
    state = analyse(mesh)
    assert joined.repaired.printable and state.watertight and state.components == 1

    tip = mesh.vertices[
        np.argmax(np.where(np.abs(mesh.vertices[:, 1] - 1580) < 15, mesh.vertices[:, 2], -999)), 2
    ]
    assert tip == pytest.approx(88 + 38, abs=1.5)
    away = joined.seam.distance(body().vertices) > 4
    assert cKDTree(mesh.vertices).query(body().vertices[away])[0].max() < 1e-9
    inside = joined.seam.distance(face.vertices) < -26
    assert cKDTree(mesh.vertices).query(face.vertices[inside])[0].max() < 1e-9


def test_no_step_at_the_seam():
    """Lift the face scan by 1.5 mm and check that the surface still arrives at the body smoothly."""
    fit, face = aligned()
    lifted = Mesh(face.vertices + 1.5 * fit.frame.axes[2], face.faces)
    seam = find_seam(fit.frame, rays(), Renderer(lifted))
    mesh = merge(body(), lifted, seam).mesh
    near = np.abs(seam.distance(mesh.triangles.mean(axis=1))) < 6
    centres, normals = mesh.triangles.mean(axis=1)[near], mesh.face_normals()[near]
    pairs = cKDTree(centres).query_pairs(3.0, output_type="ndarray")
    bend = np.degrees(
        np.arccos(np.clip(np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]), -1, 1))
    )
    assert np.quantile(bend, 0.99) < 25


def test_seam_goes_around_a_hole_in_the_face_scan():
    fit, face = aligned()
    x = 0.58 * fit.frame.face_height
    spot = fit.frame.centre + fit.frame.direction(np.array(66.0), np.array(200.0)) * x
    nearest = face.vertices[np.argmin(np.linalg.norm(face.vertices - spot, axis=1))]
    holed = syn.punch_hole(face, nearest, 9)
    seam = find_seam(fit.frame, rays(), Renderer(holed))
    assert np.linalg.norm(seam.frame.centre - fit.frame.centre) == 0
    border = merge(body(), holed, seam)
    assert np.linalg.norm(border.seam_line - nearest, axis=1).min() > 8
    assert repair(border.mesh).printable


def test_frame_from_pins_matches_frame_from_landmarks():
    fit, _ = aligned()
    pins = {k: np.array(v) for k, v in PIN_PLACES.items()}
    frame = HeadFrame.from_pins(pins["eye_right"], pins["eye_left"], pins["chin"], pins["nose"])
    assert np.degrees(np.arccos(np.clip(np.trace(frame.axes @ fit.frame.axes.T) / 2 - 0.5, -1, 1))) < 12
    assert np.linalg.norm(frame.centre - fit.frame.centre) < 25


def test_zipping_loops_with_different_counts():
    a, b = (np.linspace(0, 2 * np.pi, n, endpoint=False) for n in (40, 67))
    ring = [np.column_stack([r * np.cos(t), r * np.sin(t), 0 * t]) for r, t in ((10, a), (11, b))]
    v = np.vstack(ring)
    f = zip_loops(v, np.arange(40), 40 + np.roll(np.arange(67), 23))
    strip = Mesh(v, f)
    state = analyse(strip)
    assert len(f) == 107 and state.boundary_loops == 2 and state.inconsistent_edges == 0
    area = np.linalg.norm(strip.face_cross(), axis=1).sum() / 2
    assert area == pytest.approx(np.pi * (121 - 100), rel=0.03)


def sphere(step: float = 2.0) -> Mesh:
    return syn._mesh_field(
        lambda p: np.linalg.norm(p, axis=1) - 30, np.full(3, -33.0), np.full(3, 33.0), step
    )


@pytest.mark.parametrize("radius", [4.0, 14.0])
def test_filled_hole_continues_the_curve(radius):
    holed = syn.punch_hole(sphere(), (0, 0, 30), radius)
    filled, count = fill_holes(holed)
    state = analyse(filled)
    assert count == 1 and state.watertight and not state.inside_out
    new = np.linalg.norm(filled.vertices[len(holed.vertices) :], axis=1)
    assert np.abs(new - 30).max() < 0.06 * radius


def test_repair_untangles_crossing_surfaces():
    v = sphere().vertices.copy()
    spike = np.argmin(np.linalg.norm(v - [0, 0, 30], axis=1))
    v[spike] = [0, 0, -45]  # right through the other side
    broken = Mesh(v, sphere().faces)
    assert crossing_faces(broken).any()
    done = repair(broken)
    assert done.printable and done.crossings_fixed > 0
    assert np.linalg.norm(done.mesh.vertices, axis=1).max() < 31


def test_repair_keeps_a_sound_mesh():
    done = repair(body())
    assert done.printable and np.array_equal(done.mesh.vertices, body().vertices)
