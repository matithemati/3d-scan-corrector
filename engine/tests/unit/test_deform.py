"""Changes to the shape: they do what they say, stay local, and never break the surface."""

import json
from functools import cache
from pathlib import Path
from typing import get_args

import numpy as np
import pytest

from scan_engine.geometry.align import find_landmarks
from scan_engine.geometry.deform import (
    MOST_PER_CHANGE_MM,
    PAIRED,
    STEEPEST,
    Change,
    DeformError,
    Edit,
    Frame,
    Region,
    Stroke,
    apply,
    field_of,
    head_part,
    retouch,
    stroke_field,
)
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import crosses_after, crossing_faces
from scan_engine.vision.render import Renderer
from tests.fixtures import synthetic as syn

HEAD = np.array([0.0, 1580.0, 0.0])


@cache
def scene():
    mesh, used = head_part(syn.body_scan(step=3.0), HEAD, 200)
    marks = find_landmarks(mesh, Renderer(mesh))
    assert marks is not None
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    seam = HEAD + np.column_stack([75 * np.cos(a), 90 * np.sin(a), np.full(60, 40.0)])
    return Frame(marks.points, HEAD, seam), mesh, used


def outline_edit(mm=3.0):
    y = np.linspace(-30, 20, 12)
    points = HEAD + np.column_stack([np.zeros(12), y, np.full(12, 100.0)])
    return Edit("nose", "match_outline", mm=mm, points=points, moves=np.tile([0, 0, 2.0], (12, 1)))


def every_edit():
    for region in get_args(Region):
        for change in get_args(Change):
            if region in ("spot", "seam") or change in ("smooth", "sharpen", "match_outline"):
                continue
            if change in ("apart", "together") and region not in PAIRED:
                continue
            for reach in ("tight", "normal", "wide"):
                yield Edit(region, change, mm=99.0, reach=reach)
    yield outline_edit(99.0)


def test_no_change_can_make_the_surface_cross_itself():
    frame, mesh, _ = scene()
    rng = np.random.default_rng(0)
    for edit in every_edit():
        field = field_of(frame, edit)
        a = field.low + (field.high - field.low) * rng.random((4000, 3))
        b = a + rng.normal(0, 1, a.shape) * rng.choice([0.05, 1, 10], (4000, 1))
        mm = min(field.most, MOST_PER_CHANGE_MM)
        if edit.reach != "tight":
            assert mm > 0.7, (edit.region, edit.change)  # there must be room to do something useful
        before = np.linalg.norm(a - b, axis=1)
        after = np.linalg.norm(field.displace(a, mm) - field.displace(b, mm), axis=1)
        assert (after / before).min() > 1 - STEEPEST, (edit.region, edit.change)
    together = [
        Edit("nose", "widen", mm=99),
        Edit("chin", "forward", mm=99),
        Edit("jaw", "apart", mm=99),
        Edit("brows", "raise", mm=99),
        Edit("eyes", "back", mm=99),
    ]
    strong = apply(frame, together, mesh.vertices, mesh.faces)
    moved = type(mesh)(strong, mesh.faces)
    assert np.linalg.norm(strong - mesh.vertices, axis=1).max() > 3
    assert crossing_faces(moved).sum() <= crossing_faces(mesh).sum()


@pytest.mark.parametrize(
    ("edit", "axis", "sense"),
    [
        (Edit("nose_tip", "raise", mm=2), 1, 1),
        (Edit("chin", "back", mm=2), 2, -1),
        (Edit("nose_tip", "to_persons_left", mm=2), 0, 1),
        (Edit("jaw", "apart", side="left", mm=2), 0, 1),
        (Edit("jaw", "together", side="left", mm=2), 0, -1),
        (Edit("jaw", "apart", side="right", mm=2), 0, -1),
        (Edit("chin", "fuller", mm=2), 2, 1),
    ],
)
def test_changes_go_the_way_they_say_and_stay_local(edit, axis, sense):
    frame, mesh, _ = scene()
    move = apply(frame, [edit], mesh.vertices, mesh.faces) - mesh.vertices
    most = np.linalg.norm(move, axis=1).argmax()
    assert 1.2 < sense * move[most, axis] <= 2.01
    assert (np.abs(move).max(axis=1) == 0).mean() > 0.4  # most of the head has not moved at all
    if edit.side != "both":
        other = mesh.vertices[:, 0] * (1 if edit.side == "left" else -1) < -40
        assert not move[other].any()


def test_resizing_changes_the_size_by_the_amount_asked_for():
    frame, _, _ = scene()
    ends = frame.landmarks[[48, 278, 64, 294, 98, 327, 115, 344]]
    ends = ends[np.isfinite(ends[:, 0])]
    for change, wanted in (("widen", 2.0), ("narrow", -2.0)):
        after = field_of(frame, Edit("nose", change)).displace(ends, 2.0)
        assert np.ptp(after[:, 0]) - np.ptp(ends[:, 0]) == pytest.approx(wanted, abs=0.05)


def test_matching_an_outline_moves_it_there():
    frame, _, _ = scene()
    edit = outline_edit()
    moved = field_of(frame, edit).displace(edit.points, 2.0) - edit.points
    assert 1.2 < np.median(moved[:, 2]) <= 2.0
    with pytest.raises(DeformError):
        field_of(frame, Edit("nose", "match_outline"))


def test_smoothing_removes_a_bump_and_sharpening_deepens_it():
    frame, mesh, _ = scene()
    spot = HEAD + [0, 60, 70.0]
    tip = mesh.vertices[np.linalg.norm(mesh.vertices - spot, axis=1).argmin()]
    away = np.linalg.norm(mesh.vertices - tip, axis=1)
    bumpy = mesh.vertices + 1.5 * np.exp(-((away / 3) ** 2))[:, None] * (tip - HEAD) / np.linalg.norm(
        tip - HEAD
    )
    height = {}
    for change in ("smooth", "sharpen"):
        edit = Edit("spot", change, mm=2, points=tip[None], radius=20)
        after = apply(frame, [edit], bumpy, mesh.faces)
        height[change] = np.linalg.norm(after - HEAD, axis=1)[away < 1.5].mean()
        assert not (after - bumpy)[away > 20].any()
    now = np.linalg.norm(bumpy - HEAD, axis=1)[away < 1.5].mean()
    assert height["smooth"] < now - 0.4
    assert height["sharpen"] > now + 0.2
    seam = apply(frame, [Edit("seam", "smooth")], mesh.vertices, mesh.faces)
    assert np.isfinite(seam).all()


def test_impossible_changes_are_refused():
    frame, _, _ = scene()
    for edit in (Edit("chin", "apart"), Edit("seam", "raise"), Edit("spot", "raise")):
        with pytest.raises(DeformError):
            field_of(frame, edit)


def test_the_head_can_be_put_back_into_the_model():
    mesh = syn.body_scan(step=5.0)
    part, used = head_part(mesh, HEAD)
    np.testing.assert_array_equal(mesh.vertices[used], part.vertices)


def on_the_face(count=9, wide=30.0):
    """A path across the forehead with the directions the surface faces there."""
    _, mesh, _ = scene()
    rays = Renderer(mesh)
    x = np.linspace(-wide, wide, count)
    start = HEAD + np.column_stack([x, np.full(count, 55.0), np.full(count, 200.0)])
    away, normal, _ = rays.shoot(start, np.tile([0, 0, -1.0], (count, 1)))
    assert np.isfinite(away).all()
    return start - away[:, None] * [0, 0, 1.0], normal.astype(float)


def test_a_stroke_raises_the_surface_evenly_along_its_path():
    _, mesh, _ = scene()
    points, ways = on_the_face()
    after = retouch(mesh.vertices, mesh.faces, Stroke(points, ways, 12.0, 2.0))
    move = np.linalg.norm(after - mesh.vertices, axis=1)
    gap = np.linalg.norm(mesh.vertices[:, None] - points[None], axis=2).min(axis=1)
    assert not move[gap > 12].any() and move.max() <= 2.0
    assert move[gap < 1.5].min() > 1.7
    # Along the path the height stays the same, also between its points.
    between = np.linspace(-25, 25, 400)
    start = HEAD + np.column_stack([between, np.full(400, 61.0), np.full(400, 200.0)])
    rays = Renderer(mesh), Renderer(Mesh(after, mesh.faces))
    rise = np.subtract(*(r.shoot(start, np.tile([0, 0, -1.0], (400, 1)))[0] for r in rays))
    smooth = np.polyval(np.polyfit(between, rise, 4), between)
    assert rise.mean() > 0.8 and np.abs(rise - smooth).max() < 0.06
    # Going over the same path twice in one stroke doesn't push twice as far.
    twice = Stroke(np.r_[points, points[::-1]], np.r_[ways, ways[::-1]], 12.0, 2.0)
    np.testing.assert_allclose(retouch(mesh.vertices, mesh.faces, twice), after, atol=1e-9)
    down = retouch(mesh.vertices, mesh.faces, Stroke(points, -ways, 12.0, 2.0))
    np.testing.assert_allclose(down - mesh.vertices, mesh.vertices - after, atol=1e-9)


def test_no_stroke_can_fold_the_surface():
    _, mesh, _ = scene()
    points, ways = on_the_face()
    rng = np.random.default_rng(1)
    messy = rng.normal(size=ways.shape)
    messy /= np.linalg.norm(messy, axis=1, keepdims=True)
    for way in (ways, messy):
        for radius in (3.0, 12.0, 30.0):
            stroke = Stroke(points, way, radius, 99.0)
            field = stroke_field(stroke)
            a = points[rng.integers(len(points), size=4000)] + radius * rng.uniform(-1, 1, (4000, 3))
            b = a + rng.normal(0, 1, a.shape) * rng.choice([0.05, 1], (4000, 1))
            before = np.linalg.norm(a - b, axis=1)
            moved = [field.displace(p, field.most) for p in (a, b)]
            assert (np.linalg.norm(moved[0] - moved[1], axis=1) / before).min() > 0.3
            moved_mesh = Mesh(retouch(mesh.vertices, mesh.faces, stroke), mesh.faces)
            assert not crosses_after(moved_mesh, (moved_mesh.vertices != mesh.vertices).any(axis=1))
    # On a smooth part of the face, what the app offers (a quarter of the radius) is never cut back.
    for radius in (3.0, 12.0, 30.0):
        assert stroke_field(Stroke(points, ways, radius, 1.0)).most > radius / 4


def test_smoothing_by_hand_removes_bumps_only_under_the_brush():
    _, mesh, _ = scene()
    points, ways = on_the_face()
    rng = np.random.default_rng(2)
    # The brush follows the line between the points, not only the points.
    steps = np.linspace(0, 1, 20)[:, None, None]
    line = (points[:-1] + steps * np.diff(points, axis=0)).reshape(-1, 3)
    gap = np.linalg.norm(mesh.vertices[:, None] - line[None], axis=2).min(axis=1)
    rough = mesh.vertices + np.where(gap < 20, rng.normal(0, 0.4, len(gap)), 0)[:, None] * [0, 0, 1.0]
    under = np.linalg.norm(rough[:, None] - line[None], axis=2).min(axis=1)
    left = {}
    for share in (0.5, 1.0):
        after = retouch(rough, mesh.faces, Stroke(points, None, 14.0, share))
        assert not (after - rough)[under > 14.05].any()
        # What is left of the noise, leaving out how smoothing changes the face itself.
        clean = retouch(mesh.vertices, mesh.faces, Stroke(points, None, 14.0, share))
        left[share] = (after - clean)[gap < 4][:, 2].std() / (rough - mesh.vertices)[gap < 4][:, 2].std()
    assert left[1.0] < 0.45 and left[1.0] + 0.15 < left[0.5] < 0.75, left


def test_crossing_surfaces_are_noticed():
    _, mesh, _ = scene()
    pushed = mesh.vertices.copy()
    front = pushed[:, 2] > pushed[:, 2].max() - 20
    pushed[front, 2] -= 250  # the nose comes out at the back of the head
    assert crosses_after(Mesh(pushed, mesh.faces), front)
    assert not crosses_after(mesh, front)
    assert not crosses_after(mesh, np.zeros(len(front), bool))


SHARED = Path(__file__).parents[3] / "packages/api-types/strokes.json"


def test_the_preview_in_the_app_shows_the_same():
    """The app checks itself against the same numbers, in `retouch.test.ts`."""
    for case in json.loads(SHARED.read_text()):
        stroke = Stroke(np.array(case["points"], float), np.array(case["ways"], float), case["radius"], 1.0)
        found = stroke_field(stroke).displace(np.array(case["at"], float), case["amount"]) - case["at"]
        np.testing.assert_allclose(found, case["move"], atol=2e-4)
