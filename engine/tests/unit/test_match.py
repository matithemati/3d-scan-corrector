"""Photos with known answers: renders from a known camera, of a head with known differences."""

from functools import cache

import numpy as np
import pytest

from scan_engine.geometry.align import find_landmarks
from scan_engine.geometry.mesh import Mesh
from scan_engine.vision.camera import Pose, focal_px, looking, outline_of
from scan_engine.vision.detect import steady_landmarks
from scan_engine.vision.match import (
    MatchError,
    Model,
    PhotoEvidence,
    PhotoFit,
    _clearest,
    gather,
    match_evidence,
    match_photo,
    neck_of,
)
from scan_engine.vision.render import Camera, Renderer, shade_clay
from tests.fixtures import synthetic as syn

HEAD = np.array([0.0, 1580.0, 0.0])
SIZE = (900, 1200)
OTHER_LIGHT = [((0.5, 0.6, 0.6), 0.7), ((-0.6, 0.0, 0.8), 0.3)]


def head(face: syn.FaceShape) -> Mesh:
    lo, hi = np.array([-110.0, 1380, -120]), np.array([110.0, 1720, 140])
    return syn._mesh_field(lambda p: syn._union(syn._body(p), syn._head(p, face), 20), lo, hi, 4.0)


@cache
def model() -> Model:
    mesh = syn.body_scan(step=5.0)
    rays = Renderer(mesh)
    marks = find_landmarks(mesh, rays)
    assert marks is not None
    return Model(rays, marks.points, HEAD, neck_of(mesh.vertices, HEAD, 150.0))


def pose_at(yaw: float, pitch: float = 0.0, scale: float = 1.6, size=SIZE) -> Pose:
    a = np.radians(pitch)
    tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    at = np.array([size[0] * 0.55, size[1] * 0.3])
    return Pose(HEAD, tilt @ looking(yaw), at, scale, focal_px(*size, None), *size)


def seen(rays: Renderer, pose: Pose) -> PhotoEvidence:
    """What was in the picture, with exact masks: the detector for skin knows people, not egg-shaped heads.
    The landmarks are detected, under another light than the matching uses."""
    camera = pose.camera()
    hit = rays.cast(camera)
    p = np.nan_to_num(hit.points)
    skin = hit.mask & (p[..., 1] < 1650) & (p[..., 1] > 1500) & (p[..., 2] > 0)
    y, x = np.nonzero(skin)
    r, cx, cy = 200, int(x.mean()), int(y.mean())
    crop = (cx - r, cy - r, cx + r, cy + r)
    clay = shade_clay(hit, camera, 230, OTHER_LIGHT, 0.15)
    return gather(hit.mask, skin[cy - r : cy + r, cx - r : cx + r], crop, steady_landmarks(clay, crop))


def turned(fit: PhotoFit, pose: Pose) -> float:
    """Angle between the found and the true viewing direction, in degrees."""
    cosine = float(fit.head.pose.turn[2] @ pose.turn[2])
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def values(fit: PhotoFit, region: str) -> dict[str, float]:
    return {m.kind: m.mm for d in fit.differences if d.region == region for m in d.measures}


def test_the_ways_to_project_a_point_agree():
    pose = pose_at(30, 12)
    points = HEAD + np.random.default_rng(1).uniform(-90, 90, (50, 3))
    camera = pose.camera()
    np.testing.assert_allclose(camera.project(points), pose.project(points), atol=1e-6)
    part = camera.window((100, 200, 500, 440), 0.5)
    assert (part.width, part.height) == (800, 480)
    np.testing.assert_allclose(part.project(points) * 0.5 + [100, 200], pose.project(points), atol=1e-6)
    # A ray through a pixel meets the point that is projected there.
    rays = part.rays()[40, 30]
    np.testing.assert_allclose(
        part.project(rays[None, :3] + 900.0 * rays[None, 3:]), [[30.5, 40.5]], atol=0.01
    )


def test_outline_directions_point_outwards():
    y, x = np.mgrid[:100, :100]
    points, normals = outline_of(np.hypot(x - 50, y - 50) < 30, np.ones((100, 100), bool))
    away = points - 50.5
    assert ((away / np.linalg.norm(away, axis=1)[:, None] * normals).sum(axis=1) > 0.95).all()


@pytest.mark.parametrize(
    ("yaw", "pitch", "angle"),
    [(6, 8, "front"), (-4, 18, "front"), (12, 14, "front")],
)
def test_finds_the_camera(yaw, pitch, angle):
    pose = pose_at(yaw, pitch)
    fit = match_evidence(model(), seen(model().rays, pose), angle, None)
    assert fit.sure
    assert turned(fit, pose) < 4
    face = HEAD + np.array([[0, 0, 95.0], [0, -80, 60], [0, 60, 80]])
    apart = np.linalg.norm(fit.head.pose.project(face) - pose.project(face), axis=1) / pose.scale
    assert apart.max() < 7  # an egg with a nose gives the detector little to hold on to
    # The same person in the same position: nothing may be reported as a clear difference.
    clear = [(d.region, m) for d in fit.differences for m in d.measures if abs(m.mm) > 2 * m.unsure_mm + 1]
    assert not clear


def test_an_outline_alone_is_not_enough_for_a_turned_face():
    pose = pose_at(-45, 5)
    evidence = seen(model().rays, pose)
    evidence.head.landmarks = evidence.spread = None
    fit = match_evidence(model(), evidence, "right_three_quarter", None)
    assert not fit.sure


def test_finds_the_camera_of_a_profile_by_its_outline():
    pose = pose_at(-84, 6)
    fit = match_evidence(model(), seen(model().rays, pose), "right_profile", None)
    assert fit.sure and fit.head.outline_mm < 0.5
    assert turned(fit, pose) < 8
    face = HEAD + np.array([[0, 0, 95.0], [0, -80, 60], [0, 60, 80]])
    assert np.linalg.norm(fit.head.pose.project(face) - pose.project(face), axis=1).max() / pose.scale < 2


def test_measures_a_longer_nose_from_the_side():
    longer = Renderer(head(syn.FaceShape(nose_length=38.0)))
    fit = match_evidence(model(), seen(longer, pose_at(90)), "left_profile", None)
    assert values(fit, "nose")["outline"] > 3
    others = [m.mm for d in fit.differences if d.region != "nose" for m in d.measures]
    assert others and max(map(abs, others)) < 3


def test_the_body_follows_the_head_when_the_posture_is_the_same():
    size = (900, 1500)
    pose = pose_at(4, 3, 0.7, size)
    fit = match_evidence(model(), seen(model().rays, pose), "front", None)
    assert fit.body is not None
    feet = np.array([[95.0, 5.0, 100.0], [-95.0, 5.0, 100.0]])
    assert np.abs(fit.body.project(feet) - pose.project(feet)).max() / pose.scale < 40


@pytest.mark.parametrize("yaw", [4, 80])
def test_the_body_is_found_in_another_posture_and_wider_clothes(yaw):
    neck, lean = model().neck, np.radians(10)

    def posed(points):
        """Leaning back from the neck down, in clothes that hang 2 cm away from the body."""
        p = np.array(points, float) - neck
        below = np.clip(-p[:, 1] / 80, 0, 1)
        p[:, [0, 2]] += 20 * below[:, None] * p[:, [0, 2]] / np.linalg.norm(p[:, [0, 2]], axis=1)[:, None]
        a = lean * below
        y, z = p[:, 1] * np.cos(a) - p[:, 2] * np.sin(a), p[:, 1] * np.sin(a) + p[:, 2] * np.cos(a)
        return np.column_stack([p[:, 0], y, z]) + neck

    size = (900, 1500)
    pose = pose_at(yaw, 5, 0.65, size)
    mesh = syn.body_scan(step=5.0)
    rays = Renderer(Mesh(posed(mesh.vertices), mesh.faces))
    fit = match_evidence(model(), seen(rays, pose), "front" if yaw < 45 else "left_profile", None)
    assert fit.body is not None
    feet = np.array([[95.0, 5.0, 60.0], [-95.0, 5.0, 60.0]])
    off = (fit.body.project(feet) - pose.project(posed(feet))) / pose.scale
    assert np.abs(off.mean(axis=0)).max() < 40


def test_pins_find_the_camera_when_the_tag_is_wrong():
    pose = pose_at(70, 5)
    rgb = shade_clay(model().rays.cast(pose.camera()), pose.camera())
    spots = np.array(
        [[0, 1580, 117], [0, 1700, 0], [78, 1580, 0], [0, 1495, 80], [50, 1618, 84], [60, 1650, 30.0]]
    )
    fit = match_photo(model(), rgb, "front", None, (spots, pose.project(spots)))
    assert turned(fit, pose) < 5


def test_photos_that_cannot_be_matched():
    with pytest.raises(MatchError, match="No face"):
        match_photo(model(), np.full((400, 300, 3), 200, np.uint8), "front", None)
    with pytest.raises(MatchError, match="placing pins"):
        match_photo(model(), np.full((400, 300, 3), 200, np.uint8), "back", None)


def test_the_neck_is_below_the_chin():
    neck = model().neck
    assert abs(neck[0]) < 3 and 1430 < neck[1] < 1480 and abs(neck[2]) < 25


def test_camera_defaults_to_the_middle():
    camera = Camera(np.array([0, 0, 100.0]), np.zeros(3), 40, 20, focal_px=50)
    np.testing.assert_allclose(camera.project(np.zeros((1, 3))), [[20, 10]])


def test_a_stray_point_does_not_speak_for_the_outline():
    along = np.column_stack([np.arange(30.0), np.zeros(30)])
    off = np.full(30, 0.5)
    off[:8] = 2.0  # a real difference at the very end
    places, off = np.vstack([along, [[60.0, 0.0]]]), np.append(off, -9.0)
    found, there = _clearest(places, off)
    assert found == 2.0 and there[0] and not there[-1]
