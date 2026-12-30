"""Colours with known answers: pictures of a painted figure, taken from known cameras in different light."""

from functools import cache

import numpy as np
import pytest

from scan_engine.geometry.align import vertex_normals
from scan_engine.geometry.mesh import Mesh
from scan_engine.vision.camera import Pose, focal_px, looking
from scan_engine.vision.detect import BACKGROUND, BODY_SKIN, CLOTHES, FACE_SKIN, HAIR
from scan_engine.vision.paint import (
    Arm,
    Painter,
    PaintError,
    Shot,
    _agreed,
    _materials,
    take_hands_out,
    to_light,
    to_srgb,
)
from scan_engine.vision.render import Renderer
from tests.fixtures import synthetic as syn

HEAD, NECK = np.array([0.0, 1580.0, 0.0]), np.array([0.0, 1450.0, 0.0])
SIZE = (900, 1500)
SKIN, SHIRT, TROUSERS, HAIRS = (0.55, 0.33, 0.25), (0.15, 0.25, 0.5), (0.03, 0.03, 0.035), (0.2, 0.1, 0.04)


@cache
def body() -> tuple[Mesh, Renderer]:
    mesh = syn.body_scan(step=6.0)
    return mesh, Renderer(mesh)


def truth(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The colour of the figure in even light, with fine stripes on the shirt, and what it is made of."""
    y, z = points[:, 1], points[:, 2]
    kind = np.select([y > 1470, y > 0], [np.where((y > 1640) | (z < -10), HAIR, FACE_SKIN), CLOTHES])
    colour = np.select(
        [(kind == HAIR)[:, None], (kind == FACE_SKIN)[:, None], (y > 950)[:, None]],
        [np.array(HAIRS), np.array(SKIN), np.array(SHIRT)],
        np.array(TROUSERS),
    )
    stripes = np.where((y > 950) & (y < 1470), 1 + 0.3 * np.sign(np.sin(y / 4)), 1.0)
    return colour * stripes[:, None], kind


def picture(yaw: float, light=(1.0, 1.0, 1.0), slant=(0.0, 0, 0), shot_of: Renderer | None = None) -> Shot:
    pose = Pose(HEAD, looking(yaw), np.array([450.0, 130]), 0.8, focal_px(*SIZE, None), *SIZE)
    hit = (shot_of or body()[1]).cast(pose.camera())
    out, labels = np.full((SIZE[1], SIZE[0], 3), 0.9), np.full((SIZE[1], SIZE[0]), BACKGROUND, np.uint8)
    colour, kind = truth(hit.points[hit.mask].astype(float))
    out[hit.mask] = colour * light * np.exp(hit.normal[hit.mask] @ np.array(slant))[:, None]
    labels[hit.mask] = kind
    return Shot(to_light(to_srgb(out)), labels, pose, pose)


def painter(*shots: Shot) -> Painter:
    return Painter(*body(), list(shots), HEAD, NECK)


@cache
def from_the_front() -> Painter:
    return painter(picture(0))


def off(colours: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Difference from the truth in steps of 0 to 255."""
    return np.abs(colours.astype(int) - to_srgb(truth(points)[0]).astype(int)).max(axis=1)


def test_colours_come_back_as_they_were():
    levels = np.arange(256, dtype=np.uint8)
    assert (to_srgb(to_light(levels)) == levels).all()
    mesh, normals = body()[0], vertex_normals(body()[0])
    colours, known = painter(picture(0), picture(90), picture(-90)).paint(mesh.vertices, normals)
    front = (normals[:, 2] > 0.7) & (known > 0.9)
    assert front.sum() > 3000
    miss = off(colours[front], mesh.vertices[front])
    assert np.median(miss) < 8 and np.mean(miss < 40) > 0.9  # stripes are as wide as three pixels


def test_what_no_photo_shows_is_filled_and_reported():
    mesh, normals = body()[0], vertex_normals(body()[0])
    colours, known = from_the_front().paint(mesh.vertices, normals)
    y = mesh.vertices[:, 1]
    back = normals[:, 2] < -0.3
    assert known[back].max() == 0 and (known[(normals[:, 2] > 0.8) & (y > 1000)] > 0).mean() > 0.95
    shirt, trousers = back & (y > 1050) & (y < 1350), back & (y > 200) & (y < 800)
    assert np.abs(np.median(colours[shirt], axis=0) - to_srgb(np.array(SHIRT))).max() < 30
    assert colours[trousers].max(axis=1).mean() < 70
    # Behind the arm, the body is hidden from the side.
    hidden = (np.abs(mesh.vertices[:, 0] - 165) < 12) & (np.abs(y - 1150) < 60) & (normals[:, 0] > 0.8)
    assert hidden.sum() > 10
    covered = painter(picture(90)).paint(mesh.vertices[hidden], normals[hidden])[1]
    assert np.median(covered) < 0.05


def test_light_is_evened_out():
    """One photo is dark and blue, and another lit from one side. Together they must give one colour."""
    mesh, normals = body()[0], vertex_normals(body()[0])
    shots = (
        picture(0),
        picture(90, light=(0.5, 0.6, 0.8), slant=(0, 0, 0.4)),
        picture(-90, light=(1.3, 1.1, 0.8), slant=(0, 0.3, -0.3)),
    )
    colours, known = painter(*shots).paint(mesh.vertices, normals)
    y = mesh.vertices[:, 1]
    shirt = (y > 1000) & (y < 1350) & (known > 0.9)
    light = np.log(to_light(colours[shirt]))
    left, right = normals[shirt, 0] > 0.9, normals[shirt, 0] < -0.9
    assert left.sum() > 300 and right.sum() > 300
    apart = np.median(light[left], axis=0) - np.median(light[right], axis=0)
    assert np.ptp(apart) < 0.06  # the tint is gone; red and blue were 0.96 apart
    assert np.abs(apart).max() < 0.4  # what is left of the brightness could also be the shape's own shade


def test_a_hand_in_another_posture_does_not_stay_on_the_clothes():
    """Two photos show a spot: one says it is skin, the other that it is clothes."""
    one, spots = np.ones(4), np.full((4, 3), 0.5)
    hand = np.array([BODY_SKIN, BODY_SKIN, FACE_SKIN, CLOTHES], np.uint8)
    shirt = np.full(4, CLOTHES, np.uint8)
    unseen = np.array([1.0, 0, 1, 1])
    weights = _agreed([(one, spots, spots, 1.0, hand), (unseen, spots, spots, 1.0, shirt)])
    assert weights[0].tolist() == [
        0.02,
        1,
        1,
        1,
    ]  # only believed where nothing contradicts it, or on the face
    assert weights[1].tolist() == unseen.tolist()


def test_hands_in_the_photos_only_give_their_colour():
    shot = picture(0)
    at = np.array([[0.0, 1000.0, 120.0]])
    u, v = (round(x) for x in shot.head.project(at)[0])
    shot.light[v - 20 : v + 20, u - 20 : u + 20] = SKIN
    shot.labels[v - 20 : v + 20, u - 20 : u + 20] = BODY_SKIN
    colour = take_hands_out([shot], at)
    assert colour is not None and np.allclose(colour, SKIN, atol=0.01)
    assert (shot.labels[v - 20 : v + 20, u - 20 : u + 20] == BACKGROUND).all()
    assert (shot.labels == CLOTHES).any() and (shot.labels == FACE_SKIN).any()
    # Without hands in the photos the face says what the skin is like.
    face = take_hands_out([picture(0)], at)
    assert face is not None and np.allclose(face, SKIN, atol=0.05)


def test_a_sleeve_takes_its_colour_from_further_up_the_arm():
    """The lower half of the shirt plays an arm that ends in the colour of the trousers in the photo."""
    mesh, rays = body()
    normals = vertex_normals(mesh)
    shot = picture(0)
    points = mesh.vertices[
        (normals[:, 2] > 0.7) & (mesh.vertices[:, 1] > 1000) & (mesh.vertices[:, 1] < 1250)
    ]
    ways = normals[(normals[:, 2] > 0.7) & (mesh.vertices[:, 1] > 1000) & (mesh.vertices[:, 1] < 1250)]
    rows = shot.head.project(np.array([[0.0, 1100.0, 100.0]]))[0, 1]
    shown = shot.labels[int(rows) :] != BACKGROUND
    shot.light[int(rows) :][shown] = TROUSERS
    low = points[:, 1] < 1080
    arm = Arm(points, ways, points[:, 1] - 1000)
    wrong, _ = Painter(mesh, rays, [shot], HEAD, NECK).paint(points[low], ways[low])
    right, known = Painter(mesh, rays, [shot], HEAD, NECK, arms=[arm]).paint(points[low], ways[low])
    assert np.median(np.abs(wrong.astype(int) - to_srgb(np.array(SHIRT)))) > 60
    assert np.median(np.abs(right.astype(int) - to_srgb(np.array(SHIRT)))) < 20
    assert known.max() < 0.1  # reported as filled in


def test_materials_stay_together_in_changing_light():
    rng = np.random.default_rng(0)
    shade = rng.uniform(-1.5, 0, 3000)[:, None]
    red = np.log([0.5, 0.1, 0.1]) + shade + rng.normal(0, 0.03, (3000, 3))
    blue = np.log([0.05, 0.1, 0.5]) + shade + rng.normal(0, 0.03, (3000, 3))
    found = _materials(np.vstack([red, blue]), np.full(6000, CLOTHES))
    assert len(set(found[:3000])) == 1 and len(set(found[3000:])) == 1 and found[0] != found[-1]


def test_no_photo_no_colours():
    with pytest.raises(PaintError):
        painter()
    empty = picture(0)
    empty.labels[:] = BACKGROUND
    with pytest.raises(PaintError):
        painter(empty)
