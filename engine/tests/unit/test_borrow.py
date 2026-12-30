"""Pictures for Meshy, and its models of shoes and hair brought onto the scan."""

import numpy as np
import pytest

from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.shoe import SOLE_SHARE, Stand, closed, ordinary, skin
from scan_engine.vision import borrow
from scan_engine.vision.borrow import fit_head, fit_shoe, hand_picture, head_pictures, shoe_pictures
from scan_engine.vision.camera import pose_of
from scan_engine.vision.detect import BACKGROUND, BODY_SKIN, CLOTHES, HAIR
from scan_engine.vision.hair import comb
from scan_engine.vision.paint import Shot, to_light
from scan_engine.vision.render import Camera, Renderer, shade_clay
from tests.fixtures import synthetic as syn
from tests.fixtures.hands import hand
from tests.unit.test_hands import AT, person
from tests.unit.test_rebuild import HEAD, NECK, STANDS, ball, hair_photo, shoe_photo, standing, worn

__all__ = ["worn"]  # a fixture


def spun(mesh: Mesh, degrees: float, mirror: bool = False) -> Mesh:
    """As Meshy sends it: turned, around the origin and 1000 long."""
    a = np.radians(degrees)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    lo, hi = mesh.bounds
    v = (mesh.vertices - (lo + hi) / 2) * [-1 if mirror else 1, 1, 1] @ turn.T
    return Mesh(v * (1000 / np.ptp(v, axis=0).max()), mesh.faces[:, ::-1] if mirror else mesh.faces)


@pytest.mark.parametrize("left", [True, False])
def test_a_shoe_from_meshy_gives_its_relief(left):
    grid = skin(ordinary(265, 98), 2.0)
    along, around = np.meshgrid(grid.along, grid.around, indexing="ij")
    # A strap across the outer side only, so that a wrong side would show.
    strap = 2.5 * np.exp(-(((along - 0.55) / 0.03) ** 2) - ((around - 0.3) / 0.06) ** 2)
    made = closed(grid.points + strap[..., None] * grid.normals, Stand(0, 0, 0, True))
    found = fit_shoe(spun(made, 130, mirror=not left), grid, left)
    assert found is not None
    upper = (np.minimum(around, 1 - around) > SOLE_SHARE) & (along > 0.1) & (along < 0.95)
    assert np.abs(found - strap)[upper].mean() < 0.5
    assert found[strap > 2].mean() > 1.2 and np.abs(found[:, ::-1][strap > 2]).mean() < 0.8


def test_what_is_no_shoe_is_turned_down():
    assert fit_shoe(spun(ball(), 0), skin(ordinary(265, 98), 2.0), True) is None


def test_shoes_that_trousers_hide_are_shown_as_put_together(worn, monkeypatch):
    pictures, left = shoe_pictures(worn)
    assert len(pictures) == 4 and left
    for shown, wide in zip(pictures, (False, True, False, True), strict=True):
        assert shown.shape == (1024, 1024, 3) and (shown[:40] == 255).all() and (shown[:, :40] == 255).all()
        ys, xs = np.nonzero(shown.min(axis=2) < 250)
        assert (np.ptp(xs) > 1.5 * np.ptp(ys)) == wide
    toe = pictures[0][400:700, 400:620].reshape(-1, 3).astype(int)
    assert ((toe[:, 0] > 90) & (toe[:, 1] < toe[:, 0] - 40)).mean() > 0.2  # red, as in the photos
    # A photo that shows enough of a shoe is better.
    monkeypatch.setattr(borrow, "WHOLE", 0.2)
    monkeypatch.setattr(borrow, "LEAST_SHOE_PX", 60)
    pictures, _ = shoe_pictures(worn)
    assert len(pictures) == 1 and (pictures[0][:40] == 255).all()


def test_the_hand_picture_shows_the_hand_on_white():
    m, h = person(both=True), hand(at=AT)
    target = np.array([100.0, 900, 0])
    camera = Camera(target + [300, 100, 2600], target, 900, 1500, focal_px=2800.0)
    hit = Renderer(m).cast(camera)
    rgb = shade_clay(hit, camera)
    away = np.linalg.norm(np.nan_to_num(hit.points) - h.joints.mean(axis=0), axis=2)
    labels = np.where(hit.mask, np.where(away < 110, BODY_SKIN, CLOTHES), BACKGROUND).astype(np.uint8)
    pose = pose_of(camera, np.array([0.0, 1500, 0]))
    shot = Shot(to_light(rgb), labels, pose, pose)
    shown = hand_picture([shot], h)
    assert shown is not None and shown.shape == (1024, 1024, 3)
    assert 0.15 < (shown.min(axis=2) < 250).mean() < 0.7
    from scan_engine.vision.detect import detect_hands

    assert [f.left for f in detect_hands(shown)] == [True]
    small = Camera(target + [300, 100, 2600], target, 180, 300, focal_px=560.0)
    hit = Renderer(m).cast(small)
    pose = pose_of(small, np.array([0.0, 1500, 0]))
    few = Shot(to_light(shade_clay(hit, small)), np.zeros((300, 180), np.uint8), pose, pose)
    assert hand_picture([few], h) is None


def test_the_head_is_shown_from_different_sides():
    rays = Renderer(ball(steps=160))
    shots = [hair_photo(y, rays) for y in (5, 80, 100, -90, 180)]
    pictures = head_pictures(shots, HEAD)
    assert len(pictures) == 4 and all(p.shape == (1024, 1024, 3) for p in pictures)
    assert len(head_pictures(shots[1:3], HEAD)) == 1


def test_a_head_from_meshy_is_put_in_place():
    from scan_engine.geometry.align import find_landmarks

    head = syn.face_scan(step=4.0)
    face = find_landmarks(head)
    got = fit_head(spun(head, 90), face.points)
    assert got is not None and np.abs(got.vertices - head.vertices).max() < 6
    assert fit_head(spun(ball(), 0), face.points) is None


def test_hair_takes_the_locks_of_another_model():
    mesh = ball(steps=160)
    rays = Renderer(mesh)
    fine = ball(steps=400).vertices
    way = fine / np.linalg.norm(fine, axis=1, keepdims=True)
    turn = np.arctan2(way[:, 0], way[:, 2])
    ridges = 1.5 * np.sin(24 * turn) * (way[:, 1] < 0.8)
    other = Mesh((84 + ridges)[:, None] * way, ball(steps=400).faces)  # a little too large as well
    done = comb(mesh, rays, [hair_photo(0, rays)], HEAD, NECK, model=Renderer(other))
    v = done.mesh.vertices
    band = (v[:, 1] > 25) & (v[:, 1] < 50)
    height = np.linalg.norm(v[band], axis=1) - 80
    wave = np.sin(24 * np.arctan2(v[band, 0], v[band, 2]))
    assert np.corrcoef(height, wave)[0, 1] > 0.8 and abs(height.mean()) < 0.5
    assert HAIR and len(STANDS) == 2 and standing and shoe_photo
