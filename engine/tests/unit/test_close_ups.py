"""Cameras, sides and sizes found in close-ups of shoes and hands."""

import numpy as np
import pytest

from scan_engine.geometry.shoe import Stand, ordinary
from scan_engine.vision.close_ups import (
    ShoePhoto,
    hands_in,
    nail_colour,
    shoe_in,
    side_of,
    thickness,
    views_of,
)
from scan_engine.vision.shoes import rebuild
from tests.fixtures.close_ups import FOCAL, LEFT, RIGHT, hand_photo, shoe_photo
from tests.fixtures.hands import hand
from tests.unit.test_rebuild import standing

SHOE = ordinary(258, 96)  # the scan is never exactly right


@pytest.mark.parametrize(
    "yaw, tilt, stands, side, more",
    [
        (90, 15, [LEFT], "left", {}),
        (-90, 15, [LEFT], "left", {}),
        (50, 30, [LEFT], None, {}),
        (-80, 20, [Stand(0, 0, 0, False)], None, {}),
        (10, 80, [LEFT], "left", {}),
        (140, 25, [LEFT], "left", {}),
        (30, 45, [LEFT, RIGHT], None, {}),
        (-35, 40, [LEFT, Stand(-102, 0, 0, False)], "both", {}),
        (70, 25, [LEFT], "left", {"worn": True}),
        (20, 40, [LEFT, RIGHT], "both", {"worn": True}),
        (60, 30, [LEFT], "left", {"upper": (0.01, 0.01, 0.012)}),
        (90, 20, [LEFT], "left", {"upper": (0.75, 0.75, 0.74), "floor": (0.35, 0.35, 0.36)}),
    ],
)
def test_finds_the_camera_of_a_close_up(yaw, tilt, stands, side, more):
    picture, camera = shoe_photo(yaw, tilt, stands, **more)
    found = shoe_in(ShoePhoto(picture, FOCAL, side, 0), SHOE)
    assert found is not None and max(found.miss) < 2
    assert sorted(found.left) == sorted(s.left for s in stands)
    assert side_of(found) == ("both" if len(stands) > 1 else "left" if stands[0].left else "right")
    for left, turn, part in zip(found.left, found.turns, found.parts, strict=True):
        true = next(s for s in stands if s.left == left).back(camera.eye[None])[0]
        here = (found.pose.camera().eye - turn[3]) @ turn[:3].T
        off = here @ true / np.linalg.norm(here) / np.linalg.norm(true)
        assert np.degrees(np.arccos(off)) < 20  # from the side an outline hardly changes with a turn
        assert np.linalg.norm(here) == pytest.approx(np.linalg.norm(true), rel=0.12)
        assert part.any()


def test_a_shoe_that_looks_like_the_floor_is_turned_down():
    picture, _ = shoe_photo(90, 20, [LEFT], upper=(0.75, 0.75, 0.74), floor=(0.6, 0.6, 0.6))
    assert shoe_in(ShoePhoto(picture, FOCAL, "left", 0), SHOE) is None
    empty = np.full((600, 800, 3), 128, np.uint8)
    assert shoe_in(ShoePhoto(empty, 700.0, None, 0), SHOE) is None


@pytest.fixture(scope="module")
def worn():
    """Made from close-ups alone: both sides of the left shoe, and both shoes from above."""
    views = [(90, 20, [LEFT], "left"), (-90, 20, [LEFT], "left"), (20, 50, [LEFT, RIGHT], "both")]
    photos = [ShoePhoto(shoe_photo(*v[:3])[0], FOCAL, v[3], i) for i, v in enumerate(views)]
    return rebuild(standing(), [], look_closer=lambda shoe: [g for p in photos if (g := shoe_in(p, shoe))])


def test_shoes_are_made_from_close_ups_alone(worn):
    assert len(worn.glimpses) == 3 and all(g.own for g in worn.glimpses)
    along, around = worn.skin.along, worn.skin.around
    colour = worn.colour / worn.colour.sum(axis=2, keepdims=True)

    def part(a, b, c, d):
        return colour[(along > a) & (along < b)][:, (around > c) & (around < d)].mean(axis=(0, 1))

    assert part(0.43, 0.48, 0.25, 0.35)[2] > 0.6  # the blue patch is on the outer side only
    assert part(0.43, 0.48, 0.65, 0.75)[0] > 0.6
    assert part(0.7, 0.9, 0.06, 0.11)[0] < 0.45  # and the sole is white
    assert worn.sure[:, (around > 0.08) & (around < 0.92)].mean() > 0.7  # the heel shows as well
    data = worn.colours([], [])
    assert set(data) == {"points", "normals", "light", "sure"}  # the whole person is not in them


def test_meshy_gets_several_sides_of_one_shoe(worn):
    from scan_engine.vision.borrow import shoe_pictures

    pictures, left = shoe_pictures(worn)
    assert left and len(pictures) == 3
    assert all(p.shape == (1024, 1024, 3) and (p[:40] == 255).all() for p in pictures)


@pytest.mark.parametrize("left", [True, False])
def test_reads_hands_from_close_ups(left):
    h = hand(left=left, curl=0.03)
    side = "left" if left else "right"  # the detector takes a palm without lines for the back of a hand
    photos = [s for back in (True, False) for s in hands_in(hand_photo(h, back)[0], side)]
    assert [(p.left, p.of_back) for p in photos] == [(left, True), (left, False)]
    thick = thickness(photos)
    assert {"index", "middle", "ring"} <= thick.keys()
    assert all(v == pytest.approx(1, abs=0.12) for v in thick.values()), thick
    assert nail_colour(photos) is None
    assert len(views_of(photos, left)) == 2 and views_of(photos, not left) == []
    assert hands_in(hand_photo(h)[0], "right" if left else "left")[0].left != left  # the user knows better


def test_sees_thick_fingers_and_painted_nails():
    h = hand(curl=0.03)
    h.thick.update(dict.fromkeys(("index", "middle", "ring", "little"), 1.18))
    photos = hands_in(hand_photo(h, polish=(0.35, 0.01, 0.03))[0])
    thick, usual = thickness(photos), thickness(hands_in(hand_photo(hand(curl=0.03))[0]))
    for name in ("index", "middle", "ring"):
        assert thick[name] / usual[name] == pytest.approx(1.18, abs=0.08)
    nail = nail_colour(photos)
    assert nail is not None and nail[0] > 3 * nail[1]
