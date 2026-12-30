"""Hands made anew, on invented hands whose joints are known."""

from functools import cache

import igl
import numpy as np
import pytest
from scipy.spatial import cKDTree

from scan_engine.geometry.hand import (
    BONES,
    Hand,
    HandError,
    bare_skin,
    distance,
    even_skin,
    fit,
    pose,
    put_on,
    solid,
    tint,
)
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import crossing_faces, repair
from scan_engine.geometry.topology import analyse
from scan_engine.vision.borrow import fit_hand
from scan_engine.vision.hands import find_hands, joints_of
from scan_engine.vision.render import Renderer
from tests.fixtures.hands import hand

AT = (260.0, 800.0, 40.0)


@cache
def shape(**how) -> Mesh:
    return solid(hand(**how), 0.8, arm_mm=60)


def miss(a: Mesh, b: Mesh) -> np.ndarray:
    return cKDTree(b.vertices).query(a.vertices[::7])[0]


def joined(*parts: Mesh, even: float = 0.1) -> Mesh:
    import manifold3d

    whole = manifold3d.Manifold()
    for m in parts:
        whole += manifold3d.Manifold(manifold3d.Mesh64(m.vertices, m.faces.astype(np.uint64)))
    # Where two parts almost touch, joining leaves slivers that cross. A merged scan has none.
    out = (whole.simplify(even) if even else whole).to_mesh64()
    return Mesh(np.asarray(out.vert_properties)[:, :3], np.asarray(out.tri_verts).astype(np.int32))


def tube(a, b, radius, step=4.0) -> Mesh:
    """A rounded bar, as fine as a scan."""
    a, b = np.array(a, float), np.array(b, float)
    lo, hi = np.minimum(a, b) - radius - 3 * step, np.maximum(a, b) + radius + 3 * step
    axes = [np.arange(x, y, step) for x, y in zip(lo, hi, strict=True)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).transpose(2, 1, 0, 3).reshape(-1, 3)
    t = np.clip((grid - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    far = np.linalg.norm(grid - a - t[:, None] * (b - a), axis=1) - radius
    v, f, *_ = igl.marching_cubes(far, grid, *[len(x) for x in axes], 0.0)
    m = Mesh(np.asarray(v), np.asarray(f, np.int32))
    return m if m.volume() > 0 else Mesh(m.vertices, m.faces[:, ::-1])


@cache
def person(both=False) -> Mesh:
    """A trunk with a leg and an arm that ends in a hand. The hand is swollen and touches the leg."""
    parts = [tube((0, 1000, 0), (0, 1550, 0), 130), tube((230, 60, -55), (150, 1000, -40), 85)]
    for left in (True, False) if both else (True,):
        side = 1 if left else -1
        h = hand(left=left, at=(side * AT[0], *AT[1:]))
        fat = Hand(h.left, h.joints, h.arm, {k: 1.12 for k in h.thick})
        wrist = h.joints[0] + 25 * h.arm
        parts += [solid(fat, 1.0, arm_mm=60), tube(wrist, (side * 180, 1450, 0), 34)]
    return joined(*parts)


@pytest.mark.parametrize("left", [True, False])
def test_a_hand_is_a_closed_surface_with_five_fingers(left):
    h, m = hand(left=left), shape(left=left)
    state = analyse(m)
    assert state.watertight and state.components == 1 and not crossing_faces(m).any()
    assert h.back[2] > 0.95  # seen from the front, for either hand
    # A cut through the middle of the fingers meets four separate ones.
    from scan_engine.geometry.shoe import slice_loops

    assert len(slice_loops(m, float(h.joints[6][1] + h.joints[10][1]) / 2 - 8)) >= 4
    inside = distance(h.joints, h)
    assert (inside < -3).all() and (inside > -32).all()


def test_nails_lie_on_the_back_of_the_fingers():
    h = hand()
    rays = Renderer(shape())
    tip = h.joints[11] + 0.75 * (h.joints[12] - h.joints[11])
    across = np.linspace(-6, 6, 49)[:, None] * np.array([1.0, 0, 0])
    heights = {}
    for way in (h.back, -h.back):
        far, _, _ = rays.shoot(tip + across + 40 * way, np.broadcast_to(-way, across.shape))
        bent = np.polynomial.polynomial.polyfit(across[:, 0], 40 - far, 4)
        heights[way[2] > 0] = np.abs(40 - far - np.polynomial.polynomial.polyval(across[:, 0], bent)).max()
    assert heights[True] > 1.5 * heights[False]  # the folds beside the nail


def test_nails_are_lighter_and_knuckles_redder():
    h = hand()
    tip = h.joints[11] + 0.75 * (h.joints[12] - h.joints[11]) + 8 * h.back
    knuckle, between = h.joints[10] + 9 * h.back, (h.joints[9] + h.joints[10]) / 2 + 9 * h.back
    nail, red, plain = tint(np.array([tip, knuckle, between]), h)
    assert (nail > 1.05).all() and red[1] < 0.92 < red[0] and np.abs(plain - 1).max() < 0.05


def test_finds_the_joints_and_tells_left_from_right():
    m = person(both=True)
    found = {h.left: h for h in find_hands(m, Renderer(m))}
    assert set(found) == {True, False}
    for left, side in ((True, 1), (False, -1)):
        truth = hand(left=left, at=(side * AT[0], *AT[1:])).joints
        assert np.median(np.linalg.norm(found[left].joints - truth, axis=1)) < 9


def test_nothing_is_found_without_hands():
    m = joined(tube((0, 1000, 0), (0, 1550, 0), 130), tube((230, 60, -55), (150, 1000, -40), 85))
    assert find_hands(m, Renderer(m)) == []


def test_new_fingers_replace_the_scanned_ones():
    m = person()
    h = hand(at=AT)
    rays = Renderer(m)
    done, made = put_on(m, [fit(True, h.joints, rays)], rays)
    skin = done.vertices[bare_skin(done, h, made[0])]
    assert len(skin) > 5000 and skin[:, 1].max() < h.joints[0][1] + 15 and skin[:, 2].min() > -30
    state = analyse(done)
    assert state.watertight and state.components == 1 and state.non_manifold_edges == 0
    assert repair(done).printable
    # The arm and the trunk are untouched.
    away = m.vertices[m.vertices[:, 1] > h.joints[0][1] + 5]
    moved = igl.point_mesh_squared_distance(away[::20], done.vertices, done.faces)[0] ** 0.5
    assert np.quantile(moved, 0.99) < 0.05 and moved.max() < 2  # a little at the root of the thumb
    # The swollen fingers are gone, and the leg behind them is closed.
    new = distance(done.vertices[cKDTree(done.vertices).query(h.joints[[7, 11, 15, 19]])[1]], h)
    assert (np.abs(new) < 3).all()
    leg = done.vertices[(done.vertices[:, 1] < 640) & (done.vertices[:, 1] > 100)]
    old = m.vertices[(m.vertices[:, 1] < 640) & (m.vertices[:, 1] > 100)]
    assert cKDTree(leg).query(old[::20])[0].max() < 6


def test_says_when_the_place_does_not_look_like_a_hand():
    m = tube((0, 0, 0), (0, 400, 0), 60)
    with pytest.raises(HandError, match="don't look like hands"):
        put_on(m, [hand(at=(900, 200, 0))], Renderer(m))


def test_bends_a_model_into_another_pose():
    shown, wanted = hand(curl=0.02), hand(curl=0.35, spread=1.6, size=1.1, at=(50, 20, 10))
    bent = pose(shape(curl=0.02), shown, wanted)
    assert len(bent.faces) == len(shape(curl=0.02).faces) and bent.volume() > 0
    ahead = bent.vertices[bent.vertices[:, 1] < wanted.joints[0][1]]
    far = np.abs(distance(ahead[::9], wanted))
    assert np.median(far) < 0.8 and np.quantile(far, 0.95) < 4
    assert len(BONES) == 20


def test_even_skin_closes_a_broken_model():
    m = shape()
    middle = m.triangles.mean(axis=1)
    holed = m.submesh(np.linalg.norm(middle - middle[1000], axis=1) > 4)
    assert not analyse(holed).watertight
    whole = even_skin(holed, 1.0)
    assert analyse(whole).watertight and np.quantile(miss(whole, m), 0.99) < 1.5


def test_a_borrowed_hand_takes_on_size_place_and_pose():
    """What Meshy sends has its own unit, direction and pose."""
    wanted = hand(curl=0.3, at=AT)
    source = shape(curl=0.05)
    a = np.radians(70)
    turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    lo, hi = source.bounds
    sent = Mesh(
        (source.vertices - (lo + hi) / 2) @ turn.T * (1000 / np.ptp(source.vertices, axis=0).max()),
        source.faces,
    )
    got = fit_hand(sent, wanted)
    assert got is not None and analyse(got).watertight
    fingers = got.vertices[got.vertices[:, 1] < wanted.joints[9][1]]
    far = np.abs(distance(fingers[::9], wanted))
    assert np.median(far) < 3 and np.quantile(far, 0.9) < 8


def test_what_is_no_hand_is_turned_down():
    m = tube((0, -300, 0), (0, 300, 0), 200, 20)
    assert joints_of(Mesh(m.vertices * 0.2, m.faces), True) is None
    assert fit_hand(m, hand()) is None
