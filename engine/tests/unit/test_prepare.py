import numpy as np
import pytest

from scan_engine.geometry.floor import find_floor
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.orient import AXES, MM_PER, detect_orientation, guess_unit, rotation
from scan_engine.geometry.prepare import prepare
from scan_engine.geometry.topology import analyse
from tests.fixtures import synthetic as syn


def turned(mesh: Mesh, up, facing, scale=1.0) -> Mesh:
    """Put an upright mesh into the pose a file with these axes would have."""
    m = np.eye(4)
    m[:3, :3] = rotation(up, facing)[:3, :3].T * scale
    return mesh.transformed(m)


POSES = [("+y", "+z"), ("-y", "-z"), ("+z", "-y"), ("-x", "+y"), ("+y", "-x"), ("-z", "+x")]


@pytest.mark.parametrize(("up", "facing"), POSES)
def test_body_orientation_from_any_pose(up, facing):
    found = detect_orientation(turned(syn.body_scan(step=6.0), up, facing), "body")
    assert (found.up, found.facing, found.source) == (up, facing, "face")
    assert 120 < found.face_height < 230


def test_orientation_with_a_floor_upside_down_in_metres():
    mesh = turned(syn.body_scan(floor=True, step=8.0), "-y", "-z", 0.001)
    found = detect_orientation(mesh, "body")
    assert (found.up, found.facing) == ("-y", "-z")
    assert guess_unit(1.7, "body", found.face_height) == ("m", True)


@pytest.mark.parametrize(("up", "facing"), POSES[:3])
def test_face_scan_orientation(up, facing):
    found = detect_orientation(turned(syn.face_scan(), up, facing), "face")
    assert (found.up, found.facing, found.source) == (up, facing, "face")


def test_floating_crumbs_do_not_hide_the_face():
    mesh = syn.add_islands(syn.body_scan(floor=True, step=8.0), 5)
    found = detect_orientation(turned(mesh, "-y", "-z"), "body")
    assert (found.up, found.facing, found.source) == ("-y", "-z", "face")


def test_faceless_body_uses_its_floor():
    mesh = syn.body_scan(floor=True)
    headless = mesh.submesh(mesh.triangles[:, :, 1].max(axis=1) < 1450)
    found = detect_orientation(turned(headless, "-z", "+x"), "body")
    assert (found.up, found.source) == ("-z", "shape")


def test_rotation_is_proper_for_every_pose():
    for up in AXES:
        for facing in AXES:
            if abs(AXES[up] @ AXES[facing]) > 0.5:
                with pytest.raises(ValueError):
                    rotation(up, facing)
                continue
            r = rotation(up, facing)[:3, :3]
            assert np.isclose(r[0] @ np.cross(r[1], r[2]), 1)
            assert (r @ AXES[up]).tolist() == [0, 1, 0] and (r @ AXES[facing]).tolist() == [0, 0, 1]


@pytest.mark.parametrize("unit", list(MM_PER))
def test_unit_of_a_body(unit):
    assert guess_unit(1700 / MM_PER[unit], "body") == (unit, True)
    assert guess_unit(400, "face", 175 / MM_PER[unit]) == (unit, True)


def test_unit_is_unclear_for_a_miniature():
    assert not guess_unit(75 * 4, "body")[1]


def test_no_floor_means_none_found():
    assert find_floor(syn.body_scan()) is None


def clean(raw, **kw):
    options = {"up": "+y", "facing": "+z", "unit": "mm", "correction": 1.0, "floor": True, "islands": True}
    return prepare(raw, "body", **options | kw)


@pytest.mark.parametrize("tilt", [0.0, 2.5])
def test_floor_removal(tilt):
    """Same feet as a scan that never had a floor, standing flat, still closed."""
    raw = syn.add_islands(syn.body_scan(floor=True, step=8.0), 4).transformed(
        syn.transform(euler_deg=(tilt, 0, 0))
    )
    done = clean(raw)
    t = analyse(done.mesh)
    assert done.floor_removed and done.islands_removed == 4
    assert t.watertight and not t.inside_out and t.components == 1
    lo, hi = done.mesh.bounds
    assert hi[1] == pytest.approx(syn.HEIGHT - 6, abs=6)  # the synthetic floor is 6 mm thick above y=0
    assert hi[0] - lo[0] < 640  # the 1040 mm disc is gone, arms remain
    soles = done.mesh.triangles[(done.mesh.triangles[:, :, 1] < 1e-6).all(axis=1)]
    area = np.linalg.norm(np.cross(soles[:, 1] - soles[:, 0], soles[:, 2] - soles[:, 0]), axis=1).sum() / 2
    # Two foot ellipsoids (45 x 35 x 110, centred at y=35) sliced 3 mm above the 6 mm floor.
    assert area == pytest.approx(2 * np.pi * 45 * 110 * (1 - (26 / 35) ** 2), rel=0.12)


def test_floor_is_kept_on_request():
    done = clean(syn.body_scan(floor=True), floor=False)
    assert done.floor_found and not done.floor_removed
    assert np.ptp(done.mesh.vertices[:, 0]) > 1000


def test_units_and_height_correction():
    raw = syn.body_scan().transformed(syn.transform(scale=0.1))
    done = clean(raw, unit="cm", correction=1.05)
    assert np.ptp(done.mesh.vertices[:, 1]) == pytest.approx(syn.HEIGHT * 1.05, rel=0.01)
