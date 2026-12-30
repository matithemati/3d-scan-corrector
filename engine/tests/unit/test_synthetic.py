"""The fixtures themselves must be trustworthy, or every later test proves nothing."""

import numpy as np
import trimesh

from scan_engine.geometry.mesh import Mesh
from scan_engine.vision.render import Renderer, orthographic_view, shade_clay
from tests.fixtures import synthetic as syn


def tm(m: Mesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(m.vertices, m.faces, process=False)


def test_clean_body_is_watertight_single_and_right_height():
    m = syn.body_scan()
    t = tm(m)
    assert t.is_watertight and t.is_winding_consistent and t.volume > 0
    assert t.body_count == 1
    lo, hi = m.bounds
    assert abs((hi - lo)[1] - syn.HEIGHT) < 15


def test_floor_variant_is_watertight_yet_wrong():
    t = tm(syn.body_scan(floor=True))
    assert t.is_watertight and t.body_count == 1
    assert t.extents[0] > 1000  # the disc, far wider than the person


def test_defects():
    face = syn.face_scan()
    assert not tm(face).is_watertight
    body = syn.body_scan()
    assert tm(syn.add_islands(body, 5)).body_count == 6
    assert not tm(syn.punch_hole(body, (0, 1200, 105), 40)).is_watertight
    up = body.transformed(syn.UPSIDE_DOWN)
    assert up.bounds[0][1] < -1600 and up.volume() > 0


def test_mirroring_keeps_the_mesh_outward():
    assert syn.body_scan().transformed(np.diag([-1.0, 1, 1, 1])).volume() > 0


def test_nose_length_changes_only_the_nose():
    a, b = syn.face_scan(), syn.face_scan(syn.FaceShape(nose_length=40))
    assert 7 < b.bounds[1][2] - a.bounds[1][2] < 13


def test_render_hits_known_landmark():
    m = syn.body_scan(step=8.0)
    cam = orthographic_view(np.array([-110.0, 1450, -110]), np.array([110.0, 1710, 130]), 0, 400)
    hit = Renderer(m).cast(cam)
    u, v = cam.project(np.array(syn.LANDMARKS["nose_tip"]))[0].astype(int)
    assert hit.mask[v, u] and not hit.back.any()
    assert abs(hit.points[v, u][2] - syn.LANDMARKS["nose_tip"][2]) < 5
    reproj = cam.project(hit.points[hit.mask].astype(float))
    ys, xs = np.nonzero(hit.mask)
    assert np.abs(reproj - np.column_stack([xs + 0.5, ys + 0.5])).max() < 0.05
    img = shade_clay(hit, cam)
    assert img.shape == (cam.height, cam.width, 3) and (img[~hit.mask] == 255).all()
