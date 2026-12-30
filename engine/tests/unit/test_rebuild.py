"""Hair and shoes made from pictures of figures whose true shape and colours are known."""

from functools import cache

import igl
import manifold3d
import numpy as np
import pytest

from scan_engine.api.schemas import RebuildSettings, Rebuilt, Refinement
from scan_engine.geometry.finer import split_long_edges
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import crossing_faces, relax_crossings
from scan_engine.geometry.shoe import ShoeError, Stand, closed, find_shoes, ordinary, put_on, skin
from scan_engine.geometry.topology import analyse
from scan_engine.jobs import tasks
from scan_engine.project.store import Store
from scan_engine.vision.camera import Pose, focal_px, looking, pose_of
from scan_engine.vision.detect import BACKGROUND, CLOTHES, FACE_SKIN, HAIR
from scan_engine.vision.hair import HairError, carve, comb
from scan_engine.vision.paint import Painted, Painter, Shot, to_light, to_srgb
from scan_engine.vision.render import Camera, Renderer
from scan_engine.vision.shoes import rebuild
from tests.fixtures import synthetic as syn
from tests.integration.test_service import put_merged

STANDS = [Stand(110.0, 0.0, 0.2, True), Stand(-110.0, -40.0, 0.05, False)]


def ball(radius=80.0, middle=(0.0, 0.0, 0.0), steps=96) -> Mesh:
    return mesh_of(manifold3d.Manifold.sphere(radius, steps).translate(middle))


def mesh_of(solid: manifold3d.Manifold) -> Mesh:
    m = solid.to_mesh64()
    return Mesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts).astype(np.int32))


def solid(mesh: Mesh) -> manifold3d.Manifold:
    return manifold3d.Manifold(manifold3d.Mesh64(mesh.vertices, mesh.faces.astype(np.uint64)))


@cache
def standing(sticking_out: float = 0.0) -> Mesh:
    """Two shoes of 265 by 98 mm under trouser legs that are joined at the top."""
    shape = skin(ordinary(265, 98), 2.0)
    whole = manifold3d.Manifold.cube((420, 60, 200), True).translate((0, 430, 40))
    for stand in STANDS:
        whole += solid(closed(shape.points + sticking_out * shape.normals, stand))
        x, _, z = stand.place(np.array([[0, 0, 95.0]]))[0]
        leg = manifold3d.Manifold.cylinder(430, 90, 75, 96).rotate((-90, 0, 0)).translate((x, 0, z))
        whole += leg
    exact = mesh_of(whole)

    def distance(p: np.ndarray) -> np.ndarray:
        return igl.signed_distance(p, exact.vertices, exact.faces)[0]

    # Like a scan: evenly fine, and without sharp edges.
    return syn._mesh_field(distance, np.array([-230.0, -12, -120]), np.array([230.0, 475, 300]), 5.0)


def test_split_edges_follow_the_curve():
    mesh = ball(steps=48)
    fine = split_long_edges(mesh, np.ones(len(mesh.faces), bool), 4.0)
    sides = np.linalg.norm(fine.triangles - np.roll(fine.triangles, 1, axis=1), axis=2)
    before = np.linalg.norm(mesh.triangles - np.roll(mesh.triangles, 1, axis=1), axis=2)
    assert before.max() > 8 and sides.max() < 0.6 * before.max()
    state = analyse(fine)
    assert state.watertight and state.components == 1 and not state.inside_out
    assert abs(np.linalg.norm(fine.vertices, axis=1) - 80).max() < 0.4


def test_a_shoe_is_a_clean_solid_on_either_foot():
    grid = skin(ordinary(265, 98), 2.0)
    for stand in STANDS:
        mesh = closed(grid.points, stand)
        state = analyse(mesh)
        assert state.watertight and state.components == 1 and not state.inside_out
        np.testing.assert_allclose(stand.back(stand.place(grid.points[5])), grid.points[5], atol=1e-9)
    lo, hi = closed(grid.points, Stand(0, 0, 0, True)).bounds
    assert hi - lo == pytest.approx([98, 95, 265], abs=8) and lo[1] == pytest.approx(0, abs=0.01)


def test_finds_shoes_under_trousers():
    shoe, stands = find_shoes(standing())
    # The trousers hide the heel, so the length is partly a guess. The toe is not.
    assert shoe.length == pytest.approx(265, abs=20)
    assert (shoe.outer + shoe.inner).max() == pytest.approx(98, abs=5)
    for found, true in zip(stands, STANDS, strict=True):
        toe = [s.place(np.array([[0, 0, n]]))[0] for s, n in ((found, shoe.length), (true, 265))]
        assert np.linalg.norm(toe[0] - toe[1]) < 5 and found.yaw == pytest.approx(true.yaw, abs=0.06)
        assert found.left == true.left


def test_says_when_there_are_no_two_shoes():
    with pytest.raises(ShoeError):
        find_shoes(ball(200, (0, 150, 0)))


def test_new_shoes_replace_old_ones_and_leave_the_trousers():
    old = standing(sticking_out=4.0)  # a scan is always a little too fat
    grid = skin(ordinary(265, 98), 1.6)
    new = put_on(old, grid, grid.points, STANDS)
    state = analyse(new)
    assert state.watertight and state.components == 1 and not state.inside_out
    assert not crossing_faces(new).any()
    # The toes are the new ones, the cloth is where it was.
    toe = STANDS[0].back(new.vertices)
    toe = toe[(np.abs(toe[:, 0]) < 60) & (toe[:, 2] > 200)]
    assert toe[:, 2].max() == pytest.approx(265, abs=1.5)
    high = new.vertices[new.vertices[:, 1] > 150]
    assert igl.point_mesh_squared_distance(high, old.vertices, old.faces)[0].max() < 0.01**2


def test_slivers_are_evened_out_without_opening_the_surface():
    mesh = Mesh(ball(steps=160).vertices.copy(), ball(steps=160).faces)
    spot = int(np.argmax(mesh.vertices[:, 0]))
    mesh.vertices[spot] += [-0.3, 9, 0]  # folded over its neighbours
    assert crossing_faces(mesh).any()
    calm = relax_crossings(mesh, np.array([[80.0, 0, 0]]))
    assert not crossing_faces(calm).any() and analyse(calm).watertight
    assert (calm.vertices == mesh.vertices).all(axis=1).mean() > 0.7


# ---- shoes from photos

RED, WHITE, DARK = (0.45, 0.06, 0.09), (0.7, 0.68, 0.62), (0.006, 0.006, 0.008)


def shoe_photo(yaw: float, moved: float) -> tuple[np.ndarray, np.ndarray, Pose]:
    """The figure from another day: it stands a little elsewhere, on a wooden floor."""
    mesh = standing()
    size = 1200, 900
    a = np.radians(yaw)
    target = np.array([0.0, 230, 60])
    eye = target + 2600 * np.array([np.sin(a), 0.42, np.cos(a)])
    camera = Camera(eye, target, *size, focal_px=2600.0)
    hit = Renderer(Mesh(mesh.vertices + [moved, 0, 0], mesh.faces)).cast(camera)
    rng = np.random.default_rng(1)
    rays = camera.rays()[..., 3:]
    ground = eye + rays * (-eye[1] / np.minimum(rays[..., 1:2], -1e-3))
    grain = 1 + 0.12 * np.sin(ground[..., :1] / 9 + 2 * np.sin(ground[..., 2:] / 150))
    out = np.array([0.42, 0.27, 0.15]) * grain + rng.normal(0, 0.006, (size[1], size[0], 3))
    p = hit.points - [moved, 0, 0]
    light = 0.7 + 0.3 * hit.normal[..., 1:2].clip(0)
    shoe = ordinary(265, 98)
    colour = np.full((*hit.mask.shape, 3), DARK)
    for stand in STANDS:
        q = stand.back(np.nan_to_num(p).reshape(-1, 3)).reshape(p.shape)
        along = np.clip(q[..., 2] / 265, 0, 1)
        out_, in_ = shoe.outline(along)
        wide = np.where(q[..., 0] > 0, out_, in_)
        r = np.hypot(*(p - stand.place(np.array([[0, 0, 95.0]]))[0])[..., [0, 2]].transpose(2, 0, 1))
        on = hit.mask & (np.abs(q[..., 0]) < wide + 2) & (q[..., 2] > 90) & (q[..., 1] < 90) & (r > 90.5)
        lift = 9 * np.clip((along - 0.72) / 0.28, 0, 1) ** 2
        sole = q[..., 1] < 30 - 11 * along + lift
        colour[on] = np.where(sole[..., None], WHITE, RED)[on]
    out[hit.mask] = (colour * light)[hit.mask]
    labels = np.where(hit.mask, CLOTHES, BACKGROUND).astype(np.uint8)
    return to_srgb(out), labels, pose_of(camera, target)


@pytest.fixture(scope="module")
def worn():
    photos = [shoe_photo(0, 6.0), shoe_photo(85, -8.0), None, shoe_photo(-85, 5.0)]
    return rebuild(standing(), photos)


def test_photos_show_the_colours_of_the_shoes(worn):
    assert {g.photo for g in worn.glimpses} == {0, 1, 3} and max(max(g.miss) for g in worn.glimpses) < 2
    along, around = worn.skin.along, np.minimum(worn.skin.around, 1 - worn.skin.around)
    colour = worn.colour / worn.colour.sum(axis=2, keepdims=True)
    top = colour[(along > 0.8) & (along < 0.92)][:, around > 0.4].mean(axis=(0, 1))
    side = colour[(along > 0.72) & (along < 0.88)][:, (around > 0.07) & (around < 0.12)].mean(axis=(0, 1))
    assert top[0] > 0.6 and side[0] < 0.45  # red above, white below
    assert worn.sure[(along > 0.8) & (along < 0.95)][:, around > 0.1].mean() > 0.6
    assert worn.relief.min() > -4 and worn.relief.max() < 4


def test_shoes_bring_their_colours(worn):
    data = worn.colours(["a", "b", "c", "d"], [(900, 1200)] * 4)
    assert set(data) == {"points", "normals", "light", "sure", "a", "b", "d"}
    shown = np.unpackbits(data["a"], count=900 * 1200).reshape(900, 1200)
    assert 0.002 < shown.mean() < 0.1
    painted = Painted(*(data[k].astype(float) for k in ("points", "normals", "light", "sure")))
    body = syn.body_scan(step=8.0)
    rays = Renderer(body)
    pose = Pose(
        np.array([0, 1580.0, 0]),
        looking(0),
        np.array([450.0, 130]),
        0.8,
        focal_px(900, 1500, None),
        900,
        1500,
    )
    hit = rays.cast(pose.camera())
    grey = np.where(hit.mask[..., None], 0.2, 0.9) * np.ones(3)
    shot = Shot(to_light(to_srgb(grey)), np.where(hit.mask, CLOTHES, BACKGROUND).astype(np.uint8), pose, pose)
    head, neck = np.array([0, 1580.0, 0]), np.array([0, 1450.0, 0])
    painter = Painter(body, rays, [shot], head, neck, painted=painted)
    best = np.argsort(-painted.sure)[:50]
    colours, known = painter.paint(painted.points[best], painted.normals[best])
    np.testing.assert_array_equal(colours, to_srgb(painted.light[best]))
    np.testing.assert_allclose(known, painted.sure[best])


def test_says_when_no_photo_shows_the_shoes():
    rgb, labels, pose = shoe_photo(0, 0.0)
    with pytest.raises(ShoeError, match="No photo"):
        rebuild(standing(), [(np.full_like(rgb, 120), labels, pose), None])


# ---- hair

HEAD, NECK = np.zeros(3), np.array([0.0, -130, 0])


def hair_photo(yaw: float, rays: Renderer, hair: int = HAIR) -> Shot:
    """A ball whose upper half has hair, with dark and light strands that run downwards."""
    pose = Pose(HEAD, looking(yaw), np.array([400.0, 400]), 3.0, 4000.0, 800, 800)
    hit = rays.cast(pose.camera())
    p = np.nan_to_num(hit.points)
    turn = np.arctan2(p[..., 0], p[..., 2])
    strands = 0.12 * (1 + 0.5 * np.sin(40 * turn))
    top = hit.mask & (p[..., 1] > 0)
    light = np.full((800, 800, 3), 0.9, np.float32)
    light[hit.mask] = 0.5
    light[top] = strands[top][:, None]
    labels = np.where(top, hair, np.where(hit.mask, FACE_SKIN, BACKGROUND)).astype(np.uint8)
    return Shot(light, labels, pose, None)


def test_hair_gets_strands_that_run_as_in_the_photos():
    mesh = ball(steps=160)
    rays = Renderer(mesh)
    done = comb(mesh, rays, [hair_photo(y, rays) for y in (0, 90, -90)], HEAD, NECK)
    state = analyse(done.mesh)
    assert state.watertight and state.components == 1 and not crossing_faces(done.mesh).any()
    assert done.area == pytest.approx(2 * np.pi * 80**2, rel=0.25) and 0.5 < done.seen <= 1
    v = done.mesh.vertices
    height = np.linalg.norm(v, axis=1) - 80
    assert np.abs(height[v[:, 1] < -12]).max() < 0.2 and np.abs(height).max() < 3
    hair = (v[:, 1] > 25) & (v[:, 1] < 55)
    assert height[hair].std() > 0.3
    # Along a strand the height stays, across it changes.
    from scipy.spatial import cKDTree

    tree = cKDTree(v)
    at = v[hair][::50]
    around = np.stack([at[:, 2], 0 * at[:, 0], -at[:, 0]], axis=1)
    around /= np.linalg.norm(around, axis=1, keepdims=True)
    down = np.cross(at / np.linalg.norm(at, axis=1, keepdims=True), around)
    here = height[tree.query(at)[1]]
    along, across = (np.abs(height[tree.query(at + 3 * way)[1]] - here).mean() for way in (down, around))
    assert across > 1.6 * along


def test_strength_decides_how_far_strands_stand_out():
    mesh = ball(steps=160)
    rays = Renderer(mesh)
    shots = [hair_photo(0, rays)]
    weak, strong = (comb(mesh, rays, shots, HEAD, NECK, s).mesh.vertices for s in (0.5, 1.5))
    spread = [np.std(np.linalg.norm(v[v[:, 1] > 25], axis=1)) for v in (weak, strong)]
    assert spread[1] > 1.8 * spread[0]


def test_says_when_there_is_no_hair():
    mesh = ball()
    rays = Renderer(mesh)
    with pytest.raises(HairError):
        comb(mesh, rays, [hair_photo(0, rays, FACE_SKIN)], HEAD, NECK)


def test_horns_that_no_photo_shows_are_removed():
    plain = manifold3d.Manifold.sphere(80, 96)
    horn = manifold3d.Manifold.sphere(8, 32).translate((45, 82, 0))
    neck = manifold3d.Manifold.cylinder(40, 5, 5, 32).rotate((-90, 0, 0)).translate((45, 45, 0))
    mesh = mesh_of((plain + horn + neck).refine_to_length(4))
    shots = [hair_photo(y, Renderer(ball())) for y in (0, 90)]
    clean = carve(mesh, shots, HEAD)
    assert analyse(clean).watertight and np.linalg.norm(clean.vertices, axis=1).max() < 86
    same = ball()
    assert carve(same, shots, HEAD) is same


# ---- in a project


def test_settings_of_older_versions_are_understood():
    for switch, source in ((True, "local"), (False, "scan")):
        old = RebuildSettings.model_validate({"hair": 1.0, "shoes": switch})
        assert old.shoes == source and old.hands == "scan" and not old.sends
    assert not RebuildSettings(hair=0, hair_from="meshy", shoes="scan").sends


def test_corrections_start_from_the_rebuilt_model(tmp_path):
    store = Store.create(tmp_path / "a.scanproj")
    put_merged(store, ball())
    assert store.base() == store.current() == ("merged", "abc")
    refined = dict(merged_revision="abc", passes=[], stopped="", dollars=0)
    store.save_refined(Refinement(revision="def", **refined))
    assert store.current() == ("refined", "def")
    made = Rebuilt(
        merged_revision="abc",
        revision="fed",
        settings=RebuildSettings(),
        photos=[],
        hair_seen=0.5,
        triangles=1,
        size=(1, 1, 1),
    )
    store.save_mesh("rebuilt", "clean", "fed", ball())
    store.save_rebuilt(made)
    # Those corrections were made for the other shape. They are kept, but not shown as if they fitted.
    assert store.current() == store.base() == ("rebuilt", "fed") and store.refined().revision is None
    store.save_refined(Refinement(revision="def", base_revision="fed", **refined))
    assert store.current() == ("refined", "def") and store.load().rebuilt == made
    put_merged(store, ball(), "bca")
    assert store.rebuilt() is None and store.current() == ("merged", "bca")
    assert not (store.path / "rebuilt").exists()


def test_rebuilding_keeps_corrections_and_can_be_undone(tmp_path, monkeypatch):
    from PIL import Image

    from scan_engine.api.schemas import (
        AdjustRequest,
        ImportPhotosRequest,
        MatchPhotosRequest,
        PaintRequest,
        RebuildRequest,
        Touch,
    )
    from scan_engine.geometry.export import wall_thickness
    from scan_engine.vision import paint
    from scan_engine.vision.render import shade_clay

    store = Store.create(tmp_path / "a.scanproj")
    ctx = tasks.Context(store, lambda *_: None)
    mesh = syn.body_scan(step=5.0)

    def ask(hair, shoes="scan"):
        tasks.rebuild(RebuildRequest(kind="rebuild", settings=RebuildSettings(hair=hair, shoes=shoes)), ctx)

    with pytest.raises(tasks.UserError, match="Merge the scans first"):
        ask(1)
    put_merged(store, mesh, head=(0.0, 1580.0, 0.0))
    store.save_view("merged", "abc", mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    store.save_thickness("abc", wall_thickness(mesh, Renderer(mesh), mesh.vertices.astype(np.float32)))
    with pytest.raises(tasks.UserError, match="Match the photos"):
        ask(1)
    ask(0)
    assert store.rebuilt() is None

    camera = Camera(np.array([60.0, 1620, 1300]), np.array([0, 1560, 0.0]), 900, 1200, focal_px=2200)
    hit = Renderer(mesh).cast(camera)
    Image.fromarray(shade_clay(hit, camera)).save(tmp_path / "Jan.png")
    tasks.import_photos(ImportPhotosRequest(kind="import_photos", paths=[str(tmp_path / "Jan.png")]), ctx)
    tasks.match_photos(MatchPhotosRequest(kind="match_photos"), ctx)
    top = hit.mask & (np.nan_to_num(hit.points[..., 1]) > 1630)
    labels = np.where(top, HAIR, np.where(hit.mask, FACE_SKIN, BACKGROUND)).astype(np.uint8)
    monkeypatch.setattr(paint, "classes", lambda rgb: labels.copy())

    ask(1)
    first = store.rebuilt()
    assert store.current() == ("rebuilt", first.revision) and store.refined() is None
    assert first.triangles > len(mesh.faces) + 5000 and 0 < first.hair_seen <= 1
    match = store.photos()[0].match
    assert match.merged_revision == first.revision and match.sure
    assert len(store.load_view("rebuilt")[0]) * 4 == store.thickness_file().stat().st_size
    tasks.paint(PaintRequest(kind="paint"), ctx)
    assert store.colours_file("rebuilt").exists()

    nose = mesh.vertices[np.argmax(mesh.vertices[:, 2] - 1e3 * (np.abs(mesh.vertices[:, 1] - 1560) > 25))]
    touch = Touch(id="t", tool="raise", points=[tuple(nose)], ways=[(0, 0, 1)], radius=12, amount=2)
    tasks.adjust(AdjustRequest(kind="adjust", touches=[touch]), ctx)
    assert store.current()[0] == "refined" and store.refined().base_revision == first.revision

    def nose_is_raised():
        return (
            store.load_mesh("refined", "clean").vertices[:, 2]
            - store.load_mesh(store.base()[0], "clean").vertices[:, 2]
        ).max()

    raised = nose_is_raised()
    assert raised == pytest.approx(2, abs=0.3)
    ask(0.6)
    second = store.rebuilt()
    assert second.revision != first.revision and store.refined().base_revision == second.revision
    assert store.current()[0] == "refined" and nose_is_raised() == pytest.approx(raised, abs=0.1)
    assert store.photos()[0].match.merged_revision == store.current()[1]

    with pytest.raises(tasks.UserError, match="shoes"):
        ask(1, shoes="local")
    assert store.rebuilt() == second  # a failure changes nothing
    ask(0)
    assert store.rebuilt() is None and store.base() == ("merged", "abc")
    assert store.current()[0] == "refined" and nose_is_raised() == pytest.approx(raised, abs=0.1)
    assert len(store.load_mesh("refined", "clean").faces) == len(mesh.faces)
