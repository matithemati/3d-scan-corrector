"""Starts the real service the way the desktop app does, and talks to it over HTTP."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pillow_heif
import pytest
import trimesh
from PIL import Image

from scan_engine.api.schemas import MergedModel, MergeSettings
from scan_engine.geometry.io import read_stl, weld, write_stl
from scan_engine.geometry.topology import analyse
from scan_engine.project.store import Store
from scan_engine.vision.render import Camera, Renderer, orthographic_view, shade_clay
from tests.fixtures import synthetic as syn

TOKEN = "t" * 40


@pytest.fixture(scope="module")
def service():
    env = os.environ | {"SCAN_ENGINE_TOKEN": TOKEN, "SCAN_ENGINE_ORIGINS": "app://scan"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "scan_engine", "serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
        text=True,
    )
    ready = json.loads(proc.stdout.readline())
    base = f"http://127.0.0.1:{ready['port']}"
    with httpx.Client(base_url=base, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=60) as client:
        yield client
    proc.stdin.close()  # what happens when the desktop app dies
    assert proc.wait(timeout=10) == 0


@pytest.fixture
def project(service, tmp_path):
    path = tmp_path / "Zażółć 1.scanproj"  # spaces and non-ASCII on purpose
    return service.put("/project", json={"path": str(path), "create": True}).json()


@pytest.fixture(scope="module")
def body_file(tmp_path_factory):
    """Upside down, in centimetres, with a fused floor and floating crumbs."""
    p = tmp_path_factory.mktemp("stl") / "body scan ż.stl"
    mesh = syn.add_islands(syn.body_scan(floor=True, step=8.0), 3)
    write_stl(p, mesh.transformed(syn.UPSIDE_DOWN @ syn.transform(scale=0.1)))
    return p


def follow(client, job_id):
    out = []
    with client.stream("GET", f"/jobs/{job_id}/events") as r:
        for line in r.iter_lines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def run(client, **request):
    r = client.post("/jobs", json=request)
    assert r.status_code == 202, r.text
    return follow(client, r.json()["id"])


def read_view(data: bytes):
    assert data[:4] == b"SCNV"
    version, nv, nf = np.frombuffer(data, "<u4", 3, 4)
    vertices = np.frombuffer(data, "<f4", nv * 3, 16).reshape(-1, 3)
    faces = np.frombuffer(data, "<u4", nf * 3, 16 + 12 * nv).reshape(-1, 3)
    assert version == 1 and len(data) == 16 + 12 * (nv + nf)
    return vertices, faces


def test_health(service):
    assert service.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize(
    ("headers", "code"),
    [({"Authorization": "Bearer nope"}, 401), ({"Authorization": ""}, 401), ({"Host": "evil.example"}, 403)],
)
def test_rejects_outsiders(service, headers, code):
    assert service.get("/health", headers=headers).status_code == code


def test_cors_only_for_the_app(service):
    header = "access-control-allow-origin"
    assert service.get("/health", headers={"Origin": "app://scan"}).headers[header] == "app://scan"
    assert header not in service.get("/health", headers={"Origin": "https://x.example"}).headers


def test_scan_from_import_to_changed_settings(service, project, body_file):
    events = run(service, kind="import_scan", role="body", path=str(body_file))
    progress = [e["progress"] for e in events]
    assert progress == sorted(progress)
    assert events[-1]["state"] == "succeeded", events[-1]

    scan = service.get("/project").json()["body"]
    assert scan["settings"] | {"up": "-y", "facing": "-z", "unit": "cm"} == scan["settings"]
    assert scan["detected"]["orientation_from"] == "face" and scan["detected"]["unit_clear"]
    assert scan["diagnostics"]["small_components"] == 3
    assert scan["diagnostics"]["self_intersecting_faces"] is None
    assert scan["clean"]["floor_removed"] and scan["clean"]["watertight"]
    assert scan["clean"]["size"][1] == pytest.approx(syn.HEIGHT, abs=12)
    vertices, faces = read_view(service.get("/project/models/body/view").content)
    assert faces.max() < len(vertices) and vertices[:, 1].min() == pytest.approx(0, abs=0.5)

    assert run(service, kind="check_scan", role="body")[-1]["state"] == "succeeded"
    diagnostics = service.get("/project").json()["body"]["diagnostics"]
    assert (diagnostics["self_intersecting_faces"], diagnostics["non_manifold_vertices"]) == (0, 0)

    settings = scan["settings"] | {"remove_floor": False, "correction": 1.1}
    assert run(service, kind="prepare_scan", role="body", settings=settings)[-1]["state"] == "succeeded"
    changed = service.get("/project").json()["body"]
    assert changed["clean"]["size"][0] > 1100 and changed["revision"] != scan["revision"]
    assert changed["diagnostics"] == diagnostics  # findings on the raw file are kept
    assert changed["detected"] == scan["detected"]

    # Reopening gives the same project, and old meshes don't pile up.
    path = project["path"]
    assert service.put("/project", json={"path": path}).json()["body"] == changed
    assert len(os.listdir(os.path.join(path, "body"))) == 4

    assert service.delete("/project/scans/body").json()["body"] is None
    assert service.get("/project/models/body/view").status_code == 404


def test_merge_through_the_service(service, project, tmp_path):
    missing = run(service, kind="merge", settings={})[-1]
    assert missing["state"] == "failed" and "Import both" in missing["error"]
    body, face = tmp_path / "b.stl", tmp_path / "f.stl"
    write_stl(body, syn.body_scan(step=5.0))
    write_stl(
        face, syn.face_scan(step=3.0).transformed(syn.transform(euler_deg=(4, 5, 3), offset=(20, 9, 5)))
    )
    for role, path in (("body", body), ("face", face)):
        assert run(service, kind="import_scan", role=role, path=str(path))[-1]["state"] == "succeeded"
    events = run(service, kind="merge", settings={"seam_offset_mm": -3})
    assert events[-1]["state"] == "succeeded", events[-1]
    progress = [e["progress"] for e in events]
    assert progress == sorted(progress)
    state = service.get("/project").json()
    merged = state["merged"]
    assert merged["body_revision"] == state["body"]["revision"] and merged["fit_mm"] < 0.5
    assert merged["size"][1] == pytest.approx(state["body"]["clean"]["size"][1], abs=0.01)
    vertices, faces = read_view(service.get("/project/models/merged/view").content)
    assert faces.max() < len(vertices)
    seam = np.array(merged["seam"])
    assert np.linalg.norm(seam - merged["head"], axis=1).max() < 200


def test_export_through_the_service(service, project, tmp_path):
    out = tmp_path / "print me.stl"
    assert "Merge the scans first" in run(service, kind="export", path=str(out), settings={})[-1]["error"]
    body, face = tmp_path / "b.stl", tmp_path / "f.stl"
    write_stl(body, syn.body_scan(step=5.0))
    write_stl(face, syn.face_scan(step=3.0))
    for role, path in (("body", body), ("face", face)):
        assert run(service, kind="import_scan", role=role, path=str(path))[-1]["state"] == "succeeded"
    assert run(service, kind="merge", settings={})[-1]["state"] == "succeeded"

    merged = service.get("/project").json()["merged"]
    shown, _ = read_view(service.get("/project/models/merged/view").content)
    thickness = np.frombuffer(service.get("/project/merged/thickness").content, "<f4")
    assert len(thickness) == len(shown) and np.median(thickness) > 20
    before, _ = read_view(service.get("/project/models/before/view").content)
    assert before[:, 1].max() == pytest.approx(shown[:, 1].max(), abs=0.5)
    assert service.get("/project/models/export/view").status_code == 404

    settings = {"height_mm": 180, "triangles": 20_000, "face_detail": 0.5}
    events = run(service, kind="export", path=str(out), settings=settings)
    assert events[-1]["state"] == "succeeded", events[-1]
    exported = service.get("/project").json()["exported"]
    tris = read_stl(out).triangles
    size = np.ptp(tris.reshape(-1, 3), axis=0)
    assert size[2] == pytest.approx(180, abs=0.01)  # stands upright in a slicer
    assert exported["triangles"] == len(tris) <= 20_000
    assert exported["file_bytes"] == out.stat().st_size
    assert exported["merged_revision"] == merged["revision"] and exported["deviation_mm"] < 0.2
    assert analyse(weld(tris)).watertight
    assert read_view(service.get("/project/models/export/view").content)[0][:, 1].max() > 1000  # life size

    out.write_text("keep me")
    failed = run(service, kind="export", path=str(tmp_path / "missing" / "x.stl"), settings={})[-1]
    assert failed["state"] == "failed" and "could not be saved" in failed["error"]
    assert out.read_text() == "keep me"
    run(service, kind="check_scan", role="face")  # the next job starts after the cleaning up
    assert not list(Path(project["path"]).glob("export/unfinished*"))


def put_merged(store: Store, mesh, revision="abc", head=(0.0, 0.0, 0.0)):
    """A project as it looks after merging, without the wait."""
    store.save_mesh("merged", "clean", revision, mesh)
    lo, hi = mesh.bounds
    numbers = dict.fromkeys(("fit_mm", "fit_most_mm", "face_scale", "seam_step_mm"), 1.0)
    counts = dict.fromkeys(("triangles", "holes_filled", "crossings_fixed"), 1)
    names = {"revision": revision, "body_revision": "x", "face_revision": "y"}
    place = {"seam": [(0, 0, 1), (1, 0, 1), (0, 1, 1)], "head": head, "size": tuple(hi - lo)}
    store.save_merged(MergedModel(**names, **numbers, **counts, **place, settings=MergeSettings()))


def test_cancelling_an_export_leaves_nothing_behind(service, project, tmp_path):
    """Cancel while the file is being written, which is when it is largest."""
    store = Store(project["path"])
    put_merged(store, syn.body_scan(step=3.0))

    out = tmp_path / "x.stl"
    out.write_text("keep me")
    job = service.post(
        "/jobs", json={"kind": "export", "path": str(out), "settings": {"encoding": "ascii"}}
    ).json()
    deadline = time.monotonic() + 30
    while not any(f.stat().st_size > 1_000_000 for f in store.draft.glob("*")):
        assert time.monotonic() < deadline, service.get(f"/jobs/{job['id']}").json()
        time.sleep(0.005)
    assert service.delete(f"/jobs/{job['id']}").json()["state"] == "cancelled"
    run(service, kind="check_scan", role="face")  # the next job starts after the cleaning up
    assert not store.draft.exists() and out.read_text() == "keep me"
    assert service.get("/project").json()["exported"] is None

    store.draft.mkdir()
    (store.draft / "x.obj").write_text("left by a crash")
    service.put("/project", json={"path": project["path"], "create": False})
    assert not store.draft.exists()


def test_photos(service, project, tmp_path):
    """Clay renders stand in for photos: the detector handles them the same way."""
    pillow_heif.register_heif_opener()
    mesh = syn.body_scan(step=5.0)
    camera = orthographic_view(np.array([-130.0, 1400, -130]), np.array([130.0, 1720, 140]), 0, 900)
    front = Image.fromarray(shade_clay(Renderer(mesh).cast(camera), camera))
    paths = []
    for name in ("front.png", "front.heic", "front.webp", "sideways.jpg"):
        paths.append(tmp_path / name)
        if name == "sideways.jpg":  # stored rotated, with an EXIF note saying so
            exif = Image.Exif()
            exif[0x0112] = 6
            front.rotate(90, expand=True).save(paths[-1], exif=exif)
        else:
            front.save(paths[-1])
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"nonsense")
    last = run(service, kind="import_photos", paths=[str(p) for p in [*paths, broken, paths[0]]])[-1]
    assert last["state"] == "succeeded", last
    assert last["notes"] == ["broken.jpg: the image could not be read", "front.png: already in the project"]

    photos = service.get("/project").json()["photos"]
    assert [p["source_name"] for p in photos] == sorted(p.name for p in paths)
    assert {(p["width"], p["height"]) for p in photos} == {front.size}
    assert {p["tags"]["angle"] for p in photos} == {"front"}

    photo = photos[0]["id"]
    assert service.get(f"/project/photos/{photo}/thumb").headers["content-type"] == "image/jpeg"
    tags = {"angle": "left_profile", "framing": "close_up"}
    tagged = service.put(f"/project/photos/{photo}/tags", json=tags).json()["photos"][0]
    assert tagged["tags"] == tags | {"side": "both"} and tagged["confirmed"]
    assert len(service.delete(f"/project/photos/{photo}").json()["photos"]) == 3
    assert service.get(f"/project/photos/{photo}/thumb").status_code == 404
    assert service.delete("/project/photos/unknown").status_code == 404
    assert service.delete("/project/photos/..%2Fproject").status_code in (404, 405)

    last = run(service, kind="import_photos", paths=[str(broken)])[-1]
    assert last["state"] == "failed" and "could not be read" in last["error"]


def test_photos_are_matched_with_the_model(service, project, tmp_path):
    store = Store(project["path"])
    mesh = syn.body_scan(step=5.0)
    camera = Camera(np.array([150.0, 1650, 1300]), np.array([0, 1560, 0.0]), 900, 1200, focal_px=2200)
    Image.fromarray(shade_clay(Renderer(mesh).cast(camera), camera)).save(tmp_path / "a.png")
    Image.fromarray(np.full((300, 300, 3), 90, np.uint8)).save(tmp_path / "wall.png")
    assert run(service, kind="import_photos", paths=[str(tmp_path / "a.png")])[-1]["state"] == "succeeded"
    assert "Merge the scans first" in run(service, kind="match_photos")[-1]["error"]

    put_merged(store, mesh, head=(0.0, 1580.0, 0.0))
    assert run(service, kind="import_photos", paths=[str(tmp_path / "wall.png")])[-1]["state"] == "succeeded"
    last = run(service, kind="match_photos")[-1]
    assert last["state"] == "succeeded" and last["notes"] == ["wall.png: No face was found in this photo."]
    photo, wall = service.get("/project").json()["photos"]
    match = photo["match"]
    assert wall["match"] is None and match["merged_revision"] == "abc"
    seen = Camera(
        *(np.array(match["head"][k]) for k in ("eye", "target")), 900, 1200, match["head"]["focal_px"]
    )
    seen.up = tuple(match["head"]["up"])
    nose = np.array([[0.0, 1580, 117]])
    assert np.linalg.norm(seen.project(nose) - camera.project(nose)) < 15
    for size in ("head", "body"):
        picture = service.get(f"/project/photos/{photo['id']}/{size}")
        assert picture.headers["content-type"] == "image/png"
    assert service.get(f"/project/photos/{wall['id']}/head").status_code == 404

    # Up to date, so only the photo without a match is tried again.
    assert "No photo could be matched" in run(service, kind="match_photos")[-1]["error"]

    spots = np.array([[0, 1580, 117], [0, 1700, 0], [78, 1580, 0], [0, 1495, 80], [50, 1618, 84.0]])
    pixels = camera.project(spots)
    pins = [{"model": m.tolist(), "photo": p.tolist()} for m, p in zip(spots, pixels, strict=True)]
    last = run(service, kind="match_photos", photo=photo["id"], pins=pins, lens_35mm=60)[-1]
    assert last["state"] == "succeeded", last
    again = service.get("/project").json()["photos"][0]["match"]
    assert len(again["pins"]) == 5 and again["lens_35mm"] == 60 and again["sure"]

    colours_and_files(service, store, tmp_path)

    assert "no longer in the project" in run(service, kind="match_photos", photo="gone")[-1]["error"]
    for bad in ({"photo": photo["id"], "pins": pins[:2]}, {"pins": pins}, {"photo": "x", "lens_35mm": 1}):
        assert service.post("/jobs", json={"kind": "match_photos", **bad}).status_code == 422


def colours_and_files(service, store, folder):
    """Carries on with a matched photo: colours the model and exports it in every format."""
    textured = {"format": "glb", "textured": True, "triangles": 20_000, "texture_px": 2048}
    glb = str(folder / "a.glb")
    last = run(service, kind="export", path=glb, settings=textured)[-1]
    assert "Create them again" in last["error"] and not Path(glb).exists()

    view = store.load_mesh("merged", "clean")
    store.save_view("merged", "abc", view.vertices.astype(np.float32), view.faces.astype(np.uint32))
    assert service.get("/project/models/merged/colours").status_code == 404
    last = run(service, kind="paint")[-1]
    assert last["state"] == "succeeded", last
    project = service.get("/project").json()
    texture = project["texture"]
    assert texture["model_revision"] == "abc" and texture["photos"] == [project["photos"][0]["id"]]
    assert 0.4 < texture["filled"] < 0.95  # one photo from the front, which ends at the chest
    colours = np.frombuffer(service.get("/project/models/merged/colours").content, np.uint8).reshape(-1, 4)
    assert len(colours) == len(view.vertices)
    nose = np.linalg.norm(view.vertices - [0, 1580, 117], axis=1) < 12
    assert colours[nose, 3].min() > 200 and colours[view.vertices[:, 1] < 300, 3].max() == 0

    last = run(service, kind="export", path=glb, settings=textured)[-1]
    assert last["state"] == "succeeded", last
    exported = service.get("/project").json()["exported"]
    (read,) = trimesh.load(glb).geometry.values()
    assert exported["triangles"] == len(read.faces) and exported["others"] == []
    assert abs(np.ptp(read.bounds[:, 1]) - 1.7) < 0.02  # metres
    count = len(service.get("/project/models/export/colours").content) // 4
    assert count == len(read_view(service.get("/project/models/export/view").content)[0])

    obj = {**textured, "format": "obj", "up": "y", "height_mm": 100}
    last = run(service, kind="export", path=str(folder / "a b.obj"), settings=obj)[-1]
    assert last["state"] == "succeeded", last
    exported = service.get("/project").json()["exported"]
    assert [Path(p).name for p in exported["others"]] == ["a_b.mtl", "a_b-texture.jpg"]
    assert exported["file_bytes"] == sum(
        Path(p).stat().st_size for p in [exported["path"], *exported["others"]]
    )
    read = trimesh.load(exported["path"])
    assert np.asarray(read.visual.material.image).shape == (2048, 2048, 3)
    assert abs(np.ptp(read.bounds[:, 1]) - 100) < 0.5

    for bad in ({"format": "stl", "textured": True}, {"format": "glb", "texture_px": 100}):
        request = {"kind": "export", "path": glb, "settings": bad}
        assert service.post("/jobs", json=request).status_code == 422
    # Another match means other colours.
    store.save_texture(store.texture().model_copy(update={"model_revision": "old"}))
    assert service.get("/project/models/merged/colours").status_code == 404
    assert "Create them again" in run(service, kind="export", path=glb, settings=textured)[-1]["error"]


def test_bad_file_keeps_the_previous_scan(service, project, tmp_path):
    good = tmp_path / "good.stl"
    write_stl(good, syn.face_scan(step=6.0))
    assert run(service, kind="import_scan", role="face", path=str(good))[-1]["state"] == "succeeded"
    before = service.get("/project").json()
    bad = tmp_path / "x.stl"
    bad.write_text("nonsense")
    for path, text in ((bad, "not a valid STL"), (tmp_path / "missing.stl", "could not be found")):
        last = run(service, kind="import_scan", role="face", path=str(path))[-1]
        assert last["state"] == "failed" and text in last["error"]
    assert service.get("/project").json() == before


def test_cancel_running_and_queued_jobs(service, project, body_file):
    request = {"kind": "import_scan", "role": "body", "path": str(body_file)}
    first, second = (service.post("/jobs", json=request).json() for _ in range(2))
    for job in (second, first):
        assert service.delete(f"/jobs/{job['id']}").json()["state"] == "cancelled"
    t = time.monotonic()
    assert [follow(service, j["id"])[-1]["state"] for j in (first, second)] == ["cancelled"] * 2
    assert time.monotonic() - t < 2
    assert service.get("/project").json()["body"] is None
    # The queue still works afterwards.
    assert "Import this scan first" in run(service, kind="check_scan", role="face")[-1]["error"]


def test_projects_that_cannot_be_opened(service, tmp_path):
    def put(path, create=False):
        return service.put("/project", json={"path": str(path), "create": create})

    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x.txt").write_text("mine")
    assert "already exists" in put(tmp_path / "full", create=True).json()["detail"]
    assert "not a 3D Scan Corrector project" in put(tmp_path / "full").json()["detail"]
    (tmp_path / "full" / "project.json").write_text('{"version": 99}')
    assert "different version" in put(tmp_path / "full").json()["detail"]


def test_unknown_fields_jobs_and_impossible_settings(service, project):
    good = {"kind": "import_scan", "role": "body", "path": "x"}
    assert service.post("/jobs", json=good | {"oops": 1}).status_code == 422
    settings = {"up": "+y", "facing": "-y", "unit": "mm"}
    request = {"kind": "prepare_scan", "role": "body", "settings": settings}
    assert service.post("/jobs", json=request).status_code == 422
    assert service.get("/jobs/none").status_code == 404
