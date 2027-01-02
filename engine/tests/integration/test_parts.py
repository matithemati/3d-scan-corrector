"""Hands, and parts from a stand-in Meshy, through the running service and its jobs."""

import json
import os
import subprocess
import sys

import httpx
import numpy as np
import pytest
from PIL import Image

from scan_engine.geometry.hand import solid
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import repair
from scan_engine.project.store import Store
from scan_engine.vision.render import Camera, Renderer, shade_clay
from tests.fixtures import synthetic as syn
from tests.fixtures.close_ups import hand_photo
from tests.fixtures.fake_meshy import GOOD_KEY, FakeMeshy, glb, picture
from tests.fixtures.hands import hand
from tests.integration.test_service import TOKEN, put_merged, run
from tests.unit.test_hands import joined, tube

AT = (300.0, 850.0, 60.0)
AS_SCANNED = {"hair": 0, "hair_from": "local", "shoes": "scan", "hands": "scan"}


@pytest.fixture(scope="module")
def meshy():
    server = FakeMeshy()
    m = solid(hand(curl=0.05), 1.0, arm_mm=60)
    server.models = [glb(m.vertices / 170, m.faces)]
    yield server
    server.close()


@pytest.fixture(scope="module")
def service(meshy, tmp_path_factory):
    log = tmp_path_factory.mktemp("log") / "engine.log"
    env = os.environ | {"SCAN_ENGINE_TOKEN": TOKEN, "SCAN_ENGINE_TEST_MESHY": meshy.url}
    env.pop("SCAN_ENGINE_TEST_API", None)
    with open(log, "w") as out:
        command = [sys.executable, "-m", "scan_engine", "serve"]
        pipes = {"stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": out}
        proc = subprocess.Popen(command, **pipes, env=env, text=True)
        port = json.loads(proc.stdout.readline())["port"]
        auth = {"Authorization": f"Bearer {TOKEN}"}
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=auth, timeout=60) as client:
            yield client
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0
    text = log.read_text()
    assert GOOD_KEY not in text and "base64" not in text


@pytest.fixture(scope="module")
def project(service, tmp_path_factory):
    """A person whose left hand is free, and a photo of them."""
    folder = tmp_path_factory.mktemp("parts")
    h = hand(at=AT)
    arm = joined(solid(h, 1.2, arm_mm=60), tube(h.joints[0] + 25 * h.arm, (170, 1360, 0), 34))
    # The face keeps all its detail for matching the photo. Repaired, as after merging.
    merged = repair(joined(syn.body_scan(step=5.0), arm, even=0))
    assert merged.printable
    m = merged.mesh
    path = folder / "a.scanproj"
    service.put("/project", json={"path": str(path), "create": True})
    store = Store(path)
    put_merged(store, m, head=(0.0, 1580.0, 0.0))
    store.save_view("merged", "abc", m.vertices.astype(np.float32), m.faces.astype(np.uint32))
    store.save_thickness("abc", np.full(len(m.vertices), 50, np.float32))
    target = np.array([90.0, 1240, 0])
    camera = Camera(target + [60, 40, 2300], target, 1760, 2720, focal_px=5760)
    Image.fromarray(shade_clay(Renderer(m).cast(camera), camera)).save(folder / "Jan.png")
    run(service, kind="import_photos", paths=[str(folder / "Jan.png")])
    last = run(service, kind="match_photos")[-1]
    assert last["state"] == "succeeded", last
    photo = store.photos()[0]
    found = photo.match
    # How sure a match is with a face of clay depends on rounding, and isn't what is tested here.
    assert found and abs(found.px_per_mm - 5760 / 2300) < 0.15, found
    store.save_match(photo.id, found.model_copy(update={"sure": True}))
    return store


def rebuild(service, may_send=False, **parts):
    return run(service, kind="rebuild", settings=AS_SCANNED | parts, may_send=may_send)[-1]


def test_the_meshy_key_is_kept_apart_and_never_shown(service, meshy):
    assert service.get("/meshy/key").json() == {"saved": False}
    assert "Add your Meshy API key" in service.get("/meshy/balance").json()["detail"]
    assert service.put("/meshy/key", json={"key": "sk-ant-" + "a" * 40}).status_code == 400
    assert service.put("/meshy/key", json={"key": f" {GOOD_KEY}\n"}).json() == {"saved": True}
    assert service.get("/key").json() == {"saved": False}
    assert service.get("/meshy/balance").json() == {"credits": 100}
    assert service.delete("/meshy/key").json() == {"saved": False}
    assert service.get("/meshy/key", headers={"Authorization": ""}).status_code == 401


def test_nothing_is_sent_without_a_yes(service, project, meshy):
    service.put("/meshy/key", json={"key": GOOD_KEY})
    settings = AS_SCANNED | {"hands": "meshy"}
    r = service.post("/jobs", json={"kind": "rebuild", "settings": settings})
    assert r.status_code == 400 and "Agree" in r.json()["detail"]
    service.delete("/meshy/key")
    r = service.post("/jobs", json={"kind": "rebuild", "settings": settings, "may_send": True})
    assert r.status_code == 400 and "Meshy API key" in r.json()["detail"]
    assert not meshy.created


def test_hands_are_made_here_or_by_meshy(service, project, meshy):
    before = len(project.load_mesh("merged", "clean").faces)
    last = rebuild(service, hands="local")
    assert last["state"] == "succeeded", last
    assert last["notes"] == ["The right hand can't be made out in the scan, so it stays as scanned."]
    made = service.get("/project").json()["rebuilt"]
    assert made["hands"] == ["left"] and made["credits"] == 0 and not meshy.created
    here = project.load_mesh("rebuilt", "clean")
    assert len(here.faces) > before

    service.put("/meshy/key", json={"key": GOOD_KEY})
    last = rebuild(service, may_send=True, hands="meshy")
    assert last["state"] == "succeeded" and len(last["notes"]) == 1, last
    made = service.get("/project").json()["rebuilt"]
    assert made["credits"] == 20 and made["settings"]["hands"] == "meshy"
    sent = picture(meshy.created[0][1])
    assert (sent[:40] == 255).all() and (sent < 250).any()  # the hand alone, on white
    theirs: Mesh = project.load_mesh("rebuilt", "clean")
    assert theirs.vertices.shape != here.vertices.shape

    # Kept, so that asking again is free.
    assert [f.suffix for f in (project.path / "meshy").iterdir()] == [".glb"]

    assert rebuild(service)["state"] == "succeeded"
    assert service.get("/project").json()["rebuilt"] is None


def test_hands_from_their_own_photos(service, project, meshy, tmp_path):
    """One photo of the left hand, and nothing of it in the photo of the person is needed."""
    path = tmp_path / "dłoń.png"
    Image.fromarray(hand_photo(hand(curl=0.03))[0]).save(path)
    Image.fromarray(np.full((400, 400, 3), 120, np.uint8)).save(tmp_path / "ściana.png")
    last = run(service, kind="import_photos", paths=[str(path), str(tmp_path / "ściana.png")], of="hands")[-1]
    assert last["state"] == "succeeded" and last["notes"] == ["ściana.png: no hand can be made out"]
    photos = service.get("/project").json()["photos"]
    mine = next(p for p in photos if p["of"] == "hands")
    assert mine["tags"]["side"] == "left" and mine["confirmed"] and len(photos) == 2
    # It is never laid over the model.
    assert run(service, kind="match_photos")[-1]["state"] == "succeeded"
    photos = {p["id"]: p for p in service.get("/project").json()["photos"]}
    assert photos[mine["id"]]["match"] is None

    last = rebuild(service, hands="local")
    assert last["state"] == "succeeded" and len(last["notes"]) == 1, last
    assert service.get("/project").json()["rebuilt"]["photos"] == [mine["id"]]

    service.put("/meshy/key", json={"key": GOOD_KEY})
    before = len(meshy.created)
    last = rebuild(service, may_send=True, hands="meshy")
    assert last["state"] == "succeeded" and len(last["notes"]) == 1, last
    made = service.get("/project").json()["rebuilt"]
    assert made["credits"] == 20 and made["photos"] == [mine["id"]] and len(meshy.created) == before + 1
    sent = picture(meshy.created[-1][1])
    assert (sent[:40] == 255).all() and (sent < 250).any()
    assert rebuild(service)["state"] == "succeeded"
    tags = mine["tags"] | {"side": "right"}
    r = service.put(f"/project/photos/{mine['id']}/tags", json=tags)
    assert r.status_code == 200 and "right" in r.text
    # The same file can be a photo of the person as well.
    assert run(service, kind="import_photos", paths=[str(path)])[-1]["state"] == "succeeded"
    same = [p for p in service.get("/project").json()["photos"] if p["source_name"] == path.name]
    assert sorted(p["of"] for p in same) == ["hands", "person"]
    for p in same:
        service.delete(f"/project/photos/{p['id']}")


def test_a_refusal_changes_nothing(service, project, meshy):
    service.put("/meshy/key", json={"key": GOOD_KEY})
    for f in (project.path / "meshy").iterdir():
        f.unlink()
    meshy.problems = [(402, "insufficient_credits")]
    last = rebuild(service, may_send=True, hands="meshy")
    assert last["state"] == "failed" and "not enough credits" in last["error"]
    assert service.get("/project").json()["rebuilt"] is None


def test_hands_can_be_made_without_any_photo(service, project):
    photo = service.get("/project").json()["photos"][0]["id"]
    try:
        assert service.delete(f"/project/photos/{photo}").status_code == 200
        assert rebuild(service, shoes="local")["state"] == "failed"
        last = rebuild(service, hands="local")
        assert last["state"] == "succeeded", last
        assert service.get("/project").json()["rebuilt"]["hands"] == ["left"]
    finally:
        rebuild(service)
