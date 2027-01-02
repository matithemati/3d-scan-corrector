"""Refinement through the real service, with a stand-in for Claude that the real SDK talks to."""

import json
import os
import subprocess
import sys

import httpx
import numpy as np
import pytest
from PIL import Image

from scan_engine.geometry.io import read_stl
from scan_engine.project.store import Store
from scan_engine.vision.render import Camera, Renderer, shade_clay
from tests.fixtures import synthetic as syn
from tests.fixtures.fake_claude import (
    GOOD_KEY,
    FakeClaude,
    error,
    fix,
    marked_fix,
    marked_plan,
    message,
    plan,
)
from tests.integration.test_service import follow, put_merged, read_view, run
from tests.unit.test_match import head

TOKEN = "r" * 40
REFINE = {"kind": "refine", "model": "claude-sonnet-5-6", "passes": 1, "fallback": True, "most_dollars": 9}


@pytest.fixture(scope="module")
def fake():
    server = FakeClaude()
    yield server
    server.close()


@pytest.fixture(scope="module")
def service(fake, tmp_path_factory):
    log = tmp_path_factory.mktemp("log") / "engine.log"
    env = os.environ | {
        "SCAN_ENGINE_TOKEN": TOKEN,
        "SCAN_ENGINE_TEST_API": fake.url,
        "ANTHROPIC_LOG": "debug",
    }
    with open(log, "w") as out:
        proc = subprocess.Popen(
            [sys.executable, "-m", "scan_engine", "serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=out,
            env=env,
            text=True,
        )
        port = json.loads(proc.stdout.readline())["port"]
        auth = {"Authorization": f"Bearer {TOKEN}"}
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=auth, timeout=60) as client:
            yield client
        proc.stdin.close()
        assert proc.wait(timeout=10) == 0
    text = log.read_text()
    assert GOOD_KEY not in text and "base64" not in text  # neither the key nor a photo


@pytest.fixture(scope="module")
def matched(service, tmp_path_factory):
    """A project whose photo shows a wider jaw than the model has."""
    folder = tmp_path_factory.mktemp("refine")
    path = folder / "a.scanproj"
    service.put("/project", json={"path": str(path), "create": True})
    put_merged(Store(path), syn.body_scan(step=5.0), head=(0.0, 1580.0, 0.0))
    views = Store(path)
    mesh = views.load_mesh("merged", "clean")
    views.save_view("merged", "abc", mesh.vertices.astype(np.float32), mesh.faces.astype(np.uint32))
    views.save_thickness("abc", np.full(len(mesh.vertices), 50, np.float32))
    camera = Camera(np.array([60.0, 1620, 1300]), np.array([0, 1560, 0.0]), 900, 1200, focal_px=2200)
    rays = Renderer(head(syn.FaceShape(jaw_width=60.0)))
    Image.fromarray(shade_clay(rays.cast(camera), camera)).save(folder / "Jan.png")
    run(service, kind="import_photos", paths=[str(folder / "Jan.png")])
    last = run(service, kind="match_photos")[-1]
    assert last["state"] == "succeeded", last
    return path


def test_the_key_is_kept_and_never_shown(service, fake):
    assert service.get("/key").json() == {"saved": False}
    asked = {"model": "claude-sonnet-5-6"}
    assert "Add your Anthropic API key" in service.post("/key/test", json=asked).json()["detail"]
    r = service.put("/key", json={"key": "hello"})
    assert r.status_code == 400 and "sk-ant-" in r.json()["detail"]
    assert service.put("/key", json={"key": f" {GOOD_KEY}\n"}).json() == {"saved": True}
    assert service.get("/key").json() == {"saved": True}
    assert service.post("/key/test", json=asked).json() == {"saved": True}
    service.put("/key", json={"key": "sk-ant-wrong-0123456789-wrong"})
    assert "doesn't accept" in service.post("/key/test", json=asked).json()["detail"]
    assert service.delete("/key").json() == {"saved": False}
    assert service.get("/key", headers={"Authorization": ""}).status_code == 401


def test_refining_switching_and_exporting(service, fake, matched, tmp_path):
    r = service.post("/jobs", json=REFINE)
    assert r.status_code == 400 and "API key" in r.json()["detail"]
    service.put("/key", json={"key": GOOD_KEY})
    query = {"model": "claude-sonnet-5-6", "passes": 2, "fallback": True}
    estimate = service.get("/project/refinement/estimate", params=query).json()
    assert estimate["photos"] == 1 and 0 < estimate["usual_dollars"] < estimate["most_dollars"] < 3

    # The second pass finds nothing, so the third is never asked for.
    fake.replies = [plan(fix("jaw", "apart", 2.0)), fake.prefers("after"), plan()]
    events = run(service, **REFINE | {"passes": 3, "most_dollars": estimate["most_dollars"]})
    assert events[-1]["state"] == "succeeded", events[-1]
    first = Store(matched).refined().passes[0]
    assert first.fixes[0].outcome == "kept", first
    assert any("Pass 1 of 3" in e["message"] for e in events) and not fake.replies
    assert GOOD_KEY not in json.dumps(events)
    project = service.get("/project").json()
    refined = project["refined"]
    assert len(refined["passes"]) == 2 and "nothing more to correct" in refined["stopped"]
    assert refined["dollars"] == pytest.approx(0.09) and refined["merged_revision"] == "abc"
    f = refined["passes"][0]["fixes"][0]
    assert f["on"] and f["mm"] > 0.3 and f["photo"] == project["photos"][0]["id"]
    # The photo is measured against the new shape, with the same camera.
    match = project["photos"][0]["match"]
    assert match["merged_revision"] == refined["revision"]

    old, faces = read_view(service.get("/project/models/merged/view").content)
    new, same = read_view(service.get("/project/models/refined/view").content)
    np.testing.assert_array_equal(faces, same)
    moved = np.linalg.norm(new - old, axis=1)
    assert 0.3 < moved.max() < 4 and (moved > 0).mean() < 0.4
    mesh = Store(matched).load_mesh("refined", "clean")
    np.testing.assert_allclose(new, mesh.vertices, atol=0.02)  # here the screen copy has every point
    assert len(service.get("/project/merged/thickness").content) == 4 * len(new)

    out = tmp_path / "refined.stl"
    assert run(service, kind="export", path=str(out), settings={"up": "y"})[-1]["state"] == "succeeded"
    exported = service.get("/project").json()["exported"]
    assert exported["merged_revision"] == refined["revision"]
    points = read_stl(out).triangles.reshape(-1, 3)
    assert np.ptp(points[:, 1]) == pytest.approx(np.ptp(mesh.vertices[:, 1]), abs=0.01)

    # Off, and the merged model is current again. On, and the same shape is back.
    assert adjust(service, fixes={f["id"]: {"on": False}})[-1]["state"] == "succeeded"
    project = service.get("/project").json()
    assert project["refined"]["revision"] is None and not project["refined"]["passes"][0]["fixes"][0]["on"]
    assert project["photos"][0]["match"]["merged_revision"] == "abc"
    assert service.get("/project/models/refined/view").status_code == 404
    assert adjust(service, fixes={f["id"]: {"on": True}})[-1]["state"] == "succeeded"
    again = Store(matched).load_mesh("refined", "clean")
    np.testing.assert_array_equal(again.vertices, mesh.vertices)
    assert len(list((matched / "refined").glob("clean-*.npz"))) == 1


def adjust(service, **request):
    return run(service, kind="adjust", **request)


def reach_of(store: Store) -> float:
    """How far the current model is from the merged one."""
    move = store.load_mesh(store.current()[0], "clean").vertices - store.load_mesh("merged", "clean").vertices
    return float(np.linalg.norm(move, axis=1).max())


def test_the_user_decides_how_strong_a_correction_is(service, matched):
    store = Store(matched)
    f = store.refined().passes[0].fixes[0]
    usual = reach_of(store)
    assert adjust(service, fixes={f.id: {"on": True, "mm": f.mm / 2}})[-1]["state"] == "succeeded"
    assert reach_of(store) == pytest.approx(usual / 2, rel=0.05)
    saved = store.refined().passes[0].fixes[0]
    assert saved.user_mm == pytest.approx(f.mm / 2, abs=0.01) and saved.mm == f.mm
    # More than the surface can take is cut back, and the saved amount says so.
    assert adjust(service, fixes={f.id: {"on": True, "mm": 4}})[-1]["state"] == "succeeded"
    most = store.refined().passes[0].fixes[0].user_mm
    assert f.mm < most <= 4 and reach_of(store) == pytest.approx(usual * most / f.mm, rel=0.05)
    assert adjust(service, fixes={f.id: {"on": True}})[-1]["state"] == "succeeded"
    assert reach_of(store) == pytest.approx(usual, abs=1e-9)
    assert "no longer exists" in adjust(service, fixes={"x": {"on": True}})[-1]["error"]
    for bad in ({f.id: {"on": True, "mm": 16}}, {f.id: {"mm": 1}}):
        body = {"kind": "adjust", "fixes": bad}
        assert service.post("/jobs", json=body).status_code == 422


def test_retouching_by_hand_goes_on_top_and_stays_through_refining(service, fake, matched, tmp_path):
    store = Store(matched)
    claude_only = store.load_mesh("refined", "clean").vertices
    tip = store.frame("abc")[1].tolist()
    knee = [60.0, 500.0, 60.0]
    pull = {"id": "a", "tool": "move", "points": [tip], "ways": [[0, 0, 1]], "radius": 14, "amount": 2}
    smooth = {"id": "b", "tool": "smooth", "points": [knee], "radius": 30, "amount": 1}
    assert adjust(service, touches=[pull, smooth])[-1]["state"] == "succeeded"
    refined = store.refined()
    assert [t.id for t in refined.touches] == ["a", "b"] and refined.passes[0].fixes[0].on
    both = store.load_mesh("refined", "clean").vertices
    near = np.linalg.norm(claude_only - tip, axis=1).argmin()
    pulled = (both - claude_only)[near, 2]
    assert 1.4 < pulled <= 2  # the nearest point of this coarse model is a little off the tip
    match = service.get("/project").json()["photos"][0]["match"]
    assert match["merged_revision"] == refined.revision

    # Claude goes on from there, and what was done by hand stays.
    service.put("/key", json={"key": GOOD_KEY})
    fake.replies = [plan(fix("chin", "forward", 1.0)), fake.prefers("after"), plan()]
    assert run(service, **REFINE | {"passes": 2})[-1]["state"] == "succeeded"
    after = store.refined()
    assert after.touches == refined.touches and len(after.passes) > len(refined.passes)
    assert (store.load_mesh("refined", "clean").vertices - claude_only)[near, 2] > pulled - 0.3

    off = store.refined().touches
    off[0].on = False
    assert adjust(service, touches=[t.model_dump() for t in off])[-1]["state"] == "succeeded"
    assert abs((store.load_mesh("refined", "clean").vertices - claude_only)[near, 2]) < 0.3
    assert len(store.refined().touches) == 2
    assert adjust(service, touches=[])[-1]["state"] == "succeeded"
    assert store.refined().touches == []


def drawn_around(store: Store, at, wide=14.0, radius=8.0):
    """What the pencil leaves on the current model, and which of its points are clearly outside. Marks are
    kept in tenths of a millimetre."""
    v = store.load_mesh(store.current()[0], "clean").vertices
    middle = v[np.linalg.norm(v - at, axis=1).argmin()]
    points = v[np.linalg.norm(v - middle, axis=1) < wide]
    outside = np.linalg.norm(v[:, None] - points[None], axis=2).min(axis=1) > radius + 0.5
    return {"strokes": [{"points": points.tolist(), "radius": radius}]}, outside


def test_only_what_the_pencil_marked_is_corrected(service, fake, matched):
    store = Store(matched)
    service.put("/key", json={"key": GOOD_KEY})
    query = {"model": "claude-sonnet-5-6", "passes": 1, "marked": True}
    estimate = service.get("/project/refinement/estimate", params=query).json()
    assert estimate["photos"] == 1 and 0 < estimate["usual_dollars"] < estimate["most_dollars"] < 1
    before = store.load_mesh("refined", "clean").vertices
    passes = len(store.refined().passes)
    area, outside = drawn_around(store, store.frame("abc")[152])
    ask = REFINE | {
        "area": area,
        "wish": "the chin is too far back",
        "most_dollars": estimate["most_dollars"],
    }
    fake.replies = [marked_plan(marked_fix("forward", 3.0)), fake.prefers("after")]
    assert run(service, **ask)[-1]["state"] == "succeeded"
    refined = store.refined()
    assert len(refined.passes) == passes + 1 and refined.passes[-1].marked
    assert refined.passes[-1].wish == "the chin is too far back"
    f = refined.passes[-1].fixes[0]
    assert f.on and f.area.strokes[0].radius == 8
    after = store.load_mesh("refined", "clean").vertices
    moved = np.linalg.norm(after - before, axis=1)
    assert moved.max() > 0.5 and moved[outside].max() < 1e-6

    # On this computer, without Claude and without a photo of the place. The user can weaken it later.
    service.delete("/key")
    asked = len(fake.requests)
    area, outside = drawn_around(store, [60.0, 500.0, 60.0], wide=25)
    assert run(service, kind="even", area=area)[-1]["state"] == "succeeded"
    even = store.load_mesh("refined", "clean").vertices
    moved = np.linalg.norm(even - after, axis=1)
    f = store.refined().passes[-1].fixes[0]
    assert moved[outside].max() < 1e-6 and moved.max() == pytest.approx(f.mm, abs=0.02)
    assert len(fake.requests) == asked and f.change == "even"
    assert adjust(service, fixes={f.id: {"on": True, "mm": max(0.1, f.mm / 2)}})[-1]["state"] == "succeeded"
    half = store.load_mesh("refined", "clean").vertices
    assert np.linalg.norm(half - after, axis=1).max() < moved.max()
    assert adjust(service, fixes={f.id: {"on": False}})[-1]["state"] == "succeeded"
    np.testing.assert_allclose(store.load_mesh("refined", "clean").vertices, after, atol=1e-9)


def test_marks_that_cannot_be_corrected(service, fake, matched):
    service.put("/key", json={"key": GOOD_KEY})
    store = Store(matched)
    before = store.refined()
    knee, _ = drawn_around(store, [60.0, 500.0, 60.0])
    assert "No matched photo shows" in run(service, **REFINE | {"area": knee})[-1]["error"]
    nowhere = {"strokes": [{"points": [[900, 900, 900]], "radius": 8}]}
    for request in (REFINE | {"area": nowhere}, {"kind": "even", "area": nowhere}):
        assert "didn't mark anything" in run(service, **request)[-1]["error"]
    assert store.refined() == before
    for bad in ({"area": knee, "passes": 2}, {"wish": "x"}, {"area": {"strokes": []}}):
        assert service.post("/jobs", json=REFINE | bad).status_code == 422, bad


def test_impossible_retouching_changes_nothing(service, matched):
    store = Store(matched)
    before = store.refined()
    tip = store.frame("abc")[1].tolist()
    far = [
        {"id": f"t{i}", "tool": "move", "points": [[tip[0], tip[1], tip[2] + 7.0 * i]], "ways": [[0, 0, 1]]}
        | {"radius": 30, "amount": 8}
        for i in range(4)
    ]
    assert "more than 15 mm" in adjust(service, touches=far)[-1]["error"]
    assert "same number" in adjust(service, touches=[far[0], far[0]])[-1]["error"]
    assert store.refined() == before
    good = far[0]
    for bad in (
        {"ways": []},
        {"tool": "smooth"},
        {"points": []},
        {"points": [[0, 0, 1e9]]},
        {"radius": 1},
        {"amount": 0},
        {"id": "../x"},
        {"tool": "delete"},
    ):
        body = {"kind": "adjust", "touches": [good | bad]}
        assert service.post("/jobs", json=body).status_code == 422, bad


def test_a_failure_keeps_what_was_paid_for(service, fake, matched):
    service.put("/key", json={"key": GOOD_KEY})
    before = service.get("/project").json()["refined"]
    fake.replies = [error(400, "invalid_request_error", "Your credit balance is too low")]
    last = run(service, **REFINE)[-1]
    assert last["state"] == "failed" and "no credit left" in last["error"]
    assert service.get("/project").json()["refined"] == before

    fake.replies = [message("", stop="refusal")]
    last = run(service, **REFINE)[-1]
    assert "declined" in last["error"] and "This cost $0.03" in last["error"]

    # The first pass is saved although the second one fails. Earlier corrections are switched off, or there
    # may be nothing left to correct.
    off = {f["id"]: {"on": False} for p in before["passes"] for f in p["fixes"]}
    assert run(service, kind="adjust", fixes=off)[-1]["state"] == "succeeded"
    good = plan(fix("jaw", "apart", 1.0))
    fake.replies = [good, fake.prefers("after"), error(401, "authentication_error")]
    last = run(service, **REFINE | {"passes": 2})[-1]
    after = service.get("/project").json()["refined"]
    assert last["state"] == "succeeded" and "Stopped early" in last["notes"][0]
    assert len(after["passes"]) == len(before["passes"]) + 1
    assert after["dollars"] == pytest.approx(before["dollars"] + 0.06)


def test_cancelling_leaves_the_model_as_it_was(service, fake, matched):
    service.put("/key", json={"key": GOOD_KEY})
    before = service.get("/project").json()["refined"]
    job = {}

    def slow(request):
        service.delete(f"/jobs/{job['id']}")
        return plan()(request)

    fake.replies = [slow]
    job.update(service.post("/jobs", json=REFINE).json())
    assert follow(service, job["id"])[-1]["state"] == "cancelled"
    assert service.get("/project").json()["refined"] == before


def test_what_cannot_be_refined(service, fake, matched, tmp_path):
    service.put("/key", json={"key": GOOD_KEY})
    for bad in ({"passes": 6}, {"model": "gpt"}, {"most_dollars": 0}, {"key": GOOD_KEY}):
        assert service.post("/jobs", json=REFINE | bad).status_code == 422
    # Merging again starts over, since the corrections belonged to the old shape.
    store = Store(matched)
    put_merged(store, syn.body_scan(step=8.0), revision="def", head=(0.0, 1580.0, 0.0))
    assert service.get("/project").json()["refined"] is None and not (matched / "refined").exists()
    assert "Match the photos" in run(service, **REFINE)[-1]["error"]
    service.put("/project", json={"path": str(tmp_path / "empty.scanproj"), "create": True})
    assert "Merge the scans first" in run(service, **REFINE)[-1]["error"]
    assert "Merge the scans first" in adjust(service, touches=[])[-1]["error"]
    params = {"model": "claude-sonnet-5-6", "passes": 1}
    assert service.get("/project/refinement/estimate", params=params).status_code == 400
