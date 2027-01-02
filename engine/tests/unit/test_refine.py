"""The refinement loop on a head whose photos show a longer nose, with scripted answers from Claude."""

import base64
import io
import json
from functools import cache

import numpy as np
import pytest
from PIL import Image

from scan_engine.ai.claude import Claude
from scan_engine.ai.marked import Marked, on_original, showing
from scan_engine.ai.refine import (
    PICTURE_PX,
    Head,
    Seen,
    _spoiled,
    cost,
    cost_marked,
    errors,
    furthest,
    one_pass,
    shaped,
    state_of,
    taking_part,
)
from scan_engine.api.schemas import Fix, MarkedArea, Photo, PhotoCamera, PhotoMatch, PhotoTags
from scan_engine.geometry.deform import Frame, head_part
from scan_engine.geometry.mesh import Mesh
from scan_engine.geometry.repair import crossing_faces
from scan_engine.vision.camera import pose_of
from scan_engine.vision.match import match_evidence
from scan_engine.vision.render import Renderer, shade_clay
from tests.fixtures import synthetic as syn
from tests.fixtures.fake_claude import (
    GOOD_KEY,
    FakeClaude,
    error,
    fix,
    marked_fix,
    marked_plan,
    message,
    pictures,
    plan,
)
from tests.unit.test_match import HEAD, head, model, pose_at, seen

MODEL = "claude-sonnet-5-6"


@pytest.fixture
def fake(monkeypatch):
    server = FakeClaude()
    monkeypatch.setenv("SCAN_ENGINE_TEST_API", server.url)
    yield server
    server.close()


@cache
def scan() -> Head:
    mesh = syn.body_scan(step=5.0)
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    seam = HEAD + np.column_stack([75 * np.cos(a), 90 * np.sin(a), np.full(60, 40.0)])
    part, used = head_part(mesh, HEAD)

    def crosses(changed: Mesh) -> bool:
        return bool(crossing_faces(Mesh(changed.vertices[used], part.faces)).any())

    return Head(mesh, model(), Frame(model().landmarks, HEAD, seam, mesh), crosses)


def photo_of(rays: Renderer, yaw: float, angle: str, name: str) -> Seen:
    pose = pose_at(yaw, 4)
    fit = match_evidence(model(), seen(rays, pose), angle, None)
    camera = pose.camera()
    rgb = shade_clay(rays.cast(camera), camera, 230)
    c = fit.head.pose.camera()
    where = PhotoCamera(eye=tuple(c.eye), target=tuple(c.target), up=c.up, focal_px=c.focal_px)
    match = PhotoMatch(
        merged_revision="abc",
        angle=angle,
        lens_35mm=None,
        pins=[],
        head=where,
        body=None,
        head_box=fit.evidence.head.crop,
        landmark_mm=fit.head.landmark_mm,
        outline_mm=fit.head.outline_mm,
        sure=fit.sure,
        px_per_mm=fit.head.pose.scale,
        differences=fit.differences,
    )
    tags = PhotoTags(angle=angle, framing="close_up")
    size = {"width": rgb.shape[1], "height": rgb.shape[0], "face_px": 300, "focal_35mm": None}
    photo = Photo(id=name, source_name="Jan Kowalski.jpg", tags=tags, confirmed=True, match=match, **size)
    return Seen(photo, rgb, fit, fit.differences)


@cache
def photos() -> list[Seen]:
    """What the camera saw of somebody with a longer nose than the scan has."""
    longer = Renderer(head(syn.FaceShape(nose_length=36.0)))
    return [photo_of(longer, 90, "left_profile", "p1"), photo_of(longer, 6, "front", "p2")]


@cache
def start():
    return state_of(scan(), scan().mesh, photos())


def go(claude=None, history=(), state=None, flip=False, language="en", marked=None):
    names = (f"f{i}" for i in range(100))
    claude = claude or Claude(GOOD_KEY, MODEL, True, 10.0)
    state, quiet = state or start(), lambda *_: None
    return one_pass(
        scan(), photos(), state, list(history), claude, lambda: next(names), flip, quiet, language, marked
    )


def test_claude_explains_itself_in_polish(fake):
    fake.replies = [plan(fix("nose_tip", "forward", 2.0)), fake.prefers("after")]
    done, _, _ = go(language="pl")
    asked = [json.dumps(r["system"]) for r in fake.requests]
    assert "plain Polish" in asked[0] and "Polish sentence" in asked[1]
    assert not any("LANGUAGE" in a or "English" in a for a in asked)
    assert done.verdict_reason.startswith("„po”")


def nose_tip(mesh: Mesh) -> float:
    near = np.linalg.norm(mesh.vertices[:, :2] - HEAD[:2], axis=1) < 15
    return float(mesh.vertices[near, 2].max())


@pytest.mark.parametrize("flip", [False, True])
def test_a_good_correction_is_kept(fake, flip):
    fake.replies = [plan(fix("nose_tip", "forward", 2.0)), fake.prefers("after")]
    done, after, problem = go(flip=flip)
    f = done.fixes[0]
    assert problem is None and f.on and f.outcome == "kept" and f.measured
    assert 1.5 < f.mm <= 4
    assert done.verdict == "after" and done.error_after < done.error_before - 1
    assert '"after" has the better nose' in done.verdict_reason
    assert 1 < nose_tip(after.mesh) - nose_tip(scan().mesh) <= f.mm + 0.01
    assert done.dollars == pytest.approx(2 * 0.03) and done.scores[0].score == 6
    # The same corrections always give the same shape.
    np.testing.assert_array_equal(shaped(scan(), done.fixes).vertices, after.mesh.vertices)


def test_the_outline_can_be_matched_and_a_second_pass_builds_on_the_first(fake):
    fake.replies = [plan(fix("nose", "match_outline")), fake.prefers("after")]
    first, state, _ = go()
    assert first.fixes[0].on and len(first.fixes[0].points) >= 8
    assert first.error_after < first.error_before
    fake.replies = [plan()]
    second, after, _ = go(history=[first], state=state)
    assert second.number == 2 and not second.fixes and second.verdict is None and after is state
    text = json.dumps(fake.requests[-1]["messages"])
    assert "nose match_outline" in text and ": kept" in text


@pytest.mark.parametrize("flip", [False, True])
def test_a_pass_that_looks_worse_is_undone(fake, flip):
    fake.replies = [plan(fix("nose_tip", "forward")), fake.prefers("before")]
    done, after, _ = go(flip=flip)
    assert done.verdict == "before" and done.fixes[0].outcome == "not_better" and not done.fixes[0].on
    assert done.fixes[0].mm > 0  # so the user can still switch it on
    assert after is start()


def test_a_correction_the_photos_contradict_is_not_even_tried(fake):
    fake.replies = [plan(fix("nose_tip", "back", 3.0))]
    done, after, _ = go()
    assert done.fixes[0].outcome == "contradicted" and after is start()
    assert len(fake.requests) == 1  # nothing to compare, so nothing to pay


def test_no_gain_and_no_visible_difference_means_no_change(fake):
    """Something the photos can't confirm stays only if Claude prefers it."""
    p = fix("forehead", "smooth", 1.0)
    fake.replies = [plan(p), fake.prefers("same")]
    done, after, _ = go()
    assert done.verdict == "same" and done.fixes[0].outcome == "not_better" and after is start()


def test_a_correction_that_measures_worse_is_taken_back(fake, monkeypatch):
    import scan_engine.ai.refine as refine

    monkeypatch.setattr(refine._Pass, "evidence", lambda *_: (0.0, 0.0))  # as if nothing were known
    fake.replies = [plan(fix("nose_tip", "back", 4.0))]
    done, after, _ = go()
    assert done.fixes[0].outcome == "worse" and not done.fixes[0].on and after is start()


def test_a_small_side_effect_does_not_undo_a_large_gain():
    def spoiled(region, **grown):
        return _spoiled(grown, [Fix.model_construct(region=region)])

    assert spoiled("jaw", jaw=-20.0, chin=1.7, nose=0.5) is None
    assert spoiled("jaw", jaw=-20.0, chin=2.1) == "chin"  # too much, whatever the gain
    assert spoiled("jaw", jaw=-3.0, chin=1.2) == "chin"  # the gain is too small for that
    assert spoiled("chin", jaw=-20.0, chin=1.2) == "chin"  # not a side effect
    assert spoiled("nose_tip", jaw=-20.0, nose=1.2) == "nose"
    assert spoiled("jaw", nose=0.8, chin=0.9) is not None
    assert spoiled("jaw") is None


def test_nonsense_from_claude_does_no_harm(fake):
    wild = [
        fix("chin", "apart"),
        fix("seam", "raise"),
        fix("nose", "lengthen", view=7),
        fix("spot", "fuller"),
        fix("spot", "smooth", spot={"x_percent": 1, "y_percent": 1}),
        fix("spot", "smooth", spot={"x_percent": 900, "y_percent": -5}),
        fix("eyes", "match_outline", view=2),
        fix("nose_tip", "forward", 1e9),
        *[fix("jaw", "raise")] * 50,
    ]
    fake.replies = [plan(*wild), fake.prefers("after")]
    done, after, _ = go()
    assert len(done.fixes) == 8 and {f.outcome for f in done.fixes[:7]} == {"impossible"}
    assert done.fixes[7].mm <= 4 and furthest(scan(), after.mesh) <= 8


def test_too_many_strong_changes_are_limited(fake):
    fake.replies = [plan(*[fix("nose_tip", "to_persons_left", 4, reach="wide")] * 8), fake.prefers("after")]
    done, after, _ = go()
    assert furthest(scan(), after.mesh) <= 8 and not scan().crosses(after.mesh)
    assert any(f.outcome != "kept" for f in done.fixes)


def test_without_the_comparison_nothing_is_kept(fake):
    fake.replies = [plan(fix("nose_tip", "forward")), message("", stop="refusal")]
    done, after, problem = go()
    assert "declined" in problem and after is start()
    assert done.fixes[0].outcome == "unchecked" and done.dollars == pytest.approx(0.06)


def test_what_is_sent(fake):
    fake.replies = [plan(fix("nose_tip", "forward")), fake.prefers("after")]
    go()
    blocks = [b for r in fake.requests for b in r["messages"][0]["content"] if b["type"] == "text"]
    text = json.dumps(blocks) + fake.requests[0]["system"]
    assert "Kowalski" not in text and "p1" not in text  # file names can say who it is
    for request, count in zip(fake.requests, (8, 6), strict=True):
        images = [Image.open(io.BytesIO(base64.b64decode(p))) for p in pictures(request)]
        assert len(images) == count and all(max(i.size) == PICTURE_PX for i in images)
        photo = np.asarray(images[0]).astype(int)
        assert np.abs(photo[:20, :20] - 128).max() < 3  # the room behind the person is not shown
    labels = [b["text"] for b in fake.requests[1]["messages"][0]["content"] if b["type"] == "text"]
    assert not any("before" in t or "after" in t or "corrected" in t for t in labels)


def test_the_estimate_covers_the_bill(fake):
    fake.always = plan(fix("nose_tip", "forward"))
    claude = Claude(GOOD_KEY, MODEL, False, 10.0)
    used = [s.photo for s in photos()]
    usual, most = cost(used, MODEL, 1, False)
    assert 0.02 < usual < most / 2 < 0.5
    assert cost(used, MODEL, 3, False)[1] == pytest.approx(3 * most)
    assert cost(used, "claude-opus-5-6", 1, True)[1] > 3 * most
    # The limit is exactly enough for the two requests of a pass.
    claude.limit = most
    fake.always, fake.replies = None, [plan(fix("nose_tip", "forward")), fake.prefers("after")]
    assert go(claude)[2] is None


def test_errors_before_anything_was_done(fake):
    from scan_engine.ai.claude import AiError

    fake.replies = [error(401, "authentication_error")]
    with pytest.raises(AiError, match="API key"):
        go()


def test_expression_does_not_count():
    assert "mouth" not in errors(start().found) and "cheeks" not in errors(start().found)
    assert "nose" in errors(start().found)


def test_a_saved_camera_can_be_used_again():
    pose = pose_at(35, 10)
    again = pose_of(pose.camera(), HEAD)
    points = HEAD + np.random.default_rng(3).uniform(-90, 90, (30, 3))
    np.testing.assert_allclose(again.project(points), pose.project(points), atol=1e-6)
    assert again.scale == pytest.approx(pose.scale)


def test_which_photos_take_part():
    base = photos()[0].photo

    def make(name, angle, scale, match=None):
        tags = PhotoTags(angle=angle, framing="close_up")
        update = {"angle": angle, "px_per_mm": scale} | (match or {})
        return base.model_copy(
            update={"id": name, "tags": tags, "match": base.match.model_copy(update=update)}
        )

    several = [
        make("small", "front", 1),
        make("big", "front", 3),
        make("side", "left_profile", 2),
        make("unsure", "right_profile", 9, {"sure": False}),
        make("old", "right_profile", 9, {"merged_revision": "x"}),
        make("retagged", "right_profile", 9, {"angle": "front"}),
        base.model_copy(update={"match": None}),
    ]
    assert [p.id for p in taking_part(several, "abc")] == ["big", "side", "small"]
    assert len(taking_part([make(str(i), "front", i) for i in range(9)], "abc")) == 5


def pencil(points, radius) -> MarkedArea:
    return MarkedArea(strokes=[{"points": points.tolist(), "radius": radius}])


def mark(at, radius=8.0, wide=14.0, wish=""):
    """The place the pencil marks, and the photos that show it. Here both always have to."""
    v = scan().mesh.vertices
    middle = v[np.linalg.norm(v - at, axis=1).argmin()]
    drawn = v[np.linalg.norm(v - middle, axis=1) < wide]
    area, inside = on_original(scan().frame, scan().mesh, pencil(drawn, radius))
    found = showing(scan().mesh, start().model.rays, photos(), HEAD, inside)
    order = [next(view for s, view in found if s is photo) for photo in photos()]
    return Marked(area, inside, order, wish)


def tip_of_the_nose():
    v = scan().mesh.vertices
    near = np.linalg.norm(v[:, :2] - HEAD[:2], axis=1) < 15
    return v[near][v[near][:, 2].argmax()]


@pytest.mark.parametrize("flip", [False, True])
def test_only_the_marked_place_is_corrected(fake, flip):
    marked = mark(tip_of_the_nose(), wish='the "nose" is\ntoo short')
    fake.replies = [marked_plan(marked_fix("forward", 3.0)), fake.prefers("after")]
    done, after, problem = go(flip=flip, marked=marked)
    f = done.fixes[0]
    assert problem is None and f.on and f.region == "area" and f.measured and 1 < f.mm <= 8
    assert done.marked and done.scores[0].region == "area" and done.error_after < done.error_before
    moved = np.linalg.norm(after.mesh.vertices - scan().mesh.vertices, axis=1)
    assert moved[marked.inside].max() > 1 and moved[~marked.inside].max() == 0
    np.testing.assert_array_equal(shaped(scan(), done.fixes).vertices, after.mesh.vertices)
    assert shaped(scan(), [Fix(**json.loads(f.model_dump_json()))]).vertices[marked.inside] == pytest.approx(
        after.mesh.vertices[marked.inside]
    )
    # Claude sees a close look with a yellow line around the place, and what the user wrote.
    for request, count in zip(fake.requests, (8, 6), strict=True):
        images = [np.asarray(Image.open(io.BytesIO(base64.b64decode(p)))) for p in pictures(request)]
        assert len(images) == count
        for image in images:
            yellow = (np.abs(image.astype(int) - [255, 215, 0]).sum(axis=-1) < 10).mean()
            assert 0.001 < yellow < 0.05
    text = json.dumps(fake.requests[0]["messages"])
    assert "too short" in text and "only about" not in text and "Measured in view" not in text
    assert "yellow line" in fake.requests[0]["system"] and "yellow line" in fake.requests[1]["system"]


@pytest.mark.parametrize(("doubt", "kept"), [(1.5, True), (2.5, False)])
def test_a_weak_contradiction_does_not_overrule_the_user(fake, monkeypatch, doubt, kept):
    """Measured on the nose of a clay face, one and the same width can be off by 3 mm."""
    import scan_engine.ai.refine as refine

    known = 0.2
    monkeypatch.setattr(refine._Pass, "evidence", lambda *_: (-doubt / known**0.5, known))
    fake.replies = [marked_plan(marked_fix("forward", 3.0)), fake.prefers("after")]
    f = go(marked=mark(tip_of_the_nose()))[0].fixes[0]
    assert f.on == kept and not f.measured
    assert f.outcome == ("kept" if kept else "contradicted") and (f.mm < 3 if kept else f.mm == 0)
    # Where Claude alone saw a difference, less is enough.
    fake.replies = [plan(fix("nose_tip", "forward", 2.0))]
    assert go()[0].fixes[0].outcome == "contradicted"


def test_the_outline_of_a_marked_place_can_be_matched(fake):
    fake.replies = [marked_plan(marked_fix("match_outline", view=1)), fake.prefers("after")]
    marked = mark(tip_of_the_nose())
    done, after, _ = go(marked=marked)
    f = done.fixes[0]
    assert f.on and len(f.points) >= 8 and f.mm > 1
    assert nose_tip(after.mesh) > nose_tip(scan().mesh) + 0.5


def test_nonsense_about_a_marked_place_does_no_harm(fake):
    wild = [
        marked_fix("raise", where="spot"),
        marked_fix("raise", where="spot", spot={"x_percent": 1, "y_percent": 1}),
        marked_fix("raise", view=9),
        *[marked_fix("to_persons_left", 1e9)] * 9,
    ]
    fake.replies = [marked_plan(*wild), fake.prefers("after")]
    marked = mark(tip_of_the_nose())
    done, after, _ = go(marked=marked)
    assert len(done.fixes) == 8 and {f.outcome for f in done.fixes[:3]} == {"impossible"}
    assert furthest(scan(), after.mesh) <= 15 and not scan().crosses(after.mesh)
    assert (after.mesh.vertices == scan().mesh.vertices)[~marked.inside].all()


def test_which_photos_show_a_marked_place():
    def seen_by(at):
        v = scan().mesh.vertices
        middle = v[np.linalg.norm(v - at, axis=1).argmin()]
        points = v[np.linalg.norm(v - middle, axis=1) < 10]
        _, inside = on_original(scan().frame, scan().mesh, pencil(points, 6))
        return [s.photo.id for s, _ in showing(scan().mesh, start().model.rays, photos(), HEAD, inside)]

    assert sorted(seen_by(tip_of_the_nose())) == ["p1", "p2"]
    assert seen_by(HEAD + [70, 0, -50]) == ["p1"]  # the left side of the head, towards the back
    assert seen_by(HEAD - [70, 0, 50]) == []  # the right side is in neither
    assert seen_by(np.array([0.0, 900, 120])) == []  # no photo of the body was matched


def test_the_estimate_for_a_marked_place_covers_the_bill(fake):
    usual, most = cost_marked(2, MODEL, False)
    assert 0.02 < usual < most / 2 < 0.5
    fake.replies = [marked_plan(marked_fix("forward")), fake.prefers("after")]
    marked = mark(tip_of_the_nose(), wish="x" * 300)
    assert go(Claude(GOOD_KEY, MODEL, False, most), marked=marked)[2] is None
