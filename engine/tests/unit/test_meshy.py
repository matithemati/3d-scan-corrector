"""Meshy against a stand-in server: what is sent, that nothing is paid for twice, and what can go wrong."""

import json

import numpy as np
import pytest

from scan_engine.ai import keys
from scan_engine.ai.meshy import Meshy, MeshyError, read_glb
from tests.fixtures import synthetic as syn
from tests.fixtures.fake_meshy import GOOD_KEY, FakeMeshy, glb, picture

GREY = np.full((64, 48, 3), 90, np.uint8)


@pytest.fixture
def fake(monkeypatch):
    server = FakeMeshy()
    ball = syn.body_scan(step=20.0)
    server.models = [glb(ball.vertices / 700, ball.faces)]
    monkeypatch.setenv("SCAN_ENGINE_TEST_MESHY", server.url)
    yield server
    server.close()


def test_a_model_from_one_picture(fake, tmp_path):
    steps = []
    meshy = Meshy(GOOD_KEY, tmp_path / "meshy")
    mesh = meshy.make([GREY], steps.append)
    assert np.ptp(mesh.vertices, axis=0).max() == pytest.approx(1000) and meshy.credits == 20
    kind, request = fake.created[0]
    assert kind == "image-to-3d" and (picture(request) == GREY).all()
    assert request["should_texture"] is False and request["target_formats"] == ["glb"]
    assert request["ai_model"] == "meshy-7.5" and 0.5 in steps
    assert fake.deleted == ["task-0"]  # nothing is left with Meshy
    assert fake.keys_at_files == [None]  # the key goes to the API only


def test_the_same_pictures_are_not_paid_for_twice(fake, tmp_path):
    first = Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY])
    again = Meshy(GOOD_KEY, tmp_path / "meshy")
    assert (again.make([GREY]).vertices == first.vertices).all()
    assert len(fake.created) == 1 and again.credits == 0
    again.make([GREY, GREY // 2])
    assert fake.created[1][0] == "multi-image-to-3d" and len(fake.created[1][1]["image_urls"]) == 2


def test_an_interrupted_task_is_taken_up_again(fake, tmp_path):
    def stop(share):
        if share == 0.5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY], stop)
    assert [f.suffix for f in (tmp_path / "meshy").iterdir()] == [".json"]
    Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY])
    assert len(fake.created) == 1
    assert [f.suffix for f in (tmp_path / "meshy").iterdir()] == [".glb"]


def test_a_failed_task_is_told_and_forgotten(fake, tmp_path):
    fake.outcome = "generation_failed"
    with pytest.raises(MeshyError, match="couldn't make a model"):
        Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY])
    assert not list((tmp_path / "meshy").iterdir())
    fake.outcome = "moderation_blocked"
    with pytest.raises(MeshyError, match="declined"):
        Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY])


@pytest.mark.parametrize(
    ("status", "code", "text"),
    [
        (402, "plan_upgrade_required", "paid plans"),
        (402, "insufficient_credits", "not enough credits"),
        (403, "scope_not_granted", "isn't allowed"),
        (403, "moderation", "declined"),
        (400, "parameter_unknown", "didn't accept the request"),
        (500, "", "has a problem"),
    ],
)
def test_refusals_are_explained_and_not_repeated(fake, tmp_path, status, code, text):
    fake.problems = [(status, code)]
    with pytest.raises(MeshyError, match=text):
        Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY])
    assert not fake.problems and not fake.created  # asking once more could cost twice


def test_waits_when_meshy_is_busy(fake, tmp_path):
    fake.problems = [(429, "rate_limit_exceeded")] * 2
    Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY])
    assert len(fake.created) == 1


def test_a_wrong_key_and_the_balance(fake):
    assert Meshy(GOOD_KEY).balance() == 100
    with pytest.raises(MeshyError, match="didn't accept the API key") as e:
        Meshy("msy_someone_elses").balance()
    assert "someone" not in str(e.value)


def test_files_come_only_from_meshy(fake, tmp_path):
    fake.file_url = "http://127.0.0.1:9/model.glb"
    with pytest.raises(MeshyError, match="could not be downloaded"):
        Meshy(GOOD_KEY, tmp_path / "meshy").make([GREY])
    # The task is paid for, so it is kept for the next try.
    assert json.loads(next((tmp_path / "meshy").iterdir()).read_text())["id"] == "task-0"


def test_broken_files_are_turned_down():
    for data in (b"", b"glTF nonsense", glb([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])):
        with pytest.raises(MeshyError, match="can't be read"):
            read_glb(data)


def test_real_keys_and_the_real_service_stay_out_of_tests(fake, monkeypatch):
    assert isinstance(keys.key_store(), keys.MemoryStore)
    assert isinstance(keys.key_store(keys.MESHY_USER), keys.MemoryStore)
    monkeypatch.setenv("SCAN_ENGINE_TEST_MESHY", "https://api.meshy.ai")
    assert keys.meshy_stand_in() is None
    monkeypatch.setenv("SCAN_ENGINE_TEST_API", "http://127.0.0.1:99")
    with pytest.raises(MeshyError, match="can't be reached"):
        Meshy(GOOD_KEY)


def test_meshy_keys_are_checked():
    assert keys.checked_meshy(f" {GOOD_KEY}\n") == GOOD_KEY
    for bad in ("", "short", "with a space in it", "sk-ant-" + "a" * 40, "ż" * 30):
        with pytest.raises(keys.KeyProblem):
            keys.checked_meshy(bad)
