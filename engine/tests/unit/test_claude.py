"""The client against a stand-in server: what is sent, what it costs, and everything that can go wrong."""

import json

import numpy as np
import pytest

from scan_engine.ai import keys
from scan_engine.ai.claude import AiError, Claude, LimitReached, Spent, check, most_for, picture_tokens
from scan_engine.ai.prompts import Plan, Verdict, picture, say
from tests.fixtures.fake_claude import GOOD_KEY, FakeClaude, error, fix, message, plan

SONNET = "claude-sonnet-5-6"


@pytest.fixture
def fake(monkeypatch):
    server = FakeClaude()
    monkeypatch.setenv("SCAN_ENGINE_TEST_API", server.url)
    yield server
    server.close()


def ask(key=GOOD_KEY, fallback=True, limit=5.0, form=Plan, claude=None):
    claude = claude or Claude(key, SONNET, fallback, limit)
    content = [say("Image 1:"), picture(np.zeros((280, 560, 3), np.uint8)), say("Well?")]
    return claude, claude.ask("Be brief.", content, form, 4000)


def test_a_request_and_its_answer(fake, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "someone-elses")
    fake.replies = [plan(fix("nose", "lengthen"))]
    claude, answer = ask()
    assert answer.fixes[0].region == "nose" and answer.fixes[0].spot is None
    request, headers = fake.requests[0], fake.headers[0]
    assert request["model"] == SONNET and request["fallbacks"] == "default"
    assert request["output_config"]["effort"] == "medium"
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice"} & set(request)
    assert [b["type"] for b in request["messages"][0]["content"]] == ["text", "image", "text"]
    assert "tokens" not in request["messages"][0]["content"][1]  # our own bookkeeping
    assert headers["anthropic-version"] == "2026-10-21"
    assert "server-side-fallback" in headers["anthropic-beta"]
    assert headers["authorization"] == f"Bearer {GOOD_KEY}"  # not the one from the environment
    schema = json.dumps(request["output_config"]["format"]["schema"])
    assert not any(word in schema for word in ("minimum", "maximum", "maxItems", "maxLength", "default"))
    assert claude.spent.dollars == pytest.approx((10_000 * 2 + 1_000 * 10) / 1e6)


def test_the_fallback_can_be_switched_off(fake):
    fake.replies = [plan()]
    ask(fallback=False)
    assert "fallbacks" not in fake.requests[0] and "anthropic-beta" not in fake.headers[0]


def test_another_model_that_stepped_in_is_billed_at_its_own_price(fake):
    first = {"type": "message", "model": "claude-opus-5-6", "input_tokens": 1_000_000, "output_tokens": 0}
    second = first | {"type": "fallback_message", "model": "claude-opus-4-8", "output_tokens": 100_000}
    parts = [p | {"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0} for p in (first, second)]
    fake.replies = [message({"closer": "A", "reason": ""}, model="claude-opus-4-8", iterations=parts)]
    claude, _ = ask(form=Verdict)
    assert claude.answered_by == "claude-opus-4-8"
    assert claude.spent.dollars == pytest.approx(4 + 5 + 2.5)


@pytest.mark.parametrize(
    "bad",
    [
        message('{"scores": [', stop="max_tokens"),
        message('{"scores": [', stop="schema_enforcement_failed"),
        message({"scores": [], "fixes": [{"region": "ear"}]}),
        message("", stop="end_turn"),
    ],
)
def test_an_unusable_answer_is_asked_for_once_more(fake, bad):
    fake.replies = [bad, plan()]
    claude, answer = ask()
    assert answer.fixes == [] and claude.spent.requests == 2
    fake.replies = [bad, bad]
    with pytest.raises(AiError, match="incomplete twice"):
        ask()


def test_a_refusal_is_not_repeated(fake):
    fake.replies = [message("", stop="refusal")]
    with pytest.raises(AiError, match="declined"):
        ask()
    assert len(fake.requests) == 1


def test_nothing_is_sent_that_could_exceed_the_limit(fake):
    with pytest.raises(LimitReached):
        ask(limit=0.001)
    assert not fake.requests
    # The first answer was useless, and there is no money left for a second try.
    most = most_for(SONNET, picture_tokens(560, 280) + 1600, 4000, False)
    fake.replies = [message("", stop="max_tokens")]
    with pytest.raises(LimitReached):
        ask(limit=1.05 * most, fallback=False)
    assert len(fake.requests) == 1


@pytest.mark.parametrize(
    ("reply", "tries", "text"),
    [
        (error(401, "authentication_error"), 1, "doesn't accept this API key"),
        (error(402, "billing_error"), 1, "no credit left"),
        (error(400, "invalid_request_error", "Your credit balance is too low"), 1, "no credit left"),
        (error(400, "invalid_request_error", "must have data retention enabled."), 1, "30 days"),
        (error(400, "invalid_request_error", "messages: odd"), 1, "messages: odd"),
        (error(404, "not_found_error"), 1, "can't use claude-sonnet-5-6"),
        (error(429, "rate_limit_error"), 3, "limiting"),
        (error(529, "overloaded_error"), 3, "overloaded"),
        (error(500, "api_error"), 3, "on its side"),
    ],
)
def test_errors_are_explained_and_only_passing_ones_retried(fake, reply, tries, text):
    fake.always = reply
    with pytest.raises(AiError, match=text) as e:
        ask()
    assert len(fake.requests) == tries
    assert GOOD_KEY not in repr(e.value) and e.value.__cause__ is None


def test_a_passing_problem_goes_unnoticed(fake):
    fake.replies = [error(529, "overloaded_error"), plan()]
    assert ask()[1].fixes == []


def test_checking_a_key(fake, monkeypatch):
    check(GOOD_KEY, SONNET)
    with pytest.raises(AiError, match="doesn't accept"):
        check("sk-ant-wrong", SONNET)
    fake.close()
    with pytest.raises(AiError, match="could not be reached"):
        check(GOOD_KEY, SONNET)


def test_the_stand_in_must_be_on_this_computer(monkeypatch):
    for url in (
        "https://evil.example",
        "http://127.0.0.1:1@evil.example",
        "http://127.0.0.1.evil.example:1",
        "",
    ):
        monkeypatch.setenv("SCAN_ENGINE_TEST_API", url)
        assert keys.stand_in() is None and isinstance(keys.key_store(), keys.SystemStore)
    monkeypatch.setenv("SCAN_ENGINE_TEST_API", "http://127.0.0.1:99")
    assert isinstance(keys.key_store(), keys.MemoryStore)


class Ring:
    """Behaves like the keychain, without touching the real one."""

    def __init__(self):
        self.held, self.locked = {}, False

    def _open(self):
        from keyring.errors import KeyringLocked

        if self.locked:
            raise KeyringLocked("secret detail")

    def get_password(self, service, user):
        self._open()
        return self.held.get((service, user))

    def set_password(self, service, user, key):
        self._open()
        self.held[service, user] = key

    def delete_password(self, service, user):
        del self.held[service, user]


def test_storing_the_key(monkeypatch):
    ring, store = Ring(), keys.SystemStore()
    monkeypatch.setattr(keys.SystemStore, "_ring", lambda _: ring)
    assert store.get() is None
    store.delete()  # nothing there is fine
    store.save(GOOD_KEY)
    assert store.get() == GOOD_KEY and list(ring.held) == [(keys.SERVICE, keys.USER)]
    store.delete()
    assert store.get() is None
    ring.locked = True
    for act in (store.get, lambda: store.save(GOOD_KEY)):
        with pytest.raises(keys.KeyProblem) as e:
            act()
        assert GOOD_KEY not in str(e.value) and "secret detail" not in str(e.value)


def test_the_real_store_is_never_a_file(monkeypatch):
    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.null.Keyring")
    assert type(keys.SystemStore()._ring()).__module__ in (
        "keyring.backends.macOS",
        "keyring.backends.Windows",
    )


def test_obvious_mistakes_when_pasting_a_key():
    assert keys.checked(f"  {GOOD_KEY}\n") == GOOD_KEY
    for bad in (
        "",
        "sk-ant-",
        "my password 1234567890123",
        "sk-ant-api03 with spaces in the middle",
        "x" * 100,
    ):
        with pytest.raises(keys.KeyProblem) as e:
            keys.checked(bad)
        assert not bad or bad not in str(e.value).replace("sk-ant-.", "")


def test_the_sum_of_a_plain_answer():
    class Usage:
        input_tokens, output_tokens, iterations = 100, 10, None
        cache_read_input_tokens = cache_creation_input_tokens = None

    spent = Spent()
    spent.add("claude-opus-5-6", Usage())
    assert spent.dollars == pytest.approx((400 + 200) / 1e6) and spent.requests == 1
