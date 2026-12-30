"""Talks to Claude through the official SDK: one question with pictures, one answer in a fixed form.

Every request is complete in itself. What it cost is added up, and a request that could take the total over
the agreed limit is not sent.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .keys import API, stand_in

EFFORT = "medium"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float

    def of(self, tokens_in: float, tokens_out: float) -> float:
        return (tokens_in * self.input + tokens_out * self.output) / 1e6


PRICES = {
    "claude-sonnet-5-6": Price(2, 10),
    "claude-opus-5-6": Price(4, 20),
    # These may answer in place of the chosen model when it declines.
    "claude-sonnet-5-5": Price(2, 10),
    "claude-sonnet-5": Price(2, 10),
    "claude-opus-5-5": Price(4, 20),
    "claude-opus-5": Price(5, 25),
    "claude-opus-4-8": Price(5, 25),
}
DEAREST = Price(5, 25)
STAND_BY = {"claude-sonnet-5-6": Price(2, 10), "claude-opus-5-6": DEAREST}


class AiError(Exception):
    """Claude couldn't answer. The message is shown to the user."""


class LimitReached(AiError):
    """The next request could cost more than what was agreed."""


def picture_tokens(width: int, height: int) -> int:
    return math.ceil(width / 28) * math.ceil(height / 28)


def text_tokens(text: str) -> int:
    return math.ceil(len(text) / 3)  # on the high side for English


def most_for(model: str, tokens_in: int, max_tokens: int, fallback: bool) -> float:
    """The most one request can cost: the longest answer, and with a fallback, the same once more."""
    most = PRICES[model].of(1.1 * tokens_in, max_tokens)
    return most + STAND_BY[model].of(1.1 * tokens_in + max_tokens, max_tokens) if fallback else most


@dataclass(slots=True)
class Spent:
    dollars: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    requests: int = 0

    def add(self, model: str, usage: Any) -> None:
        # When another model stepped in, each attempt is listed and has its own price.
        for part in usage.iterations or [usage]:
            tokens_in = part.input_tokens + (part.cache_read_input_tokens or 0)
            tokens_in += part.cache_creation_input_tokens or 0
            price = PRICES.get(getattr(part, "model", None) or model, DEAREST)
            self.dollars += price.of(tokens_in, part.output_tokens)
            self.tokens_in += tokens_in
            self.tokens_out += part.output_tokens
        self.requests += 1


def _client(key: str, retries: int, timeout: float) -> Any:
    import anthropic

    # The SDK can be told through the environment to log whole requests, photos included.
    for name in ("anthropic", "httpx2", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return anthropic.Anthropic(api_key=key, base_url=stand_in() or API, max_retries=retries, timeout=timeout)


def _explain(e: Exception, model: str) -> AiError:
    import anthropic

    if isinstance(e, anthropic.AuthenticationError):
        return AiError("Anthropic doesn't accept this API key. Check it in the settings.")
    if isinstance(e, anthropic.EnforcedSpendLimitReachedError):
        return AiError("Your Anthropic account has reached its spending limit.")
    if isinstance(e, anthropic.RateLimitError):
        return AiError(
            "Anthropic is limiting how much your account can send right now. Try again in a while."
        )
    if isinstance(e, anthropic.OverloadedError):
        return AiError("Claude is overloaded at the moment. Try again in a few minutes.")
    if isinstance(e, anthropic.APITimeoutError):
        return AiError("Claude took too long to answer. Try again.")
    if isinstance(e, anthropic.APIConnectionError):
        return AiError("Anthropic could not be reached. Check the internet connection.")
    if isinstance(e, anthropic.APIStatusError):
        said = str(e.body.get("error", {}).get("message", "")) if isinstance(e.body, dict) else ""
        if e.status_code == 402 or "credit balance" in said:
            return AiError(
                "There is no credit left on your Anthropic account. Add some in the Claude Console."
            )
        if "data retention" in said:
            return AiError(
                "Your Anthropic account doesn't keep data for 30 days, which this model needs. "
                "Choose Sonnet, or change the retention in the Claude Console."
            )
        if e.status_code in (403, 404):
            return AiError(f"Your API key can't use {model}.")
        if e.status_code >= 500:
            return AiError("Anthropic had a problem on its side. Try again in a few minutes.")
        return AiError(f"Anthropic refused the request ({e.status_code}): {said[:300]}")
    return AiError("The answer from Anthropic could not be read.")


def check(key: str, model: str) -> None:
    """Free: only asks whether the key may use the model."""
    import anthropic

    try:
        _client(key, retries=1, timeout=20).models.retrieve(model)
    except anthropic.APIError as e:
        raise _explain(e, model) from None


class Claude:
    def __init__(self, key: str, model: str, fallback: bool, limit: float) -> None:
        self._client = _client(key, retries=2, timeout=590)
        self.model = model
        self.fallback = fallback
        self.limit = limit
        self.spent = Spent()
        self.answered_by = model

    def ask(self, system: str, content: list[dict[str, Any]], answer: type[T], max_tokens: int) -> T:
        size = sum(c.get("tokens", 0) or text_tokens(c.get("text", "")) for c in content)
        size += text_tokens(system) + 1500  # the form of the answer counts as well
        most = most_for(self.model, size, max_tokens, self.fallback)
        blocks = [{k: v for k, v in c.items() if k != "tokens"} for c in content]
        for _ in range(2):
            if self.spent.dollars + most > self.limit:
                raise LimitReached("The next request could have cost more than the limit.")
            message = self._send(system, blocks, answer, max_tokens)
            self.spent.add(self.model, message.usage)
            self.answered_by = message.model
            if message.stop_reason == "refusal":
                raise AiError("Claude declined to work on these pictures.")
            if message.stop_reason == "end_turn":
                text = "".join(b.text for b in message.content if b.type == "text")
                try:
                    return answer.model_validate_json(text)
                except ValidationError:
                    pass
            # Cut off or not in the agreed form. That is a matter of chance, so one more try is worth it.
        raise AiError("Claude's answer was incomplete twice in a row. Try again.")

    def _send(self, system: str, blocks: list[dict[str, Any]], answer: type[BaseModel], most: int) -> Any:
        import anthropic

        form = {"type": "json_schema", "schema": anthropic.transform_schema(answer)}
        extra: dict[str, Any] = {"fallbacks": "default", "betas": [FALLBACK_BETA]} if self.fallback else {}
        try:
            return self._client.beta.messages.create(
                model=self.model,
                max_tokens=most,
                system=system,
                messages=[{"role": "user", "content": blocks}],
                output_config={"effort": EFFORT, "format": form},
                **extra,
            )
        except anthropic.APIError as e:
            raise _explain(e, self.model) from None
