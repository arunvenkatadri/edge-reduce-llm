"""In-process fake tiers so tests never touch the network and run identically
on macOS, Windows and Linux."""

from __future__ import annotations

import httpx

from localreduce.router.tiers import TierResponse, estimate_cloud_cost


class FakeLocal:
    """Fake local tier. ``chat`` can be driven by a callable (receives the
    messages) or a fixed string; ``classify`` and ``self_score`` return
    configured values. ``raise_http`` makes chat raise (local-down)."""

    def __init__(
        self,
        chat=lambda messages: "local answer",
        labels=None,
        score=8,
        raise_http=False,
        tokens=10,
    ) -> None:
        self._chat = chat if callable(chat) else (lambda m: chat)
        self._labels = labels or []
        self._score = score
        self._raise = raise_http
        self._tokens = tokens
        self.model = "fake-local"
        self.calls: list[list[dict]] = []

    async def chat(self, messages, **kwargs) -> TierResponse:
        self.calls.append(messages)
        if self._raise:
            raise httpx.ConnectError("local tier down")
        return TierResponse(
            text=self._chat(messages),
            prompt_tokens=self._tokens,
            completion_tokens=self._tokens,
            model=self.model,
        )

    async def classify(self, text, allowed_labels):
        return [label for label in self._labels if label in allowed_labels]

    async def self_score(self, request_text, answer):
        return self._score


class FakeCloud:
    """Fake cloud tier. ``chat`` driven by a callable/string; ``raise_exc``
    makes it raise (cloud-down)."""

    def __init__(
        self,
        chat=lambda messages: "cloud answer",
        raise_exc=False,
        tokens=100,
    ) -> None:
        self._chat = chat if callable(chat) else (lambda m: chat)
        self._raise = raise_exc
        self._tokens = tokens
        self.model = "fake-cloud"
        self.calls: list[list[dict]] = []

    async def chat(self, messages, **kwargs) -> TierResponse:
        self.calls.append(messages)
        if self._raise:
            raise RuntimeError("cloud tier down")
        return TierResponse(
            text=self._chat(messages),
            prompt_tokens=self._tokens,
            completion_tokens=self._tokens,
            model=self.model,
            cost_usd=estimate_cloud_cost(self._tokens, self._tokens),
        )
