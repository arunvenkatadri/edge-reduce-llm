"""Tier clients (spec §3): local = Ollama's OpenAI-compatible endpoint over
httpx; cloud = Claude via the ``anthropic`` SDK.

Both expose an async ``chat`` returning a normalized :class:`TierResponse`, so
the router, workflow executor and eval never touch wire formats. Translation
OpenAI <-> Anthropic Messages lives here and nowhere else.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import httpx

# Rough Claude Sonnet pricing (USD per token) for the cost estimate in the log.
# Informational only; override via env if you like. See docs.claude.com.
_CLOUD_INPUT_COST = float(os.environ.get("LOCALREDUCE_CLOUD_INPUT_COST", "3e-6"))
_CLOUD_OUTPUT_COST = float(os.environ.get("LOCALREDUCE_CLOUD_OUTPUT_COST", "15e-6"))


@dataclass
class TierResponse:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    cost_usd: float = 0.0
    raw: dict | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def estimate_cloud_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return prompt_tokens * _CLOUD_INPUT_COST + completion_tokens * _CLOUD_OUTPUT_COST


class LocalTier:
    """Ollama (or any OpenAI-compatible server). One shared httpx client."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        model: str | None = None,
        response_format: dict | None = None,
    ) -> TierResponse:
        payload: dict = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if response_format is not None:
            payload["response_format"] = response_format
        resp = await self._client.post(f"{self.base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]["message"]["content"] or ""
        usage = data.get("usage", {}) or {}
        return TierResponse(
            text=choice,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            model=data.get("model", payload["model"]),
            raw=data,
        )

    async def classify(self, text: str, allowed_labels: list[str]) -> list[str]:
        """One local call returning a subset of ``allowed_labels`` (spec §3.2).
        Runs on the local model so classification can't leak sensitive text."""
        if not allowed_labels:
            return []
        prompt = (
            "Classify this request. Respond with strict JSON: "
            '{"labels": [...]} choosing only from this exact list: '
            f"{json.dumps(allowed_labels)}. Choose all that apply; use [] if "
            "none apply. Output only the JSON.\n\nRequest:\n" + text
        )
        try:
            resp = await self.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except httpx.HTTPError:
            return []
        labels = _parse_labels(resp.text)
        allowed = set(allowed_labels)
        return [label for label in labels if label in allowed]

    async def self_score(self, request_text: str, answer: str) -> int | None:
        """Score a draft answer 0-10 for correctness+completeness (spec §3.3).
        Returns None if the score can't be parsed."""
        prompt = (
            "Here is a request and a draft answer. Score the answer 0-10 for "
            "correctness and completeness. Respond with strict JSON: "
            '{"score": N}. Output only the JSON.\n\n'
            f"REQUEST:\n{request_text}\n\nDRAFT ANSWER:\n{answer}"
        )
        try:
            resp = await self.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        except httpx.HTTPError:
            return None
        return _parse_score(resp.text)

    async def aclose(self) -> None:
        await self._client.aclose()


class CloudTier:
    """Claude via the anthropic SDK. Translates OpenAI-format messages to the
    Anthropic Messages API and normalizes the response back."""

    def __init__(self, model: str, max_tokens: int = 4096, client=None) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self._client = client  # injected in tests; lazily built otherwise

    def _get_client(self):
        if self._client is None:
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic()
        return self._client

    async def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int | None = None,
        model: str | None = None,
        temperature: float = 1.0,
    ) -> TierResponse:
        system, converted = _openai_to_anthropic(messages)
        kwargs: dict = {
            "model": model or self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": converted,
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system
        resp = await self._get_client().messages.create(**kwargs)
        text = _anthropic_text(resp)
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "input_tokens", 0) if usage else 0
        out_tok = getattr(usage, "output_tokens", 0) if usage else 0
        return TierResponse(
            text=text,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            model=getattr(resp, "model", kwargs["model"]),
            cost_usd=estimate_cloud_cost(in_tok, out_tok),
        )


# --- format translation helpers -------------------------------------------


def _openai_to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """Split off system messages (Anthropic takes them as a top-level param)
    and coerce content to plain strings."""
    system_parts: list[str] = []
    converted: list[dict] = []
    for m in messages:
        role = m.get("role")
        content = _stringify_content(m.get("content"))
        if role == "system":
            if content:
                system_parts.append(content)
        elif role in ("user", "assistant"):
            converted.append({"role": role, "content": content})
        elif role == "tool":
            # v1 has no tool support; fold tool output into a user turn.
            converted.append({"role": "user", "content": content})
    if not converted:
        converted = [{"role": "user", "content": ""}]
    return "\n".join(system_parts), converted


def _stringify_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return str(content)


def _anthropic_text(resp) -> str:
    blocks = getattr(resp, "content", None) or []
    out = []
    for block in blocks:
        if getattr(block, "type", None) == "text":
            out.append(getattr(block, "text", ""))
        elif isinstance(block, dict) and block.get("type") == "text":
            out.append(block.get("text", ""))
    return "".join(out)


def _parse_labels(text: str) -> list[str]:
    try:
        obj = json.loads(_extract_json(text))
        labels = obj.get("labels", [])
        if isinstance(labels, list):
            return [str(x) for x in labels]
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    return []


def _parse_score(text: str) -> int | None:
    """Try JSON first, fall back to the first integer in the text (spec §3.3
    says parse defensively)."""
    try:
        obj = json.loads(_extract_json(text))
        score = obj.get("score")
        if isinstance(score, (int, float)):
            return _clamp_score(int(score))
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    m = re.search(r"-?\d+", text)
    if m:
        return _clamp_score(int(m.group()))
    return None


def _clamp_score(score: int) -> int:
    return max(0, min(10, score))


def _extract_json(text: str) -> str:
    """Pull the first {...} object out of a possibly chatty model reply."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text
