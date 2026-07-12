"""Routing engine (spec §3.1, §3.3, §3.5).

The engine is transport-agnostic: it takes OpenAI-format messages and returns
an :class:`EngineResult`. The FastAPI app (``app.py``) wraps it for HTTP; eval
replay drives it directly with ``force_route`` to run forced-local/forced-cloud
comparisons. All routing, escalation, circuit-breaking and failure-mode logic
lives here so both paths behave identically.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from dataclasses import dataclass, field

import httpx

from ..log.store import Decision, DecisionLog
from ..policy.schema import Escalation, Route, RoutingPolicy
from ..workflow.executor import WorkflowError, run_workflow
from .matchers import PolicyMatcher, extract_classification_text
from .tiers import CloudTier, LocalTier


class RouteLabel:
    LOCAL = "local"
    CLOUD = "cloud"
    ESCALATED = "escalated"
    WORKFLOW = "workflow"
    CLOUD_FAILOVER = "cloud-failover"
    WORKFLOW_FALLBACK = "workflow-fallback"


@dataclass
class EngineResult:
    text: str
    route: str
    rule_name: str
    confidence: int | None = None
    subagents: int | None = None
    subagent_failures: int | None = None
    workflow_name: str | None = None
    status_code: int = 200
    warning: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    model: str = ""              # model that produced the returned answer
    subagent_model: str | None = None  # workflow cloud worker, if any
    # bookkeeping mirrored into the decision log
    tokens_local: int = 0
    tokens_cloud: int = 0
    cost_usd: float = 0.0
    latency_local_ms: float = 0.0
    latency_cloud_ms: float = 0.0
    error: str | None = None


class EscalationBreaker:
    """Sliding-window circuit breaker: at most N escalations per hour
    (spec §2 ``max_escalations_per_hour``, §3.3)."""

    def __init__(self, max_per_hour: int, clock=time.time) -> None:
        self.max_per_hour = max_per_hour
        self._events: deque[float] = deque()
        self._clock = clock

    def allow(self) -> bool:
        self._evict()
        return len(self._events) < self.max_per_hour

    def record(self) -> None:
        self._events.append(self._clock())

    def _evict(self) -> None:
        cutoff = self._clock() - 3600.0
        while self._events and self._events[0] < cutoff:
            self._events.popleft()


class RouterEngine:
    def __init__(
        self,
        policy: RoutingPolicy,
        local: LocalTier,
        cloud: CloudTier,
        log: DecisionLog | None = None,
        clock=time.time,
    ) -> None:
        self.policy = policy
        self.local = local
        self.cloud = cloud
        self.log = log
        self.matcher = PolicyMatcher(policy)
        self.breaker = EscalationBreaker(
            policy.escalation.max_escalations_per_hour, clock=clock
        )
        self._mono = lambda: time.monotonic() * 1000.0
        # Privacy guard: compiled once, evaluated before any rule.
        self._privacy_keywords = policy.privacy.effective_keywords()
        self._privacy_regexes = [re.compile(p) for p in policy.privacy.regex_any]

    def _privacy_match(self, text: str) -> bool:
        """True if the request hits the hard privacy guard — never leaves the
        machine (checked before rules, before any classifier call)."""
        lowered = text.lower()
        if any(k in lowered for k in self._privacy_keywords):
            return True
        return any(r.search(text) for r in self._privacy_regexes)

    async def handle(
        self, messages: list[dict], force_route: str | None = None
    ) -> EngineResult:
        """Route and execute one request. ``force_route`` (``'local'`` |
        ``'cloud'``) bypasses rule matching for eval replay."""
        class_text = extract_classification_text(messages)
        request_hash = hashlib.sha256(class_text.encode()).hexdigest()[:16]

        # Hard privacy guard runs first — even ahead of forced routes, so a
        # forced-cloud eval or a client override can never leak a sensitive
        # query off the machine.
        if self._privacy_match(class_text):
            result = await self._do_local(messages, class_text, allow_escalation=False)
            rule_name = self.policy.privacy.rule_name
        elif force_route == "local":
            result = await self._do_local(messages, class_text, allow_escalation=False)
            rule_name = "forced-local"
        elif force_route == "cloud":
            result = await self._do_cloud(messages, class_text)
            rule_name = "forced-cloud"
        else:
            match = await self._match(class_text)
            rule = match.rule
            rule_name = rule.name
            result = await self._dispatch(rule, messages, class_text)
            result.rule_name = rule_name

        result.rule_name = rule_name
        result.headers = self._build_headers(result)
        self._record(result, request_hash, class_text, messages)
        return result

    async def _match(self, class_text: str):
        async def classifier(text: str, labels: list[str]) -> list[str]:
            return await self.local.classify(text, labels)

        # PolicyMatcher.match calls the classifier synchronously; wrap the async
        # local call so it can be awaited once and memoized.
        labels: list[str] | None = None
        if self.matcher.classify_needed():
            labels = await self.local.classify(class_text, self.policy.labels_in_use())

        def sync_classifier(_text: str, _labels: list[str]) -> list[str]:
            return labels or []

        return self.matcher.match(class_text, classifier=sync_classifier)

    async def _dispatch(self, rule, messages, class_text) -> EngineResult:
        if rule.route == Route.local:
            allow = rule.escalation != Escalation.forbidden
            return await self._do_local(messages, class_text, allow_escalation=allow)
        if rule.route == Route.cloud:
            return await self._do_cloud(messages, class_text)
        # workflow
        return await self._do_workflow(rule, messages, class_text)

    async def _do_local(
        self, messages, class_text, *, allow_escalation: bool
    ) -> EngineResult:
        t0 = self._mono()
        try:
            resp = await self.local.chat(messages)
        except httpx.HTTPError as exc:
            return await self._local_down(messages, class_text, allow_escalation, exc)

        latency_local = self._mono() - t0
        result = EngineResult(
            text=resp.text,
            route=RouteLabel.LOCAL,
            rule_name="",
            model=resp.model,
            tokens_local=resp.total_tokens,
            latency_local_ms=latency_local,
        )

        if not allow_escalation:
            return result

        # Self-score escalation (spec §3.3), gated by the hourly breaker.
        t1 = self._mono()
        score = await self.local.self_score(class_text, resp.text)
        result.latency_local_ms += self._mono() - t1
        result.confidence = score

        if (
            score is not None
            and score < self.policy.escalation.threshold
            and self.breaker.allow()
        ):
            self.breaker.record()
            try:
                t2 = self._mono()
                cloud_resp = await self.cloud.chat(messages)
                result.latency_cloud_ms += self._mono() - t2
            except Exception:  # noqa: BLE001 - cloud down: keep the local answer
                result.warning = "escalation failed; returning local answer"
                return result
            result.text = cloud_resp.text
            result.route = RouteLabel.ESCALATED
            result.model = cloud_resp.model
            result.tokens_cloud += cloud_resp.total_tokens
            result.cost_usd += cloud_resp.cost_usd
        return result

    async def _local_down(
        self, messages, class_text, allow_escalation: bool, exc: Exception
    ) -> EngineResult:
        """Local tier unreachable (spec §3.5). Forbidden-escalation routes must
        never fail over to cloud — return 503 instead."""
        if not allow_escalation:
            return EngineResult(
                text="",
                route=RouteLabel.LOCAL,
                rule_name="",
                status_code=503,
                error=f"local tier unavailable and escalation forbidden: {exc}",
            )
        try:
            t0 = self._mono()
            cloud_resp = await self.cloud.chat(messages)
            latency = self._mono() - t0
        except Exception as cexc:  # noqa: BLE001
            return EngineResult(
                text="",
                route=RouteLabel.CLOUD_FAILOVER,
                rule_name="",
                status_code=502,
                error=f"local and cloud both unavailable: {cexc}",
            )
        return EngineResult(
            text=cloud_resp.text,
            route=RouteLabel.CLOUD_FAILOVER,
            rule_name="",
            model=cloud_resp.model,
            warning="local tier down; failed over to cloud",
            tokens_cloud=cloud_resp.total_tokens,
            cost_usd=cloud_resp.cost_usd,
            latency_cloud_ms=latency,
        )

    async def _do_cloud(self, messages, class_text) -> EngineResult:
        t0 = self._mono()
        try:
            resp = await self.cloud.chat(messages)
        except Exception as exc:  # noqa: BLE001
            return EngineResult(
                text="",
                route=RouteLabel.CLOUD,
                rule_name="",
                status_code=502,
                error=f"cloud tier unavailable: {exc}",
            )
        return EngineResult(
            text=resp.text,
            route=RouteLabel.CLOUD,
            rule_name="",
            model=resp.model,
            tokens_cloud=resp.total_tokens,
            cost_usd=resp.cost_usd,
            latency_cloud_ms=self._mono() - t0,
        )

    async def _do_workflow(self, rule, messages, class_text) -> EngineResult:
        workflow = self.policy.workflows[rule.workflow]
        try:
            wf = await run_workflow(
                workflow, messages, class_text, self.local, self.cloud
            )
        except WorkflowError as exc:
            # All subagents failed: 502 with decompose output preserved.
            r = exc.result
            return EngineResult(
                text="",
                route=RouteLabel.WORKFLOW,
                rule_name="",
                status_code=502,
                subagents=r.subagent_count,
                subagent_failures=r.subagent_failures,
                workflow_name=rule.workflow,
                error="all subagent calls failed",
                tokens_local=r.tokens_local,
                tokens_cloud=r.tokens_cloud,
                cost_usd=r.cost_usd,
                latency_local_ms=r.latency_local_ms,
                latency_cloud_ms=r.latency_cloud_ms,
            )
        except httpx.HTTPError as exc:
            # Local model down mid-orchestration -> single cloud fallback.
            return await self._workflow_fallback(messages, class_text, exc)

        route = RouteLabel.WORKFLOW_FALLBACK if wf.fell_back else RouteLabel.WORKFLOW
        # On the normal path the final answer is written by the LOCAL aggregator;
        # only the fallback path (decompose failed) returns a single cloud call.
        # Report that honestly, and surface the cloud worker model separately.
        final_model = self.cloud.model if wf.fell_back else self.local.model
        subagent_model = None if wf.fell_back else self.cloud.model
        return EngineResult(
            text=wf.text,
            route=route,
            rule_name="",
            subagents=wf.subagent_count,
            subagent_failures=wf.subagent_failures,
            workflow_name=rule.workflow,
            model=final_model,
            subagent_model=subagent_model,
            tokens_local=wf.tokens_local,
            tokens_cloud=wf.tokens_cloud,
            cost_usd=wf.cost_usd,
            latency_local_ms=wf.latency_local_ms,
            latency_cloud_ms=wf.latency_cloud_ms,
            warning="decompose failed; single cloud fallback" if wf.fell_back else None,
        )

    async def _workflow_fallback(self, messages, class_text, exc) -> EngineResult:
        try:
            t0 = self._mono()
            resp = await self.cloud.chat(messages)
            latency = self._mono() - t0
        except Exception as cexc:  # noqa: BLE001
            return EngineResult(
                text="",
                route=RouteLabel.WORKFLOW_FALLBACK,
                rule_name="",
                status_code=502,
                error=f"workflow fallback failed: {cexc}",
            )
        return EngineResult(
            text=resp.text,
            route=RouteLabel.WORKFLOW_FALLBACK,
            rule_name="",
            model=resp.model,
            warning="local tier down; workflow fell back to single cloud call",
            tokens_cloud=resp.total_tokens,
            cost_usd=resp.cost_usd,
            latency_cloud_ms=latency,
        )

    def _build_headers(self, result: EngineResult) -> dict[str, str]:
        headers = {
            "x-localreduce-route": result.route,
            "x-localreduce-rule": result.rule_name,
            "x-localreduce-confidence": (
                str(result.confidence) if result.confidence is not None else "null"
            ),
            # Model that produced the returned answer — visible without parsing
            # the body. Matches the body's `model` field.
            "x-localreduce-model": result.model or "",
        }
        if result.subagent_model:
            headers["x-localreduce-subagent-model"] = result.subagent_model
        if result.subagents is not None:
            headers["x-localreduce-subagents"] = str(result.subagents)
        if result.warning:
            headers["x-localreduce-warning"] = result.warning
        return headers

    def _record(self, result: EngineResult, request_hash, class_text, messages) -> None:
        if self.log is None:
            return
        escalated = result.route in (RouteLabel.ESCALATED,)
        decision = Decision(
            rule_name=result.rule_name,
            route_decision=result.route,
            escalated=escalated,
            confidence_score=result.confidence,
            workflow_name=result.workflow_name,
            subagent_count=result.subagents,
            subagent_failures=result.subagent_failures,
            request_hash=request_hash,
            request_chars=len(class_text),
            latency_local_ms=result.latency_local_ms or None,
            latency_cloud_ms=result.latency_cloud_ms or None,
            tokens_local=result.tokens_local or None,
            tokens_cloud=result.tokens_cloud or None,
            cloud_cost_estimate_usd=result.cost_usd or None,
            error=result.error,
        )
        import json as _json

        req_body = _json.dumps(messages) if messages else None
        self.log.record(decision, request_body=req_body, response_body=result.text)
