"""Router flow tests (spec §3). Covers the forbidden-escalation path explicitly
and all failure modes, using in-process fake tiers."""

from __future__ import annotations

import pytest

from localreduce.log.store import DecisionLog
from localreduce.policy.schema import RoutingPolicy
from localreduce.router.engine import RouteLabel, RouterEngine
from tests.fakes import FakeCloud, FakeLocal


def _policy(**overrides) -> RoutingPolicy:
    data = {
        "version": 1,
        "rules": [
            {
                "name": "sensitive",
                "match": {"keywords_any": ["topsecret"]},
                "route": "local",
                "escalation": "forbidden",
            },
            {
                "name": "hard",
                "match": {"classifier_labels_any": ["complex_reasoning"]},
                "route": "cloud",
            },
            {"name": "default", "match": {}, "route": "local", "escalation": "allowed"},
        ],
        "escalation": {"method": "self_score", "threshold": 6, "max_escalations_per_hour": 30},
    }
    data.update(overrides)
    return RoutingPolicy.model_validate(data)


def _engine(policy=None, local=None, cloud=None):
    policy = policy or _policy()
    return RouterEngine(
        policy,
        local or FakeLocal(),
        cloud or FakeCloud(),
        log=DecisionLog(":memory:"),
    )


async def test_default_route_local_high_score_no_escalation():
    local = FakeLocal(chat="local answer", score=9, labels=[])
    cloud = FakeCloud()
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "hi"}])
    assert result.route == RouteLabel.LOCAL
    assert result.text == "local answer"
    assert cloud.calls == []  # no escalation


async def test_low_score_escalates_to_cloud():
    local = FakeLocal(chat="weak local answer", score=3, labels=[])
    cloud = FakeCloud(chat="strong cloud answer")
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "hard q"}])
    assert result.route == RouteLabel.ESCALATED
    assert result.text == "strong cloud answer"
    assert result.confidence == 3


async def test_forbidden_escalation_stays_local_even_when_bad():
    """Sensitive rule: low score must NOT escalate — data stays local."""
    local = FakeLocal(chat="mediocre but sensitive", score=1, labels=[])
    cloud = FakeCloud()
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "this is topsecret stuff"}])
    assert result.route == RouteLabel.LOCAL
    assert result.rule_name == "sensitive"
    assert cloud.calls == []  # never called
    # No self-score is even attempted on a forbidden route.
    assert result.confidence is None


async def test_forbidden_route_local_down_returns_503():
    """Local down + escalation forbidden -> 503, never silently ship to cloud."""
    local = FakeLocal(raise_http=True)
    cloud = FakeCloud()
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "topsecret data"}])
    assert result.status_code == 503
    assert cloud.calls == []


async def test_local_down_allowed_route_fails_over_to_cloud():
    local = FakeLocal(raise_http=True)
    cloud = FakeCloud(chat="failover answer")
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "hello"}])
    assert result.route == RouteLabel.CLOUD_FAILOVER
    assert result.text == "failover answer"


async def test_cloud_route_via_classifier_label():
    local = FakeLocal(labels=["complex_reasoning"])
    cloud = FakeCloud(chat="cloud reasoning")
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "prove the theorem"}])
    assert result.route == RouteLabel.CLOUD
    assert result.rule_name == "hard"


async def test_escalation_circuit_breaker():
    """Once the hourly escalation budget is spent, low scores stop escalating."""
    policy = _policy(
        escalation={"method": "self_score", "threshold": 6, "max_escalations_per_hour": 1}
    )
    local = FakeLocal(chat="weak", score=2, labels=[])
    cloud = FakeCloud(chat="cloud")
    engine = _engine(policy=policy, local=local, cloud=cloud)

    r1 = await engine.handle([{"role": "user", "content": "q1"}])
    r2 = await engine.handle([{"role": "user", "content": "q2"}])
    assert r1.route == RouteLabel.ESCALATED
    assert r2.route == RouteLabel.LOCAL  # budget exhausted


async def test_cloud_down_during_escalation_keeps_local_answer():
    local = FakeLocal(chat="local fallback", score=2, labels=[])
    cloud = FakeCloud(raise_exc=True)
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "q"}])
    assert result.route == RouteLabel.LOCAL
    assert result.text == "local fallback"
    assert result.warning


async def test_headers_present():
    engine = _engine(local=FakeLocal(score=9))
    result = await engine.handle([{"role": "user", "content": "hi"}])
    assert result.headers["x-localreduce-route"] == RouteLabel.LOCAL
    assert result.headers["x-localreduce-rule"] == "default"


async def test_model_header_reflects_actual_model():
    # local answer -> local model in header + body-facing field
    local = FakeLocal(chat="L", score=9)  # FakeLocal.model == "fake-local"
    engine = _engine(local=local, cloud=FakeCloud())
    r = await engine.handle([{"role": "user", "content": "hi"}])
    assert r.model == "fake-local"
    assert r.headers["x-localreduce-model"] == "fake-local"
    assert "x-localreduce-subagent-model" not in r.headers


async def test_escalated_model_header_is_cloud():
    local = FakeLocal(chat="weak", score=2)
    cloud = FakeCloud(chat="strong")  # FakeCloud.model == "fake-cloud"
    engine = _engine(local=local, cloud=cloud)
    r = await engine.handle([{"role": "user", "content": "q"}])
    assert r.route == RouteLabel.ESCALATED
    assert r.headers["x-localreduce-model"] == "fake-cloud"


async def test_forced_routes_for_replay():
    local = FakeLocal(chat="L")
    cloud = FakeCloud(chat="C")
    engine = _engine(local=local, cloud=cloud)
    rl = await engine.handle([{"role": "user", "content": "x"}], force_route="local")
    rc = await engine.handle([{"role": "user", "content": "x"}], force_route="cloud")
    assert rl.text == "L" and rl.route == RouteLabel.LOCAL
    assert rc.text == "C" and rc.route == RouteLabel.CLOUD


async def test_privacy_guard_default_keyword_forces_local():
    """A default sensitive keyword hits the hard guard before any rule."""
    local = FakeLocal(chat="stays home", score=1, labels=[])
    cloud = FakeCloud()
    # Policy with NO sensitive rule at all — the guard must still fire.
    policy = RoutingPolicy.model_validate(
        {"version": 1, "rules": [{"name": "default", "match": {}, "route": "local", "escalation": "allowed"}]}
    )
    engine = _engine(policy=policy, local=local, cloud=cloud)
    result = await engine.handle([{"role": "user", "content": "the patient chart shows..."}])
    assert result.route == RouteLabel.LOCAL
    assert result.rule_name == "privacy-guard"
    assert cloud.calls == []
    assert result.confidence is None  # no self-score, no escalation


async def test_privacy_guard_beats_forced_cloud():
    """Even an explicit force_route='cloud' cannot leak a sensitive query."""
    local = FakeLocal(chat="stays home")
    cloud = FakeCloud()
    engine = _engine(local=local, cloud=cloud)
    result = await engine.handle(
        [{"role": "user", "content": "my ssn is 111-22-3333"}], force_route="cloud"
    )
    assert result.route == RouteLabel.LOCAL
    assert result.rule_name == "privacy-guard"
    assert cloud.calls == []


async def test_privacy_guard_user_regex():
    policy = RoutingPolicy.model_validate(
        {
            "version": 1,
            "privacy": {"regex_any": [r"\bACME-\d{4}\b"], "use_default_keywords": False},
            "rules": [{"name": "default", "match": {}, "route": "local", "escalation": "allowed"}],
        }
    )
    engine = _engine(policy=policy, local=FakeLocal(), cloud=FakeCloud())
    r = await engine.handle([{"role": "user", "content": "see doc ACME-4821 please"}])
    assert r.rule_name == "privacy-guard"


async def test_privacy_guard_local_down_returns_503():
    """Guard + local down must 503, never fail over to cloud."""
    local = FakeLocal(raise_http=True)
    cloud = FakeCloud()
    engine = _engine(local=local, cloud=cloud)
    r = await engine.handle([{"role": "user", "content": "confidential memo"}])
    assert r.status_code == 503
    assert cloud.calls == []


async def test_privacy_defaults_can_be_disabled():
    policy = RoutingPolicy.model_validate(
        {
            "version": 1,
            "privacy": {"use_default_keywords": False},
            "rules": [{"name": "default", "match": {}, "route": "local", "escalation": "allowed"}],
        }
    )
    engine = _engine(policy=policy, local=FakeLocal(score=9), cloud=FakeCloud())
    r = await engine.handle([{"role": "user", "content": "the patient chart"}])
    # No guard, no sensitive rule -> ordinary default local route.
    assert r.rule_name == "default"


async def test_workflow_model_attribution():
    """The final workflow answer is written by the LOCAL aggregator; the cloud
    worker model is surfaced separately, not as the primary model."""
    import json

    policy = RoutingPolicy.model_validate(
        {
            "version": 1,
            "privacy": {"use_default_keywords": False},
            "rules": [
                {"name": "research", "match": {"classifier_labels_any": ["research"]}, "route": "workflow", "workflow": "wf"},
                {"name": "default", "match": {}, "route": "local", "escalation": "allowed"},
            ],
            "workflows": {
                "wf": {
                    "decompose": {"prompt_template": "{request}"},
                    "subagent": {"prompt_template": "{instruction}{context}"},
                    "aggregate": {"prompt_template": "{subagent_outputs}"},
                }
            },
        }
    )

    def local_router(messages):
        c = messages[-1]["content"]
        if "[subtask" in c:
            return "AGG FINAL"
        return json.dumps({"subtasks": [{"id": "s1", "instruction": "a", "context": "x"}]})

    local = FakeLocal(chat=local_router, labels=["research"])
    cloud = FakeCloud(chat="worker")
    engine = _engine(policy=policy, local=local, cloud=cloud)
    r = await engine.handle([{"role": "user", "content": "research this"}])
    assert r.route == RouteLabel.WORKFLOW
    assert r.model == "fake-local"                        # aggregator
    assert r.headers["x-localreduce-model"] == "fake-local"
    assert r.headers["x-localreduce-subagent-model"] == "fake-cloud"  # worker


async def test_decision_logged():
    log = DecisionLog(":memory:")
    engine = RouterEngine(_policy(), FakeLocal(score=9), FakeCloud(), log=log)
    await engine.handle([{"role": "user", "content": "hi"}])
    rows = log.all_decisions()
    assert len(rows) == 1
    assert rows[0]["route_decision"] == RouteLabel.LOCAL
