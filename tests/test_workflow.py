"""Workflow executor tests (spec §3.4). Covers malformed decompose JSON, budget
caps, and partial subagent failure, with fake tiers."""

from __future__ import annotations

import json

import pytest

from localreduce.policy.schema import Workflow
from localreduce.workflow.executor import WorkflowError, run_workflow
from tests.fakes import FakeCloud, FakeLocal


def _workflow(max_subtasks=5, max_cloud_calls=6, concurrency=3) -> Workflow:
    return Workflow.model_validate(
        {
            "decompose": {"prompt_template": "{request}", "max_subtasks": max_subtasks},
            "subagent": {
                "prompt_template": "{instruction}|{context}",
                "max_tokens": 4096,
                "concurrency": concurrency,
            },
            "aggregate": {"prompt_template": "{subagent_outputs}"},
            "budget": {"max_cloud_calls": max_cloud_calls, "max_cloud_tokens": 30000},
        }
    )


def _subtasks_json(n: int) -> str:
    return json.dumps(
        {"subtasks": [{"id": f"s{i}", "instruction": f"task {i}", "context": f"ctx {i}"} for i in range(n)]}
    )


def _ticks():
    """Monotonic clock stub."""
    state = {"t": 0.0}

    def clock():
        state["t"] += 1.0
        return state["t"]

    return clock


async def test_happy_path_decompose_fanout_aggregate():
    # decompose returns 3 subtasks; aggregate returns a synthesis.
    def local_chat(messages):
        text = messages[-1]["content"]
        if "SYNTH" in text or "s0" in text:  # aggregate sees subagent_outputs
            return "final synthesis"
        return _subtasks_json(3)

    # Distinguish decompose vs aggregate by content: aggregate prompt contains
    # the subagent outputs which include "[subtask".
    def local_router(messages):
        content = messages[-1]["content"]
        if "[subtask" in content:
            return "final synthesis"
        return _subtasks_json(3)

    local = FakeLocal(chat=local_router)
    cloud = FakeCloud(chat=lambda m: "worker result")
    wf = _workflow()
    result = await run_workflow(
        wf, [{"role": "user", "content": "do research"}], "do research", local, cloud, clock=_ticks()
    )
    assert result.text == "final synthesis"
    assert result.subagent_count == 3
    assert result.subagent_failures == 0
    assert len(cloud.calls) == 3
    assert not result.fell_back


async def test_malformed_json_retries_then_falls_back():
    """Two malformed decompose replies -> single cloud fallback for whole req."""
    local = FakeLocal(chat=lambda m: "not json at all")
    cloud = FakeCloud(chat=lambda m: "cloud fallback answer")
    wf = _workflow()
    result = await run_workflow(
        wf, [{"role": "user", "content": "req"}], "req", local, cloud, clock=_ticks()
    )
    assert result.fell_back is True
    assert result.text == "cloud fallback answer"
    # decompose attempted twice (initial + one retry).
    assert len(local.calls) == 2


async def test_malformed_json_retry_then_succeeds():
    state = {"n": 0}

    def local_router(messages):
        content = messages[-1]["content"]
        if "[subtask" in content:
            return "synth"
        state["n"] += 1
        if state["n"] == 1:
            return "garbage"
        return _subtasks_json(2)

    local = FakeLocal(chat=local_router)
    cloud = FakeCloud()
    wf = _workflow()
    result = await run_workflow(
        wf, [{"role": "user", "content": "req"}], "req", local, cloud, clock=_ticks()
    )
    assert not result.fell_back
    assert result.subagent_count == 2


async def test_truncates_to_max_subtasks():
    def local_router(messages):
        content = messages[-1]["content"]
        if "[subtask" in content:
            return "synth"
        return _subtasks_json(10)

    local = FakeLocal(chat=local_router)
    cloud = FakeCloud()
    wf = _workflow(max_subtasks=3)
    result = await run_workflow(
        wf, [{"role": "user", "content": "req"}], "req", local, cloud, clock=_ticks()
    )
    assert result.subagent_count == 3
    assert result.truncated is True


async def test_budget_max_cloud_calls_caps_subtasks():
    def local_router(messages):
        content = messages[-1]["content"]
        if "[subtask" in content:
            return "synth"
        return _subtasks_json(8)

    local = FakeLocal(chat=local_router)
    cloud = FakeCloud()
    wf = _workflow(max_subtasks=8, max_cloud_calls=2)
    result = await run_workflow(
        wf, [{"role": "user", "content": "req"}], "req", local, cloud, clock=_ticks()
    )
    assert result.subagent_count == 2
    assert result.truncated is True


async def test_partial_subagent_failure_passed_to_aggregation():
    call_state = {"n": 0}

    def cloud_router(messages):
        call_state["n"] += 1
        if call_state["n"] == 2:
            raise RuntimeError("subagent boom")
        return "ok"

    def local_router(messages):
        content = messages[-1]["content"]
        if "[subtask" in content:
            # aggregation input must carry the error
            assert "ERROR" in content
            return "synthesized with partial data"
        return _subtasks_json(3)

    local = FakeLocal(chat=local_router)
    # FakeCloud raises only via raise_exc flag; make a custom cloud here.
    cloud = _RaisingCloud(cloud_router)
    wf = _workflow()
    result = await run_workflow(
        wf, [{"role": "user", "content": "req"}], "req", local, cloud, clock=_ticks()
    )
    assert result.subagent_count == 3
    assert result.subagent_failures == 1
    assert result.text == "synthesized with partial data"


async def test_all_subagents_fail_raises_workflow_error():
    def cloud_router(messages):
        raise RuntimeError("all down")

    def local_router(messages):
        return _subtasks_json(3)

    local = FakeLocal(chat=local_router)
    cloud = _RaisingCloud(cloud_router)
    wf = _workflow()
    with pytest.raises(WorkflowError) as exc:
        await run_workflow(
            wf, [{"role": "user", "content": "req"}], "req", local, cloud, clock=_ticks()
        )
    # Partial work preserved on the exception.
    assert exc.value.result.subtasks
    assert exc.value.result.all_subagents_failed


async def test_subagent_never_sees_full_request():
    """Each subagent prompt must contain only its instruction+context, never
    the original request text (the need-to-know property)."""
    seen = []

    def cloud_router(messages):
        seen.append(messages[-1]["content"])
        return "ok"

    def local_router(messages):
        content = messages[-1]["content"]
        if "[subtask" in content:
            return "synth"
        return _subtasks_json(2)

    local = FakeLocal(chat=local_router)
    cloud = _RaisingCloud(cloud_router)
    wf = _workflow()
    secret = "SECRET_ORIGINAL_REQUEST_MARKER"
    await run_workflow(
        wf, [{"role": "user", "content": secret}], secret, local, cloud, clock=_ticks()
    )
    for prompt in seen:
        assert secret not in prompt


class _RaisingCloud(FakeCloud):
    """Cloud fake whose per-call behavior comes from a router callable that may
    raise to simulate individual subagent failures."""

    def __init__(self, router):
        super().__init__()
        self._router = router

    async def chat(self, messages, **kwargs):
        from localreduce.router.tiers import TierResponse, estimate_cloud_cost

        self.calls.append(messages)
        text = self._router(messages)  # may raise
        return TierResponse(
            text=text,
            prompt_tokens=self._tokens,
            completion_tokens=self._tokens,
            model=self.model,
            cost_usd=estimate_cloud_cost(self._tokens, self._tokens),
        )
