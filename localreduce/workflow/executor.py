"""Workflow executor — the map-reduce flip (spec §3.4).

Three strict phases:

  1. decompose   (LOCAL)  — fill the compiled template, parse strict JSON
  2. subagents   (CLOUD)  — one stateless call per subtask, parallel + budgeted
  3. aggregate   (LOCAL)  — synthesize the final answer, no more cloud calls

The local model orchestrates; the frontier model is the worker pool. Each
subagent sees only its own instruction + context slice — never the full
request, never sibling outputs (the need-to-know / cost property). All three
prompt templates are authored by the compiler; runtime is mechanical.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field

from ..policy.schema import Workflow
from ..router.tiers import CloudTier, LocalTier, TierResponse, estimate_cloud_cost


@dataclass
class Subtask:
    id: str
    instruction: str
    context: str = ""


@dataclass
class SubagentResult:
    id: str
    output: str | None = None
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def failed(self) -> bool:
        return self.error is not None


@dataclass
class WorkflowResult:
    text: str
    subtasks: list[Subtask] = field(default_factory=list)
    subagent_results: list[SubagentResult] = field(default_factory=list)
    truncated: bool = False
    fell_back: bool = False  # decompose failed twice -> single cloud call
    all_subagents_failed: bool = False
    tokens_local: int = 0
    tokens_cloud: int = 0
    cost_usd: float = 0.0
    latency_local_ms: float = 0.0
    latency_cloud_ms: float = 0.0

    @property
    def subagent_count(self) -> int:
        return len(self.subagent_results)

    @property
    def subagent_failures(self) -> int:
        return sum(1 for r in self.subagent_results if r.failed)


class WorkflowError(Exception):
    """Raised when the workflow cannot produce any answer (e.g. all subagents
    failed). Carries partial work so nothing is lost (spec §3.5)."""

    def __init__(self, message: str, result: WorkflowResult) -> None:
        super().__init__(message)
        self.result = result


async def run_workflow(
    workflow: Workflow,
    request_messages: list[dict],
    user_request: str,
    local: LocalTier,
    cloud: CloudTier,
    *,
    clock=None,
) -> WorkflowResult:
    """Execute one workflow end-to-end. ``clock`` is an injectable
    monotonic-ms function (tests pass a stub; None -> real clock)."""
    now = clock or _default_clock
    result = WorkflowResult(text="")

    # --- Phase 1: decompose (LOCAL) ---
    t0 = now()
    subtasks, decompose_tokens, decompose_raw = await _decompose(
        workflow, user_request, local
    )
    result.latency_local_ms += now() - t0
    result.tokens_local += decompose_tokens

    if subtasks is None:
        # Two parse failures -> fall back to a single cloud call for the whole
        # request (logged as workflow-fallback by the caller).
        t0 = now()
        cloud_resp = await cloud.chat(request_messages)
        result.latency_cloud_ms += now() - t0
        result.text = cloud_resp.text
        result.tokens_cloud += cloud_resp.total_tokens
        result.cost_usd += cloud_resp.cost_usd
        result.fell_back = True
        return result

    # Truncate to max_subtasks, then to the budget's max_cloud_calls.
    if len(subtasks) > workflow.decompose.max_subtasks:
        subtasks = subtasks[: workflow.decompose.max_subtasks]
        result.truncated = True
    if len(subtasks) > workflow.budget.max_cloud_calls:
        subtasks = subtasks[: workflow.budget.max_cloud_calls]
        result.truncated = True
    result.subtasks = subtasks

    # --- Phase 2: subagents (CLOUD, parallel, budgeted) ---
    t0 = now()
    sub_results = await _fan_out(workflow, subtasks, cloud)
    result.latency_cloud_ms += now() - t0
    result.subagent_results = sub_results
    for r in sub_results:
        result.tokens_cloud += r.prompt_tokens + r.completion_tokens
        result.cost_usd += r.cost_usd

    if sub_results and all(r.failed for r in sub_results):
        # Cloud entirely unavailable: don't lose the decompose work.
        result.all_subagents_failed = True
        raise WorkflowError("all subagent calls failed", result)

    # --- Phase 3: aggregate (LOCAL) ---
    t0 = now()
    agg = await _aggregate(workflow, user_request, sub_results, result.truncated, local)
    result.latency_local_ms += now() - t0
    result.tokens_local += agg.total_tokens
    result.text = agg.text
    return result


async def _decompose(
    workflow: Workflow, user_request: str, local: LocalTier
) -> tuple[list[Subtask] | None, int, str]:
    """Return (subtasks|None, local_tokens_used, raw_text). None signals a
    hard parse failure after one retry (spec §3.4 step 1)."""
    prompt = _fill(workflow.decompose.prompt_template, {"request": user_request})
    tokens = 0
    resp = await local.chat(
        [{"role": "user", "content": prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    tokens += resp.total_tokens
    parsed = _parse_subtasks(resp.text)
    if parsed is not None:
        return parsed, tokens, resp.text

    # One retry with the parse error appended.
    retry_prompt = (
        prompt
        + "\n\nYour previous response could not be parsed as the required JSON "
        + '{"subtasks": [{"id","instruction","context"}]}. Output ONLY valid JSON.'
    )
    resp2 = await local.chat(
        [{"role": "user", "content": retry_prompt}],
        temperature=0.0,
        response_format={"type": "json_object"},
    )
    tokens += resp2.total_tokens
    parsed2 = _parse_subtasks(resp2.text)
    return parsed2, tokens, resp2.text


async def _fan_out(
    workflow: Workflow, subtasks: list[Subtask], cloud: CloudTier
) -> list[SubagentResult]:
    """One stateless cloud call per subtask, bounded by concurrency and the
    token budget. Individual failures become error results, not exceptions."""
    sem = asyncio.Semaphore(workflow.subagent.concurrency)
    remaining_tokens = {"budget": workflow.budget.max_cloud_tokens}
    lock = asyncio.Lock()

    async def one(task: Subtask) -> SubagentResult:
        async with sem:
            # Cheap pre-check against the shared token budget.
            async with lock:
                if remaining_tokens["budget"] <= 0:
                    return SubagentResult(id=task.id, error="cloud token budget exhausted")
            prompt = _fill(
                workflow.subagent.prompt_template,
                {"instruction": task.instruction, "context": task.context},
            )
            try:
                resp = await cloud.chat(
                    [{"role": "user", "content": prompt}],
                    max_tokens=workflow.subagent.max_tokens,
                )
            except Exception as exc:  # noqa: BLE001 - subagent isolation (spec §3.4)
                return SubagentResult(id=task.id, error=f"{type(exc).__name__}: {exc}")
            async with lock:
                remaining_tokens["budget"] -= resp.total_tokens
            return SubagentResult(
                id=task.id,
                output=resp.text,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                cost_usd=resp.cost_usd,
            )

    return list(await asyncio.gather(*(one(t) for t in subtasks)))


async def _aggregate(
    workflow: Workflow,
    user_request: str,
    sub_results: list[SubagentResult],
    truncated: bool,
    local: LocalTier,
) -> TierResponse:
    payload = _format_subagent_outputs(sub_results, truncated)
    prompt = _fill(
        workflow.aggregate.prompt_template,
        {"request": user_request, "subagent_outputs": payload},
    )
    return await local.chat([{"role": "user", "content": prompt}], temperature=0.3)


# --- helpers ---------------------------------------------------------------


def _fill(template: str, values: dict[str, str]) -> str:
    """Fill ``{name}`` placeholders. Missing placeholders are left intact so a
    template that mentions unrelated braces doesn't blow up."""
    out = template
    for key, val in values.items():
        out = out.replace("{" + key + "}", val)
    return out


def _parse_subtasks(text: str) -> list[Subtask] | None:
    raw = _extract_json(text)
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "subtasks" not in obj:
        return None
    items = obj["subtasks"]
    if not isinstance(items, list):
        return None
    tasks: list[Subtask] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        tasks.append(
            Subtask(
                id=str(item.get("id", f"t{i}")),
                instruction=str(item.get("instruction", "")).strip(),
                context=str(item.get("context", "")).strip(),
            )
        )
    tasks = [t for t in tasks if t.instruction]
    return tasks if tasks else None


def _format_subagent_outputs(sub_results: list[SubagentResult], truncated: bool) -> str:
    lines: list[str] = []
    if truncated:
        lines.append(
            "NOTE: the request produced more subtasks than the budget allowed; "
            "only the first subtasks were executed. Synthesize accordingly.\n"
        )
    for r in sub_results:
        if r.failed:
            lines.append(f"[subtask {r.id}] ERROR: {r.error}")
        else:
            lines.append(f"[subtask {r.id}]\n{r.output}")
    return "\n\n".join(lines)


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _default_clock() -> float:
    import time

    return time.monotonic() * 1000.0
