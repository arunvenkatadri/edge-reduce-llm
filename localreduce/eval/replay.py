"""``localreduce replay`` (spec §5).

Two modes:

  * plain replay — run each prompt forced-local and forced-cloud, then have the
    cloud model blind-judge (randomized A/B) which answer is better. Headline:
    % of queries where local was as good or better.
  * ``--workflow`` — run each prompt three ways (compiled workflow, single cloud
    call, naive self-orchestrated cloud agent loop), blind-judge quality, and
    report tokens + cost. Headline: compiled-workflow quality-per-dollar vs. the
    frontier doing everything.

Randomization uses a caller-seeded RNG so runs are reproducible.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from ..policy.schema import RoutingPolicy, Workflow
from ..router.engine import RouterEngine
from ..router.tiers import CloudTier
from ..workflow.executor import run_workflow


def load_prompts(path: Path) -> list[dict]:
    """One JSON object per line. Each must have ``messages`` (OpenAI format) or
    a bare ``prompt`` string."""
    prompts: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "messages" not in obj and "prompt" in obj:
            obj["messages"] = [{"role": "user", "content": obj["prompt"]}]
        prompts.append(obj)
    return prompts


async def blind_judge(
    cloud: CloudTier, request: str, answer_a: str, answer_b: str, rng: random.Random
) -> str:
    """Return 'a', 'b', or 'tie'. Order is randomized before presenting so the
    judge can't be biased by position; the mapping is undone here."""
    swap = rng.random() < 0.5
    first, second = (answer_b, answer_a) if swap else (answer_a, answer_b)
    prompt = (
        "You are a blind judge. Given a request and two answers, decide which "
        "answer is better for correctness and completeness. Respond with strict "
        'JSON: {"winner": "1" | "2" | "tie"}. Output only the JSON.\n\n'
        f"REQUEST:\n{request}\n\nANSWER 1:\n{first}\n\nANSWER 2:\n{second}"
    )
    resp = await cloud.chat([{"role": "user", "content": prompt}], temperature=0.0)
    winner = _parse_winner(resp.text)
    if winner == "tie":
        return "tie"
    # Map "1"/"2" back to a/b, accounting for the swap.
    first_is_a = not swap
    if winner == "1":
        return "a" if first_is_a else "b"
    return "b" if first_is_a else "a"


def _parse_winner(text: str) -> str:
    import re

    try:
        start, end = text.find("{"), text.rfind("}")
        obj = json.loads(text[start : end + 1])
        w = str(obj.get("winner", "")).lower()
        if w in ("1", "2", "tie"):
            return w
    except (json.JSONDecodeError, ValueError):
        pass
    m = re.search(r"\b(1|2|tie)\b", text.lower())
    return m.group(1) if m else "tie"


@dataclass
class ReplayOutcome:
    total: int = 0
    local_wins: int = 0
    cloud_wins: int = 0
    ties: int = 0
    details: list[dict] = field(default_factory=list)

    @property
    def local_as_good_or_better_pct(self) -> float:
        if self.total == 0:
            return 0.0
        return (self.local_wins + self.ties) / self.total * 100


async def replay(engine: RouterEngine, prompts: list[dict], seed: int = 0) -> ReplayOutcome:
    rng = random.Random(seed)
    outcome = ReplayOutcome()
    for p in prompts:
        messages = p["messages"]
        request_text = _request_text(messages)
        local = await engine.handle(messages, force_route="local")
        cloud = await engine.handle(messages, force_route="cloud")
        winner = await blind_judge(
            engine.cloud, request_text, local.text, cloud.text, rng
        )
        outcome.total += 1
        if winner == "a":
            outcome.local_wins += 1
        elif winner == "b":
            outcome.cloud_wins += 1
        else:
            outcome.ties += 1
        outcome.details.append(
            {"request": request_text[:80], "winner": {"a": "local", "b": "cloud", "tie": "tie"}[winner]}
        )
    return outcome


@dataclass
class WorkflowReplayOutcome:
    total: int = 0
    # pairwise wins between the three variants
    wins: dict[str, int] = field(default_factory=lambda: {"workflow": 0, "single": 0, "naive": 0})
    cost: dict[str, float] = field(default_factory=lambda: {"workflow": 0.0, "single": 0.0, "naive": 0.0})
    tokens: dict[str, int] = field(default_factory=lambda: {"workflow": 0, "single": 0, "naive": 0})
    details: list[dict] = field(default_factory=list)


async def replay_workflow(
    policy: RoutingPolicy,
    engine: RouterEngine,
    workflow_name: str,
    prompts: list[dict],
    seed: int = 0,
) -> WorkflowReplayOutcome:
    """Three-way comparison for workflow-routed prompts (spec §5)."""
    rng = random.Random(seed)
    workflow = policy.workflows[workflow_name]
    outcome = WorkflowReplayOutcome()

    for p in prompts:
        messages = p["messages"]
        request_text = _request_text(messages)

        # (a) compiled workflow
        wf = await run_workflow(
            workflow, messages, request_text, engine.local, engine.cloud
        )
        # (b) single cloud call
        single = await engine.cloud.chat(messages)
        # (c) naive cloud agent loop (frontier decomposes/works/aggregates itself)
        naive = await _naive_agent_loop(engine.cloud, workflow, request_text)

        outcome.total += 1
        outcome.cost["workflow"] += wf.cost_usd
        outcome.cost["single"] += single.cost_usd
        outcome.cost["naive"] += naive["cost"]
        outcome.tokens["workflow"] += wf.tokens_cloud
        outcome.tokens["single"] += single.total_tokens
        outcome.tokens["naive"] += naive["tokens"]

        # Pairwise blind judgements to rank the three.
        w_vs_s = await blind_judge(engine.cloud, request_text, wf.text, single.text, rng)
        w_vs_n = await blind_judge(engine.cloud, request_text, wf.text, naive["text"], rng)
        s_vs_n = await blind_judge(engine.cloud, request_text, single.text, naive["text"], rng)
        _tally(outcome.wins, "workflow", "single", w_vs_s)
        _tally(outcome.wins, "workflow", "naive", w_vs_n)
        _tally(outcome.wins, "single", "naive", s_vs_n)

        outcome.details.append(
            {
                "request": request_text[:80],
                "workflow_vs_single": w_vs_s,
                "workflow_vs_naive": w_vs_n,
            }
        )
    return outcome


def _tally(wins: dict[str, int], a_name: str, b_name: str, winner: str) -> None:
    if winner == "a":
        wins[a_name] += 1
    elif winner == "b":
        wins[b_name] += 1


async def _naive_agent_loop(cloud: CloudTier, workflow: Workflow, request: str) -> dict:
    """Baseline: the frontier model does the whole map-reduce itself in cloud
    calls — decompose, work each part, aggregate. Costs are summed."""
    total_tokens = 0
    total_cost = 0.0

    decompose_prompt = (
        "Break this request into independent subtasks and answer each, then "
        "synthesize a single complete final answer. Do all the work yourself.\n\n"
        f"REQUEST:\n{request}"
    )
    resp = await cloud.chat(
        [{"role": "user", "content": decompose_prompt}],
        max_tokens=workflow.subagent.max_tokens * 2,
    )
    total_tokens += resp.total_tokens
    total_cost += resp.cost_usd
    return {"text": resp.text, "tokens": total_tokens, "cost": total_cost}


def _request_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            return c if isinstance(c, str) else str(c)
    return ""


def render_replay(outcome: ReplayOutcome) -> str:
    lines = ["=== localreduce replay (local vs cloud) ==="]
    lines.append(f"prompts judged: {outcome.total}")
    lines.append(f"  local better:  {outcome.local_wins}")
    lines.append(f"  cloud better:  {outcome.cloud_wins}")
    lines.append(f"  ties:          {outcome.ties}")
    lines.append("")
    lines.append(
        f"HEADLINE: local was as good or better on "
        f"{outcome.local_as_good_or_better_pct:.1f}% of queries"
    )
    return "\n".join(lines)


def render_workflow_replay(outcome: WorkflowReplayOutcome) -> str:
    lines = ["=== localreduce replay --workflow ==="]
    lines.append(f"prompts judged: {outcome.total}")
    lines.append("")
    lines.append("pairwise wins:")
    for name, w in outcome.wins.items():
        lines.append(f"  {name:<10} {w}")
    lines.append("")
    lines.append("cost (USD) / cloud tokens:")
    for name in ("workflow", "single", "naive"):
        lines.append(
            f"  {name:<10} ${outcome.cost[name]:.4f}  ({outcome.tokens[name]} tok)"
        )
    lines.append("")
    if outcome.total:
        wf_cost = outcome.cost["workflow"] or 1e-9
        naive_cost = outcome.cost["naive"]
        lines.append(
            f"HEADLINE: compiled workflow vs. frontier-does-everything — "
            f"workflow won {outcome.wins['workflow']} pairings at "
            f"{naive_cost / wf_cost:.2f}x the cost ratio (naive/workflow)"
        )
    return "\n".join(lines)
