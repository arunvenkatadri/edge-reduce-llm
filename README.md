# local-reduce

![Edge Reduce LLM — the intelligent router for the LLM era](docs/banner.png)

Reduce your LLM bill by running an open-weight model locally and farming out
only the hard queries to a frontier model — built on **one inversion, applied
twice**:

1. **Routing.** A local model handles the bulk of queries; the Claude API
   handles only what the local tier can't.
2. **The map-reduce flip.** For complex tasks the *local* model is the
   orchestrator/reduce node: it fans out narrow, stateless subagent calls to the
   frontier model, then aggregates locally. Coordination happens where tokens
   are free; frontier prices are paid only for the hard sub-problems.

In both cases the intelligence-critical design work — routing rules, task
decomposition templates, aggregation logic — is **compiled by a frontier model
during a setup interview**, then executed locally forever after. Expensive
intelligence at compile time, cheap execution at runtime.

> Status: personal project. Optimize for fun, learning, and two benchmark
> numbers — *% of real queries the local tier handles acceptably* and
> *compiled-workflow cost vs. a naive frontier agent loop on the same task.*

## Architecture

```
  client (OpenAI-format) ──▶ router (FastAPI, :8800)
                               │  1. classify(request) via routing_policy
                               │  2. dispatch
              ┌────────────────┼─────────────────────┐
        route=local       route=cloud           route=workflow
              ▼                ▼                     ▼
          Ollama          Claude API      decompose ─ LOCAL
        (Mac/Win/Spark)                   subagents ─ CLOUD ×N (parallel)
              │ low confidence?           aggregate ─ LOCAL
              └─▶ escalate ─▶ Claude API
  All decisions + outcomes ─▶ decision_log (SQLite) ─▶ eval/report CLI
```

Five components:

| Package | Role |
|---|---|
| `localreduce/policy/` | policy compiler (setup interview → `routing_policy.yaml`) |
| `localreduce/router/` | OpenAI-compatible proxy that executes the policy |
| `localreduce/workflow/` | fan-out/fan-in executor (local orchestrates, frontier works) |
| `localreduce/log/` | SQLite decision log |
| `localreduce/eval/` | replay + report CLI producing the benchmark numbers |

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.11+. Cross-platform: Apple Silicon Mac, Windows (NVIDIA GPU),
DGX Spark (Linux ARM64). The local tier is [Ollama](https://ollama.com) on all
three (`http://localhost:11434/v1`), swappable for vLLM via config with zero
router changes.

Set your API key for the compiler and the cloud tier:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Quick start

```bash
# 1. Compile a policy via an interactive interview with Claude.
localreduce init                       # writes routing_policy.yaml
#    (or start from the shipped example:)
cp routing_policy.example.yaml routing_policy.yaml

# 2. Serve the OpenAI-compatible proxy.
localreduce serve                      # http://127.0.0.1:8800

# 3. Point any OpenAI client at it.
export OPENAI_BASE_URL=http://127.0.0.1:8800/v1

# 4. See how it's doing.
localreduce report
localreduce replay examples/prompts.jsonl
localreduce replay --workflow research-fanout examples/workflow_prompts.jsonl
```

Every response carries routing headers so the decision is always visible:

| Header | Meaning |
|---|---|
| `x-localreduce-route` | `local` / `cloud` / `escalated` / `workflow` / `cloud-failover` / `workflow-fallback` |
| `x-localreduce-rule` | the matched rule (or `privacy-guard`) |
| `x-localreduce-model` | the model that actually produced the returned answer (mirrors the body's `model` field) |
| `x-localreduce-subagent-model` | workflows only — the cloud worker model behind the fan-out |
| `x-localreduce-confidence` | self-score, or `null` |
| `x-localreduce-subagents` | workflows only — number of subagents |
| `x-localreduce-warning` | present on degraded paths (failover, escalation-failed, …) |

For a workflow the final answer is written by the **local** aggregator, so
`x-localreduce-model` reports the local model and `x-localreduce-subagent-model`
names the cloud worker — the fan-out is never hidden behind a single label.

## Commands

| Command | What it does |
|---|---|
| `localreduce init` | run the setup interview, compile `routing_policy.yaml` |
| `localreduce tune` | reopen the interview with the current policy + a decision-log summary; emit a new revision behind a colorized diff you approve |
| `localreduce tune --workflow <name>` | scoped tune — recompile just one workflow's templates; the validator rejects any out-of-scope change |
| `localreduce rollback` | restore the previous policy revision instantly |
| `localreduce serve` | start the router proxy |
| `localreduce report` | route mix, escalation rate by rule, latency percentiles, cloud spend, and estimated spend if 100% had gone to cloud (the savings headline) |
| `localreduce replay <file.jsonl>` | run each prompt forced-local and forced-cloud, blind-judge which is better → *% where local was as good or better* |
| `localreduce replay --workflow <name> <file.jsonl>` | run each prompt three ways (compiled workflow / single cloud call / naive cloud agent loop), blind-judge quality, report tokens + cost |

`init` and `tune` are one code path — `init` is `tune` with an empty current
policy and no log history. Every approved tune archives the old policy to
`policy_history/` and bumps `revision:`; `rollback` restores it.

## Keeping queries on-device

Sensitivity is treated as a hard guarantee, not a routing preference. A
top-level `privacy` block is checked **before any rule** — and before the
forced routes used by eval or a client override — so a matching query is pinned
local with escalation forbidden and can never leave the machine:

```yaml
privacy:
  keywords_any: ["nda", "acme-internal"]      # your terms (case-insensitive)
  regex_any: ["\\b\\d{3}-\\d{2}-\\d{4}\\b"]    # e.g. an SSN pattern
  use_default_keywords: true                   # baseline: patient, ssn,
                                               # confidential, internal-only
```

The built-in defaults (`patient`, `ssn`, `confidential`, `internal-only`) are
always active unless you set `use_default_keywords: false`, so a brand-new or
minimal policy still protects the obvious cases. The check runs on the raw text
with no model call, so nothing is sent anywhere to decide. You can *also* keep a
sensitive rule (`route: local`, `escalation: forbidden`) for
classifier-label-based detection — the two layers complement each other, but the
`privacy` guard is the one that doesn't depend on rule ordering or the compiler
getting a rule right.

## The policy

`routing_policy.yaml` is compiled, not hand-authored (though you can — see
`routing_policy.example.yaml`). Key invariants the schema enforces:

- **Sensitivity and difficulty are separate axes.** `escalation: forbidden`
  pins a query to the local tier even when the answer is mediocre — a
  hard-but-sensitive query stays home. The validator rejects a rule that is both
  `escalation: forbidden` and `route: workflow`, because workflow subagent calls
  are cloud calls.
- **First match wins**; the last rule must be a catch-all (`match: {}`).
- Matchers, cheapest first: `keywords_any` (substring) → `regex_any` →
  `classifier_labels_any` (one local-model call). Classification runs on the
  **local** model, so it can't leak sensitive content.

## The map-reduce flip (workflows)

A workflow runs in exactly three phases, one fan-out level, no nesting:

1. **Decompose (LOCAL).** Fill the compiled template; the local model returns
   strict JSON subtasks. Malformed → one retry → fall back to a single cloud
   call for the whole request.
2. **Subagents (CLOUD, parallel).** One stateless Claude call per subtask, under
   a concurrency semaphore and hard token/call budgets. Each subagent sees
   **only** its instruction + context slice — never the full request, never
   sibling outputs. That's the need-to-know property and the cost property in
   one mechanism. Individual failures become errors passed to aggregation, not
   aborts.
3. **Aggregate (LOCAL).** The local model synthesizes the final answer. No
   further cloud calls.

The interesting failure mode — decomposition is intelligence-critical yet
assigned to the weak model — is mitigated by the compiled template and measured
by `replay --workflow`.

## Configuration (env vars)

| Var | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | cloud tier + compiler |
| `LOCALREDUCE_POLICY_PATH` | policy file location (default `./routing_policy.yaml`) |
| `LOCALREDUCE_LOCAL_BASE_URL` | override the local tier base URL |
| `LOCALREDUCE_DB_PATH` | decision-log DB (default: platform data dir) |
| `LOCALREDUCE_LOG_BODIES` | `1` to persist request/response bodies (default off) |
| `LOCALREDUCE_INTERVIEW_MODEL` | model used to conduct the interview |

No secrets are ever written to the policy file or the log.

## Tests

```bash
pytest
```

The suite uses in-process fake tiers (no network) and runs identically on macOS,
Windows and Linux. It covers the schema invariants (including the forbidden
sensitive+workflow combo), matchers, the full router flow (forbidden-escalation
path explicitly), and the workflow executor (malformed JSON, budget caps,
partial subagent failure, need-to-know isolation).

## Out of scope (v1)

Streaming for escalated/workflow responses, auth, response caching,
embedding-based classifiers, nested workflows, mid-flight re-planning, subagent
tool use, and the automatic policy-audit loop (v2).
