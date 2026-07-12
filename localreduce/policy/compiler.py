"""Policy compiler (spec §2): the setup-interview loop shared by ``init`` and
``tune``.

``init`` is just ``tune`` with an empty current policy and no log history — one
code path, as the spec requires. The frontier model conducts the interview and
emits a complete policy as a single fenced YAML block; this module extracts,
validates (with one repair round), diffs, and hands the result back to the CLI
for the approve/write flow.
"""

from __future__ import annotations

import difflib
import re

import yaml
from pydantic import ValidationError

from .schema import RoutingPolicy

YAML_BLOCK_RE = re.compile(r"```(?:ya?ml)?\s*\n(.*?)```", re.DOTALL)

_SCHEMA_CONTRACT = """\
The policy MUST be valid against this schema (pydantic v2):

- version: 1 (literal)
- revision: int >= 1
- compiled_at, compiled_by, local_model: optional strings
- rules: ordered list; FIRST MATCH WINS. Each rule:
    name: unique string
    match: {keywords_any: [str], regex_any: [str], classifier_labels_any: [str]}
           (all optional; empty match {} is the catch-all)
    route: "local" | "cloud" | "workflow"
    escalation: "allowed" | "forbidden"  (only meaningful for route=local)
    workflow: <name>  (REQUIRED iff route=workflow; must key into workflows:)
  RULES:
    * The LAST rule must be a catch-all with match: {} so everything routes.
    * escalation: forbidden is ONLY valid with route=local. A sensitive query
      that must never leave the machine uses route=local + escalation:forbidden.
      It can NEVER be route=workflow (workflows make cloud calls).
- workflows: map of name -> {decompose:{prompt_template,max_subtasks},
    subagent:{prompt_template,max_tokens,concurrency},
    aggregate:{prompt_template}, budget:{max_cloud_calls,max_cloud_tokens}}
  Template placeholders you may use: decompose uses {request}; subagent uses
  {instruction} and {context}; aggregate uses {request} and {subagent_outputs}.
  The decompose template MUST instruct the local model to output strict JSON:
  {"subtasks":[{"id":"...","instruction":"...","context":"..."}]}
- privacy: {keywords_any:[str], regex_any:[str], use_default_keywords:bool}
  The HARD privacy guard, checked before any rule. A match forces the query
  local with escalation forbidden — it never leaves the machine. Built-in
  defaults (patient, ssn, confidential, internal-only) are always on unless
  use_default_keywords is false. Put terms/patterns the user says must stay
  on-device HERE, not only in a rule — this guarantee is independent of rule
  ordering. You may ALSO keep a sensitive rule (route:local, escalation:
  forbidden) for classifier-label-based detection; the two layers complement.
- escalation: {method:"self_score", threshold:0..10, max_escalations_per_hour}
- cloud: {model, max_tokens}
- local: {base_url, model}

Sensitivity and difficulty are INDEPENDENT axes. Calibrate the rules to the
local model's actual capability (a 7B laptop model needs more cloud offload
than a 70B Spark model). Emit the ENTIRE policy as ONE fenced ```yaml block.
"""

INIT_SYSTEM_PROMPT = f"""\
You are the local-reduce policy compiler. You are conducting a short setup
interview (5-10 adaptive questions, no fixed script) to compile a routing
policy for a hybrid local/frontier LLM system.

Interview the user about:
  - What kinds of queries they send day-to-day and rough proportions.
  - Which tasks are quality-critical vs. good-enough-is-fine.
  - Which involve sensitive data that must NEVER leave the machine
    (sensitivity is independent from difficulty).
  - Latency tolerance per task type.
  - The local model being served (name, size, quantization) so you can
    calibrate rules to its real capability.

If the user describes recurring COMPLEX tasks (research reports, multi-file
code review, competitive analysis), compile a workflow for each: a decompose
template (LOCAL), a stateless subagent role template (CLOUD), and an aggregate
template (LOCAL). Workflows are optional; zero workflows is valid.

Ask ONE focused question per turn. When you have enough to compile, emit the
final policy as a single fenced ```yaml block and nothing else after it.

{_SCHEMA_CONTRACT}
"""

# Uses %%TOKEN%% placeholders (not str.format) because the embedded schema
# contract contains literal braces that would collide with .format fields.
TUNE_SYSTEM_PROMPT_TEMPLATE = f"""\
You are the local-reduce policy compiler, reopening an existing policy to tune
it. You already know what you compiled last time and how it is performing.

CURRENT POLICY (verbatim):
```yaml
%%CURRENT_POLICY%%```

DECISION-LOG SUMMARY since last compile:
%%LOG_SUMMARY%%

The user will describe, in plain language, what they want changed. You do not
need them to know the schema. Ask clarifying questions only if needed, then
emit a COMPLETE new policy (not a diff) as a single fenced ```yaml block.
Bump the revision by 1 from the current policy. Preserve everything the user
did not ask to change.

%%SCOPE_NOTE%%

{_SCHEMA_CONTRACT}
"""

SCOPE_NOTE_TEMPLATE = """\
SCOPED TUNE: the user is only recompiling the '%%WORKFLOW%%' workflow's three
templates. Change ONLY workflows.%%WORKFLOW%%.decompose/subagent/aggregate
prompt_template values. Every other field — all rules, other workflows, budgets,
escalation, cloud, local, and this workflow's non-template fields — MUST remain
byte-for-byte identical to the current policy.
"""


def extract_yaml_block(text: str) -> str | None:
    """Pull the last fenced YAML block out of a model reply (the final policy)."""
    matches = YAML_BLOCK_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def validate_policy_yaml(yaml_str: str) -> tuple[RoutingPolicy | None, list[str]]:
    """Parse + validate. Returns (policy|None, error_messages)."""
    try:
        data = yaml.safe_load(yaml_str)
    except yaml.YAMLError as exc:
        return None, [f"YAML parse error: {exc}"]
    if not isinstance(data, dict):
        return None, ["policy must be a YAML mapping"]
    try:
        policy = RoutingPolicy.model_validate(data)
    except ValidationError as exc:
        return None, [_fmt_err(e) for e in exc.errors()]
    return policy, []


def _fmt_err(err: dict) -> str:
    loc = ".".join(str(x) for x in err.get("loc", []))
    return f"{loc}: {err.get('msg')}"


def check_scope(
    current_yaml: str, new_policy: RoutingPolicy, scoped_workflow: str
) -> list[str]:
    """For ``tune --workflow X``: verify nothing outside workflow X's templates
    changed (spec §2 scoped tuning). Returns a list of violations."""
    try:
        current = RoutingPolicy.model_validate(yaml.safe_load(current_yaml))
    except (ValidationError, yaml.YAMLError) as exc:
        return [f"could not parse current policy for scope check: {exc}"]

    violations: list[str] = []
    cur = current.model_dump()
    new = new_policy.model_dump()

    if scoped_workflow not in cur.get("workflows", {}):
        return [f"scoped workflow '{scoped_workflow}' not in current policy"]
    if scoped_workflow not in new.get("workflows", {}):
        return [f"scoped workflow '{scoped_workflow}' missing from new policy"]

    # Compare everything except the scoped workflow's template fields.
    for key in cur:
        if key in ("compiled_at", "revision"):
            continue
        if key == "workflows":
            for wf_name, wf in cur["workflows"].items():
                new_wf = new["workflows"].get(wf_name)
                if wf_name != scoped_workflow:
                    if new_wf != wf:
                        violations.append(f"workflow '{wf_name}' changed but is out of scope")
                    continue
                # Scoped workflow: only prompt_template fields may differ.
                for stage in ("decompose", "subagent", "aggregate", "budget"):
                    for field, val in wf[stage].items():
                        if field == "prompt_template":
                            continue
                        if new_wf[stage].get(field) != val:
                            violations.append(
                                f"workflows.{wf_name}.{stage}.{field} changed but is out of scope"
                            )
        elif new.get(key) != cur.get(key):
            violations.append(f"'{key}' changed but is out of scope")
    return violations


def colorized_diff(old_yaml: str, new_yaml: str) -> str:
    """Unified diff with ANSI color for the terminal (spec §2 ``tune`` flow)."""
    old_lines = old_yaml.splitlines(keepends=True)
    new_lines = new_yaml.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines, new_lines, fromfile="current", tofile="proposed"
    )
    out = []
    for line in diff:
        if line.startswith("+") and not line.startswith("+++"):
            out.append(f"\033[32m{line}\033[0m")
        elif line.startswith("-") and not line.startswith("---"):
            out.append(f"\033[31m{line}\033[0m")
        elif line.startswith("@@"):
            out.append(f"\033[36m{line}\033[0m")
        else:
            out.append(line)
    return "".join(out)


def build_tune_system_prompt(
    current_policy_yaml: str, log_summary: str, scoped_workflow: str | None = None
) -> str:
    scope_note = ""
    if scoped_workflow:
        scope_note = SCOPE_NOTE_TEMPLATE.replace("%%WORKFLOW%%", scoped_workflow)
    return (
        TUNE_SYSTEM_PROMPT_TEMPLATE.replace(
            "%%CURRENT_POLICY%%", current_policy_yaml or "(none — this is a fresh init)\n"
        )
        .replace("%%LOG_SUMMARY%%", log_summary or "(no decision log yet)")
        .replace("%%SCOPE_NOTE%%", scope_note)
    )


class InterviewSession:
    """Wraps the Anthropic Messages API for the terminal interview loop. The
    client is injectable so tests can drive it without network access."""

    def __init__(self, system_prompt: str, model: str, client=None) -> None:
        self.system_prompt = system_prompt
        self.model = model
        self._client = client
        self.messages: list[dict] = []

    def _get_client(self):
        if self._client is None:
            from anthropic import Anthropic

            self._client = Anthropic()
        return self._client

    def send(self, user_text: str) -> str:
        self.messages.append({"role": "user", "content": user_text})
        resp = self._get_client().messages.create(
            model=self.model,
            max_tokens=4096,
            system=self.system_prompt,
            messages=self.messages,
        )
        text = "".join(
            b.text for b in resp.content if getattr(b, "type", None) == "text"
        )
        self.messages.append({"role": "assistant", "content": text})
        return text
