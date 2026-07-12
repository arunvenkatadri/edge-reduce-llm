"""Pydantic v2 models for ``routing_policy.yaml``.

The schema is intentionally small (spec §2): the compiler chooses keywords,
labels, thresholds and templates, but the *shape* is fixed here. Validation
enforces the invariants the router relies on — most importantly that a rule
can never be both ``escalation: forbidden`` (sensitive, stays local) and
``route: workflow`` (which makes cloud calls). See spec §2 notes.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


# Baseline sensitive terms that force a query to stay local, active unless a
# policy explicitly disables them. Intentionally conservative to limit false
# positives; users add their own via privacy.keywords_any / regex_any.
DEFAULT_SENSITIVE_KEYWORDS: list[str] = [
    "patient",
    "ssn",
    "confidential",
    "internal-only",
]


class Route(str, Enum):
    local = "local"
    cloud = "cloud"
    workflow = "workflow"


class Escalation(str, Enum):
    allowed = "allowed"
    forbidden = "forbidden"


class Match(BaseModel):
    """Matcher block for a rule. All fields optional; an empty match ``{}``
    is the catch-all default rule."""

    model_config = ConfigDict(extra="forbid")

    keywords_any: list[str] = Field(default_factory=list)
    regex_any: list[str] = Field(default_factory=list)
    classifier_labels_any: list[str] = Field(default_factory=list)


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    match: Match = Field(default_factory=Match)
    route: Route
    # Only meaningful for route=local. Default: allowed for local, forbidden
    # is an explicit opt-out that pins a sensitive query to the local tier.
    escalation: Escalation | None = None
    # Required iff route == workflow; must reference a key in workflows.
    workflow: str | None = None

    @model_validator(mode="after")
    def _check_route_invariants(self) -> "Rule":
        if self.route == Route.workflow and not self.workflow:
            raise ValueError(
                f"rule '{self.name}': route=workflow requires a 'workflow' name"
            )
        if self.route != Route.workflow and self.workflow:
            raise ValueError(
                f"rule '{self.name}': 'workflow' is only valid with route=workflow"
            )
        # Sensitivity/difficulty are separate axes: a forbidden-escalation rule
        # must stay local. It can never be a workflow (workflow = cloud calls).
        if self.escalation == Escalation.forbidden and self.route != Route.local:
            raise ValueError(
                f"rule '{self.name}': escalation=forbidden is only valid with "
                f"route=local (sensitive data must never leave the machine)"
            )
        return self


class DecomposeStage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_template: str
    max_subtasks: int = Field(default=5, ge=1, le=50)


class SubagentStage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_template: str
    max_tokens: int = Field(default=4096, ge=1)
    concurrency: int = Field(default=3, ge=1, le=32)


class AggregateStage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_template: str


class WorkflowBudget(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_cloud_calls: int = Field(default=6, ge=1)
    max_cloud_tokens: int = Field(default=30000, ge=1)


class Workflow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decompose: DecomposeStage
    subagent: SubagentStage
    aggregate: AggregateStage
    budget: WorkflowBudget = Field(default_factory=WorkflowBudget)


class Privacy(BaseModel):
    """Hard privacy guard (spec §2: sensitivity is an independent axis).

    Evaluated by the router BEFORE any rule. A match forces the query local
    with escalation forbidden — the answer never leaves the machine, regardless
    of what the rules say. This is a guarantee independent of rule ordering or
    the compiler getting a sensitive rule right. Built-in defaults are always
    active unless ``use_default_keywords`` is set false.
    """

    model_config = ConfigDict(extra="forbid")

    keywords_any: list[str] = Field(default_factory=list)  # user-added terms
    regex_any: list[str] = Field(default_factory=list)
    use_default_keywords: bool = True
    rule_name: str = "privacy-guard"

    def effective_keywords(self) -> list[str]:
        """User keywords plus built-in defaults (unless disabled), lowercased
        and de-duplicated for case-insensitive substring matching."""
        kws = {k.lower() for k in self.keywords_any}
        if self.use_default_keywords:
            kws.update(DEFAULT_SENSITIVE_KEYWORDS)
        return sorted(kws)


class EscalationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["self_score"] = "self_score"
    threshold: int = Field(default=6, ge=0, le=10)
    max_escalations_per_hour: int = Field(default=30, ge=0)


class CloudTier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "claude-sonnet-4-6"
    max_tokens: int = Field(default=4096, ge=1)


class LocalTier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://localhost:11434/v1"
    model: str = "qwen3:14b"


class RoutingPolicy(BaseModel):
    """Top-level policy document (spec §2)."""

    model_config = ConfigDict(extra="forbid")

    version: Literal[1] = 1
    revision: int = Field(default=1, ge=1)
    compiled_at: str | None = None
    compiled_by: str | None = None
    local_model: str | None = None

    rules: list[Rule]
    workflows: dict[str, Workflow] = Field(default_factory=dict)
    privacy: Privacy = Field(default_factory=Privacy)
    escalation: EscalationSettings = Field(default_factory=EscalationSettings)
    cloud: CloudTier = Field(default_factory=CloudTier)
    local: LocalTier = Field(default_factory=LocalTier)

    @model_validator(mode="after")
    def _check_policy_invariants(self) -> "RoutingPolicy":
        if not self.rules:
            raise ValueError("policy must define at least one rule")

        # Every workflow-routed rule must reference a defined workflow.
        for rule in self.rules:
            if rule.route == Route.workflow and rule.workflow not in self.workflows:
                raise ValueError(
                    f"rule '{rule.name}' references undefined workflow "
                    f"'{rule.workflow}'"
                )

        # The last rule should be the catch-all so every request routes.
        last = self.rules[-1]
        if last.match.keywords_any or last.match.regex_any or last.match.classifier_labels_any:
            raise ValueError(
                "the final rule must be a catch-all (empty match {}) so every "
                "request is routed"
            )

        # Unique rule names keep the decision log unambiguous.
        names = [r.name for r in self.rules]
        if len(names) != len(set(names)):
            raise ValueError("rule names must be unique")

        return self

    def labels_in_use(self) -> list[str]:
        """Union of all classifier labels referenced by rules — the closed set
        the local classifier is allowed to choose from (spec §3.2)."""
        labels: set[str] = set()
        for rule in self.rules:
            labels.update(rule.match.classifier_labels_any)
        return sorted(labels)
