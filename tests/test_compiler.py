"""Compiler tests (spec §2): YAML extraction, validation, scoped-tune enforcement,
and the diff — all without touching the Anthropic API."""

from __future__ import annotations

import yaml

from localreduce.policy.compiler import (
    build_tune_system_prompt,
    check_scope,
    colorized_diff,
    extract_yaml_block,
    validate_policy_yaml,
)
from localreduce.policy.schema import RoutingPolicy

_POLICY_YAML = """
version: 1
revision: 2
rules:
  - name: research
    match: {classifier_labels_any: [multi_part_research]}
    route: workflow
    workflow: wf
  - name: default
    match: {}
    route: local
    escalation: allowed
workflows:
  wf:
    decompose: {prompt_template: "decompose {request}", max_subtasks: 5}
    subagent: {prompt_template: "work {instruction} {context}", max_tokens: 4096, concurrency: 3}
    aggregate: {prompt_template: "agg {subagent_outputs}"}
    budget: {max_cloud_calls: 6, max_cloud_tokens: 30000}
"""


def test_extract_from_fenced_block():
    reply = "Here you go:\n```yaml\nversion: 1\n```"
    assert "version: 1" in extract_yaml_block(reply)


def test_extract_returns_none_without_block():
    assert extract_yaml_block("just a question, no yaml") is None


def test_validate_good_policy():
    policy, errors = validate_policy_yaml(_POLICY_YAML)
    assert policy is not None
    assert errors == []


def test_validate_reports_forbidden_combo():
    bad = """
version: 1
rules:
  - name: bad
    match: {keywords_any: [ssn]}
    route: workflow
    workflow: wf
    escalation: forbidden
  - name: default
    match: {}
    route: local
workflows:
  wf:
    decompose: {prompt_template: "{request}"}
    subagent: {prompt_template: "{instruction}{context}"}
    aggregate: {prompt_template: "{subagent_outputs}"}
"""
    policy, errors = validate_policy_yaml(bad)
    assert policy is None
    assert errors


def test_scope_check_passes_when_only_template_changed():
    current = _POLICY_YAML
    new = RoutingPolicy.model_validate(yaml.safe_load(_POLICY_YAML))
    new.workflows["wf"].decompose.prompt_template = "NEW decompose {request}"
    violations = check_scope(current, new, "wf")
    assert violations == []


def test_scope_check_flags_out_of_scope_rule_change():
    current = _POLICY_YAML
    new = RoutingPolicy.model_validate(yaml.safe_load(_POLICY_YAML))
    new.rules[0].name = "renamed"  # out of scope
    violations = check_scope(current, new, "wf")
    assert violations


def test_scope_check_flags_non_template_workflow_change():
    current = _POLICY_YAML
    new = RoutingPolicy.model_validate(yaml.safe_load(_POLICY_YAML))
    new.workflows["wf"].decompose.max_subtasks = 2  # not a template field
    violations = check_scope(current, new, "wf")
    assert violations


def test_colorized_diff_marks_changes():
    diff = colorized_diff("a: 1\nb: 2\n", "a: 1\nb: 3\n")
    assert "b: 3" in diff
    assert "\033[32m" in diff  # green add
    assert "\033[31m" in diff  # red remove


def test_tune_prompt_includes_current_and_summary():
    prompt = build_tune_system_prompt("version: 1", "route mix: local 80%", None)
    assert "version: 1" in prompt
    assert "route mix: local 80%" in prompt


def test_tune_prompt_scoped_note():
    prompt = build_tune_system_prompt("version: 1", "", "research-fanout")
    assert "SCOPED TUNE" in prompt
    assert "research-fanout" in prompt
