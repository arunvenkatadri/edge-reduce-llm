"""Schema validation tests (spec §6: must reject sensitive+workflow combos)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from localreduce.policy.compiler import extract_yaml_block, validate_policy_yaml
from localreduce.policy.schema import RoutingPolicy


def _base_policy(**overrides) -> dict:
    data = {
        "version": 1,
        "revision": 1,
        "rules": [
            {"name": "default", "match": {}, "route": "local", "escalation": "allowed"},
        ],
    }
    data.update(overrides)
    return data


def test_minimal_policy_valid():
    policy = RoutingPolicy.model_validate(_base_policy())
    assert policy.rules[-1].name == "default"


def test_rejects_forbidden_escalation_on_workflow_route():
    """A sensitive (escalation=forbidden) rule can never be a workflow — that
    would send data to the cloud."""
    data = _base_policy(
        rules=[
            {
                "name": "bad",
                "match": {"keywords_any": ["ssn"]},
                "route": "workflow",
                "workflow": "wf",
                "escalation": "forbidden",
            },
            {"name": "default", "match": {}, "route": "local"},
        ],
    )
    with pytest.raises(ValidationError) as exc:
        RoutingPolicy.model_validate(data)
    assert "escalation=forbidden" in str(exc.value) or "forbidden" in str(exc.value)


def test_rejects_forbidden_escalation_on_cloud_route():
    data = _base_policy(
        rules=[
            {"name": "bad", "match": {"keywords_any": ["x"]}, "route": "cloud", "escalation": "forbidden"},
            {"name": "default", "match": {}, "route": "local"},
        ]
    )
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate(data)


def test_workflow_route_requires_workflow_name():
    data = _base_policy(
        rules=[
            {"name": "bad", "match": {"keywords_any": ["x"]}, "route": "workflow"},
            {"name": "default", "match": {}, "route": "local"},
        ]
    )
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate(data)


def test_workflow_reference_must_exist():
    data = _base_policy(
        rules=[
            {"name": "r", "match": {"keywords_any": ["x"]}, "route": "workflow", "workflow": "missing"},
            {"name": "default", "match": {}, "route": "local"},
        ]
    )
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate(data)


def test_last_rule_must_be_catch_all():
    data = _base_policy(
        rules=[
            {"name": "only", "match": {"keywords_any": ["x"]}, "route": "local"},
        ]
    )
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate(data)


def test_unique_rule_names():
    data = _base_policy(
        rules=[
            {"name": "dup", "match": {"keywords_any": ["x"]}, "route": "local"},
            {"name": "dup", "match": {}, "route": "local"},
        ]
    )
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate(data)


def test_zero_workflows_is_valid():
    policy = RoutingPolicy.model_validate(_base_policy())
    assert policy.workflows == {}


def test_extra_fields_forbidden():
    data = _base_policy(nonsense=True)
    with pytest.raises(ValidationError):
        RoutingPolicy.model_validate(data)


def test_labels_in_use_collects_union():
    data = _base_policy(
        rules=[
            {"name": "a", "match": {"classifier_labels_any": ["x", "y"]}, "route": "cloud"},
            {"name": "b", "match": {"classifier_labels_any": ["y", "z"]}, "route": "cloud"},
            {"name": "default", "match": {}, "route": "local"},
        ]
    )
    policy = RoutingPolicy.model_validate(data)
    assert policy.labels_in_use() == ["x", "y", "z"]


def test_example_policy_validates():
    """The shipped example policy must be valid against the schema."""
    from pathlib import Path

    import yaml

    example = Path(__file__).resolve().parents[1] / "routing_policy.example.yaml"
    data = yaml.safe_load(example.read_text(encoding="utf-8"))
    policy = RoutingPolicy.model_validate(data)
    assert "research-fanout" in policy.workflows


def test_extract_yaml_block_takes_last_block():
    text = "```yaml\nfoo: 1\n```\nchatter\n```yaml\nbar: 2\n```"
    assert extract_yaml_block(text).strip() == "bar: 2"


def test_validate_policy_yaml_reports_errors():
    policy, errors = validate_policy_yaml("rules: []\nversion: 1")
    assert policy is None
    assert errors
