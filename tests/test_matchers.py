"""Matcher tests (spec §3.2)."""

from __future__ import annotations

from localreduce.policy.schema import RoutingPolicy
from localreduce.router.matchers import (
    PolicyMatcher,
    extract_classification_text,
)


def _policy() -> RoutingPolicy:
    return RoutingPolicy.model_validate(
        {
            "version": 1,
            "rules": [
                {
                    "name": "sensitive",
                    "match": {"keywords_any": ["ssn", "patient"]},
                    "route": "local",
                    "escalation": "forbidden",
                },
                {
                    "name": "regex-invoice",
                    "match": {"regex_any": [r"INV-\d{4}"]},
                    "route": "cloud",
                },
                {
                    "name": "research",
                    "match": {"classifier_labels_any": ["multi_part_research"]},
                    "route": "workflow",
                    "workflow": "wf",
                },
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


def test_keyword_match_case_insensitive():
    m = PolicyMatcher(_policy())
    result = m.match("My SSN is 123", classifier=lambda t, l: [])
    assert result.rule.name == "sensitive"


def test_regex_match():
    m = PolicyMatcher(_policy())
    result = m.match("see invoice INV-1234 please", classifier=lambda t, l: [])
    assert result.rule.name == "regex-invoice"


def test_classifier_label_match():
    m = PolicyMatcher(_policy())
    result = m.match("compare these five topics", classifier=lambda t, l: ["multi_part_research"])
    assert result.rule.name == "research"


def test_falls_through_to_default():
    m = PolicyMatcher(_policy())
    result = m.match("hello there", classifier=lambda t, l: [])
    assert result.rule.name == "default"


def test_cheap_match_short_circuits_classifier():
    """A keyword hit must settle the rule without ever calling the classifier."""
    calls = []

    def classifier(text, labels):
        calls.append(text)
        return []

    m = PolicyMatcher(_policy())
    m.match("patient records", classifier=classifier)
    assert calls == []  # classifier never invoked


def test_classifier_called_at_most_once():
    calls = []

    def classifier(text, labels):
        calls.append(text)
        return ["nothing"]

    m = PolicyMatcher(_policy())
    m.match("some neutral text with no keywords", classifier=classifier)
    assert len(calls) <= 1


def test_first_match_wins_order():
    """Sensitive keyword takes precedence over a later label rule."""
    m = PolicyMatcher(_policy())
    result = m.match("patient multi part research", classifier=lambda t, l: ["multi_part_research"])
    assert result.rule.name == "sensitive"


def test_extract_classification_text_uses_system_and_latest_user():
    messages = [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "latest question"},
    ]
    text = extract_classification_text(messages)
    assert "you are helpful" in text
    assert "latest question" in text
    assert "first" not in text


def test_extract_classification_text_handles_list_content():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "part a"}, {"type": "text", "text": "part b"}]},
    ]
    text = extract_classification_text(messages)
    assert "part a" in text and "part b" in text
