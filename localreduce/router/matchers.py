"""Rule matching (spec §3.2).

Matchers are evaluated cheapest-first *within* a rule: a keyword or regex hit
settles the rule with no model call, and the classifier (one local-model call)
is consulted only when a rule actually references labels and nothing cheaper
matched. Rules themselves are evaluated in policy order; first match wins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..policy.schema import Match, Rule, RoutingPolicy


@dataclass
class MatchResult:
    rule: Rule
    # Labels produced by the classifier, if it was called (for logging/debug).
    labels: list[str] | None = None


class _CompiledRule:
    def __init__(self, rule: Rule) -> None:
        self.rule = rule
        self.keywords = [k.lower() for k in rule.match.keywords_any]
        self.regexes = [re.compile(p) for p in rule.match.regex_any]
        self.labels = set(rule.match.classifier_labels_any)

    def is_catch_all(self) -> bool:
        m = self.rule.match
        return not (m.keywords_any or m.regex_any or m.classifier_labels_any)

    def cheap_match(self, text: str) -> bool:
        """Keyword/regex only — no model call."""
        lowered = text.lower()
        if any(k in lowered for k in self.keywords):
            return True
        if any(r.search(text) for r in self.regexes):
            return True
        return False

    def needs_classifier(self) -> bool:
        return bool(self.labels)

    def label_match(self, labels: set[str]) -> bool:
        return bool(self.labels & labels)


class PolicyMatcher:
    """Compiles a policy's rules once and evaluates requests against them.

    The classifier is a caller-supplied callable so the router can inject the
    local-tier client (and tests can inject a stub). It is invoked at most once
    per request, lazily, and only if a label-bearing rule is reached.
    """

    def __init__(self, policy: RoutingPolicy) -> None:
        self.policy = policy
        self.compiled = [_CompiledRule(r) for r in policy.rules]

    def classify_needed(self) -> bool:
        return any(c.needs_classifier() for c in self.compiled)

    def match(self, text: str, classifier=None) -> MatchResult:
        """Return the first matching rule.

        ``classifier`` is ``Callable[[str, list[str]], list[str]]`` mapping the
        request text + allowed-label list to the labels the local model chose.
        It is called lazily and memoized for this request.
        """
        allowed_labels = self.policy.labels_in_use()
        cached_labels: list[str] | None = None

        def get_labels() -> list[str]:
            nonlocal cached_labels
            if cached_labels is None:
                if classifier is None:
                    cached_labels = []
                else:
                    cached_labels = list(classifier(text, allowed_labels))
            return cached_labels

        for c in self.compiled:
            if c.is_catch_all():
                return MatchResult(rule=c.rule, labels=cached_labels)
            if c.cheap_match(text):
                return MatchResult(rule=c.rule, labels=cached_labels)
            if c.needs_classifier():
                labels = set(get_labels())
                if c.label_match(labels):
                    return MatchResult(rule=c.rule, labels=cached_labels)

        # Schema guarantees a catch-all, but be defensive.
        return MatchResult(rule=self.policy.rules[-1], labels=cached_labels)


def extract_classification_text(messages: list[dict]) -> str:
    """Latest user message plus any system prompt — the text rules classify
    against (spec §3.1 step 1)."""
    system_parts = [
        _content_to_text(m.get("content"))
        for m in messages
        if m.get("role") == "system"
    ]
    user_parts = [m for m in messages if m.get("role") == "user"]
    latest_user = _content_to_text(user_parts[-1].get("content")) if user_parts else ""
    system = "\n".join(p for p in system_parts if p)
    return (system + "\n" + latest_user).strip() if system else latest_user.strip()


def _content_to_text(content) -> str:
    """OpenAI content may be a string or a list of parts."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text", ""))
            elif isinstance(part, str):
                parts.append(part)
        return " ".join(parts)
    return str(content)
