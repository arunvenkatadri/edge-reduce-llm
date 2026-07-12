"""``localreduce report`` (spec §5) and the log summary that seeds ``tune``.

Reads the decision log and prints route mix, escalation rate by rule, latency
percentiles per route, estimated cloud spend, and — the headline — estimated
spend if 100% of traffic had gone to cloud.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict

from ..log.store import DecisionLog


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def compute_stats(rows: list[sqlite3.Row]) -> dict:
    total = len(rows)
    by_route: dict[str, int] = defaultdict(int)
    latencies: dict[str, list[float]] = defaultdict(list)
    escalations_by_rule: dict[str, list[int]] = defaultdict(list)
    cloud_spend = 0.0
    cloud_tokens_total = 0
    est_all_cloud = 0.0

    for r in rows:
        route = r["route_decision"] or "unknown"
        by_route[route] += 1
        total_latency = (r["latency_local_ms"] or 0) + (r["latency_cloud_ms"] or 0)
        if total_latency:
            latencies[route].append(total_latency)
        escalations_by_rule[r["rule_name"] or "unknown"].append(1 if r["escalated"] else 0)
        cloud_spend += r["cloud_cost_estimate_usd"] or 0.0
        cloud_tokens_total += r["tokens_cloud"] or 0
        # "if all cloud": price every request's total tokens at cloud rates.
        est_all_cloud += _estimate_if_cloud(r)

    route_pct = {k: (v / total * 100 if total else 0) for k, v in by_route.items()}
    latency_pcts = {
        route: {
            "p50": _percentile(vals, 0.50),
            "p95": _percentile(vals, 0.95),
            "n": len(vals),
        }
        for route, vals in latencies.items()
    }
    esc_rate = {
        rule: (sum(v) / len(v) * 100 if v else 0)
        for rule, v in escalations_by_rule.items()
    }

    return {
        "total": total,
        "by_route": dict(by_route),
        "route_pct": route_pct,
        "latency": latency_pcts,
        "escalation_rate_by_rule": esc_rate,
        "cloud_spend_usd": cloud_spend,
        "estimated_all_cloud_usd": est_all_cloud,
        "estimated_savings_usd": est_all_cloud - cloud_spend,
    }


def _estimate_if_cloud(row: sqlite3.Row) -> float:
    """Very rough: if a request that ran local had instead run on cloud, price
    its token count at cloud rates. Local tokens are a reasonable proxy for the
    prompt/answer size that cloud would have processed."""
    from ..router.tiers import estimate_cloud_cost

    if row["cloud_cost_estimate_usd"]:
        return row["cloud_cost_estimate_usd"]
    tokens = row["tokens_local"] or 0
    # Split assumed 50/50 input/output for the estimate.
    return estimate_cloud_cost(tokens // 2, tokens - tokens // 2)


def render_report(stats: dict) -> str:
    lines: list[str] = []
    lines.append("=== local-reduce report ===")
    lines.append(f"total requests: {stats['total']}")
    lines.append("")
    lines.append("route mix:")
    for route, pct in sorted(stats["route_pct"].items(), key=lambda x: -x[1]):
        n = stats["by_route"][route]
        lines.append(f"  {route:<18} {n:>6}  ({pct:5.1f}%)")
    lines.append("")
    lines.append("latency per route (ms):")
    for route, p in stats["latency"].items():
        p50 = f"{p['p50']:.0f}" if p["p50"] is not None else "-"
        p95 = f"{p['p95']:.0f}" if p["p95"] is not None else "-"
        lines.append(f"  {route:<18} p50={p50:>7}  p95={p95:>7}  (n={p['n']})")
    lines.append("")
    lines.append("escalation rate by rule:")
    for rule, rate in sorted(stats["escalation_rate_by_rule"].items()):
        lines.append(f"  {rule:<24} {rate:5.1f}%")
    lines.append("")
    lines.append(f"estimated cloud spend:        ${stats['cloud_spend_usd']:.4f}")
    lines.append(f"estimated spend if all cloud: ${stats['estimated_all_cloud_usd']:.4f}")
    lines.append(f"estimated savings:            ${stats['estimated_savings_usd']:.4f}")
    return "\n".join(lines)


def summarize_log_for_tune(log: DecisionLog, since_ts: float = 0.0) -> str:
    """Compact log summary seeded into the ``tune`` session (spec §2): route
    percentages, escalation rate by rule, workflow subagent failure rates,
    per-rule latency."""
    rows = log.since(since_ts) if since_ts else log.all_decisions()
    if not rows:
        return "(no decision log yet)"
    stats = compute_stats(rows)
    lines = [f"total requests since last compile: {stats['total']}"]
    lines.append("route mix: " + ", ".join(
        f"{r} {p:.0f}%" for r, p in stats["route_pct"].items()
    ))
    lines.append("escalation rate by rule: " + ", ".join(
        f"{rule} {rate:.0f}%" for rule, rate in stats["escalation_rate_by_rule"].items()
    ))
    # Workflow subagent failure rates.
    wf_rows = [r for r in rows if r["route_decision"] in ("workflow", "workflow-fallback")]
    if wf_rows:
        total_sub = sum(r["subagent_count"] or 0 for r in wf_rows)
        total_fail = sum(r["subagent_failures"] or 0 for r in wf_rows)
        rate = (total_fail / total_sub * 100) if total_sub else 0
        lines.append(f"workflow subagent failure rate: {rate:.0f}% ({total_fail}/{total_sub})")
    lines.append("per-rule latency p50 (ms): " + ", ".join(
        f"{route} {p['p50']:.0f}" for route, p in stats["latency"].items() if p["p50"]
    ))
    return "\n".join(lines)
