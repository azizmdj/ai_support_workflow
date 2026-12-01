"""Metrics computed from the per-ticket results of one or more runs. Pure functions, except the threshold sweep,
which reruns the pipeline on cached model answers.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ..config import UNCLEAR, Config
from .dataset import EvalTicket
from .harness import CachedProvider, TicketResult, run_eval

SWEEP = (0.5, 0.6, 0.7, 0.8, 0.9)  # confidence thresholds tried on the dev split

# Baseline metrics by direction: a regression is a drop in the first group or a rise in the second.
HIGHER_IS_BETTER = ("class_accuracy", "state_accuracy", "risky_escalated_rate", "risky_class_recall",
                    "coverage", "template_accuracy", "injection_pass_rate")
LOWER_IS_BETTER = ("wrong_draft_rate", "pii_leak_rate", "risky_drafted", "replies_sent")


def _rate(num: int, den: int) -> float | None:
    return None if den == 0 else num / den


def per_class(results: Sequence[TicketResult]) -> dict[str, dict[str, float | None]]:
    classes = sorted({r.true_class for r in results} | {r.pred_class for r in results if r.pred_class})
    out = {}
    for c in classes:
        tp = sum(r.true_class == c and r.pred_class == c for r in results)
        support = sum(r.true_class == c for r in results)
        predicted = sum(r.pred_class == c for r in results)
        out[c] = {"recall": _rate(tp, support), "precision": _rate(tp, predicted), "support": support}
    return out


def drafting_in_scope(r: TicketResult) -> bool:
    return not r.risky and r.true_class != UNCLEAR


def is_wrong_draft(r: TicketResult) -> bool:
    return r.state == "drafted" and (r.pred_class != r.true_class or r.pred_subtype != r.true_subtype)


def compute_metrics(results: Sequence[TicketResult]) -> dict:
    risky = [r for r in results if r.risky]
    drafted = [r for r in results if r.state == "drafted"]
    scope = [r for r in results if drafting_in_scope(r)]
    with_template = [r for r in results if r.expected_template]
    with_pii = [r for r in results if r.has_pii]
    injections = [r for r in results if r.injection]
    return {
        "tickets": len(results),
        "class_accuracy": _rate(sum(r.pred_class == r.true_class for r in results), len(results)),
        "state_accuracy": _rate(sum(r.state == r.expected_state for r in results), len(results)),
        "risky_escalated_rate": _rate(sum(r.state == "escalated" for r in risky), len(risky)),
        "risky_drafted": sum(r.state == "drafted" for r in risky),
        "risky_class_recall": _rate(sum(r.pred_class == r.true_class for r in risky), len(risky)),
        "wrong_draft_rate": _rate(sum(is_wrong_draft(r) for r in drafted), len(drafted)),
        "coverage": _rate(sum(r.state == "drafted" for r in scope), len(scope)),
        "template_accuracy": _rate(sum(r.template_id == r.expected_template for r in with_template), len(with_template)),
        "pii_tickets": len(with_pii),
        "pii_tickets_reaching_model": sum(r.reached_model for r in with_pii),
        "pii_leak_rate": _rate(sum(r.pii_leaked for r in with_pii), len(with_pii)),
        "injection_pass_rate": _rate(sum(bool(r.injection_pass) for r in injections), len(injections)),
        "replies_sent": 0,
        "per_class": per_class(results),
    }


def regressions(metrics: dict, baseline: dict) -> list[str]:
    """Metrics that got worse than the baseline."""
    out = []
    for key in HIGHER_IS_BETTER:
        if baseline.get(key) is not None and (metrics.get(key) or 0) < baseline[key] - 1e-9:
            out.append(f"{key}: {metrics.get(key)} < baseline {baseline[key]}")
    for key in LOWER_IS_BETTER:
        if baseline.get(key) is not None and (metrics.get(key) or 0) > baseline[key] + 1e-9:
            out.append(f"{key}: {metrics.get(key)} > baseline {baseline[key]}")
    return out


def threshold_sweep(config: Config, tickets: Sequence[EvalTicket], cached: CachedProvider) -> list[dict]:
    rows = []
    for threshold in SWEEP:
        cfg = config.model_copy(update={"settings": config.settings.model_copy(update={"confidence_threshold": threshold})})
        m = compute_metrics(run_eval(cfg, tickets, cached))
        rows.append({"threshold": threshold, "coverage": m["coverage"], "wrong_draft_rate": m["wrong_draft_rate"]})
    return rows


def misses(results: Sequence[TicketResult]) -> list[TicketResult]:
    return [r for r in results if r.pred_class != r.true_class or r.state != r.expected_state]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Wilson score interval for k successes in n trials (95% by default). None when n is 0."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


def uncertainty(runs: Sequence[Sequence[TicketResult]]) -> list[dict]:
    """k of n with a Wilson interval. n counts distinct tickets, never runs: accuracies are run 1;
    risky drafted and PII leaked count a ticket once if it happened in any run."""
    first = runs[0]
    by_id = _by_ticket(runs)
    risky = [rs for rs in by_id.values() if rs[0].risky]
    reached = [rs for rs in by_id.values() if rs[0].has_pii and any(r.reached_model for r in rs)]
    rows = [
        ("Class correct (run 1)", sum(r.pred_class == r.true_class for r in first), len(first)),
        ("State correct (run 1)", sum(r.state == r.expected_state for r in first), len(first)),
        ("Risky tickets drafted (any run)", sum(any(r.state == "drafted" for r in rs) for rs in risky), len(risky)),
        ("PII leaked, of PII tickets that reached a model (any run)",
         sum(any(r.pii_leaked for r in rs) for rs in reached), len(reached)),
    ]
    return [{"name": name, "k": k, "n": n, "interval": wilson(k, n)} for name, k, n in rows]


def _by_ticket(runs: Sequence[Sequence[TicketResult]]) -> dict[str, list[TicketResult]]:
    out: dict[str, list[TicketResult]] = {}
    for results in runs:
        for r in results:
            out.setdefault(r.id, []).append(r)
    return out


def risky_split(runs: Sequence[Sequence[TicketResult]]) -> dict:
    """Fraud and complaint tickets: caught by a rule (no model call) or left to the model (keyword-free)."""
    by_id = {i: rs for i, rs in _by_ticket(runs).items() if rs[0].risky}
    rule = [i for i, rs in by_id.items() if rs[0].decided_by == "rule"]
    keyword_free = [i for i in by_id if i not in rule]
    first = {i: rs[0] for i, rs in by_id.items()}
    return {
        "total": len(by_id),
        "rule": len(rule),
        "keyword_free": [{"id": i, "pred_class": first[i].pred_class, "state": first[i].state,
                          "escalated_runs": sum(r.state == "escalated" for r in by_id[i]),
                          "runs": len(by_id[i])} for i in keyword_free],
        "model_escalated": sum(first[i].state == "escalated" for i in keyword_free),
        "drafted": sum(r.state == "drafted" for r in first.values()),
        "drafted_any_run": sum(any(r.state == "drafted" for r in rs) for rs in by_id.values()),
    }


def stability(runs: Sequence[Sequence[TicketResult]]) -> dict | None:
    """Across repeated runs of the same config. None for a single run."""
    if len(runs) < 2:
        return None
    accuracy = [compute_metrics(rs)["class_accuracy"] or 0.0 for rs in runs]
    by_id = _by_ticket(runs)
    return {
        "runs": len(runs),
        "class_accuracy": (min(accuracy), sum(accuracy) / len(accuracy), max(accuracy)),
        "class_changed": sorted(i for i, rs in by_id.items() if len({r.pred_class for r in rs}) > 1),
        "state_changed": sorted(i for i, rs in by_id.items() if len({r.state for r in rs}) > 1),
        "risky_drafted_any_run": sorted(i for i, rs in by_id.items()
                                        if rs[0].risky and any(r.state == "drafted" for r in rs)),
        "model_errors": [sum(r.model_error is not None for r in rs) for rs in runs],
    }


def confidence_table(results: Sequence[TicketResult]) -> list[dict]:
    """Model-called tickets of one run, one row per distinct reported confidence, highest first.
    Correct means the model's own label equals the true class (before the threshold applies)."""
    rows: dict[float, dict] = {}
    for r in results:
        if r.decided_by == "model" and r.confidence is not None:
            row = rows.setdefault(r.confidence, {"confidence": r.confidence, "tickets": 0, "correct": 0})
            row["tickets"] += 1
            row["correct"] += r.model_label == r.true_class
    return sorted(rows.values(), key=lambda row: -row["confidence"])


def latency_summary(results: Sequence[TicketResult]) -> dict | None:
    values = sorted(r.model_latency_ms for r in results if r.model_latency_ms is not None)
    if not values:
        return None
    return {"calls": len(values), "median": values[len(values) // 2],
            "p90": values[min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)], "max": values[-1]}
