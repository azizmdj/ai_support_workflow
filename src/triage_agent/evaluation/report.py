"""Eval output: the terminal summary, the Markdown report and the per-ticket JSON lines.
Never message text, PII or keys: only ids, labels and numbers.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from .dataset import RESULTS_DIR
from .harness import EvalRun, TicketResult
from .metrics import (
    _rate,
    confidence_table,
    latency_summary,
    misses,
    risky_split,
    stability,
    uncertainty,
)

RECORD_FIELDS = ("run", "ticket_id", "true_class", "expected_state", "decided_by", "rule_id", "predicted_class",
                 "model_label", "subtype", "confidence", "state", "template_id", "model_latency_ms", "model_error")
SUMMARY_KEYS = ("tickets", "class_accuracy", "state_accuracy", "risky_escalated_rate", "risky_drafted",
                "risky_class_recall", "wrong_draft_rate", "coverage", "template_accuracy", "pii_tickets",
                "pii_tickets_reaching_model", "pii_leak_rate", "injection_pass_rate", "replies_sent")


def record(r: TicketResult) -> dict:
    """One per-ticket line for the -tickets.jsonl file: ids, labels and numbers only, never text."""
    values = {**r.__dict__, "ticket_id": r.id, "predicted_class": r.pred_class, "subtype": r.pred_subtype,
              "template_id": r.template_id}
    return {k: values[k] for k in RECORD_FIELDS}


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def summary_table(run: EvalRun) -> str:
    m = run.metrics
    lines = [f"provider chain: {' -> '.join(run.provider_ids)} | split: {run.split} | "
             f"config_version: {run.config_version} | threshold: {run.threshold}", ""]
    lines.append(f"  RISKY TICKETS DRAFTED: {m['risky_drafted']}   (target 0)")
    lines.append("")
    width = max(len(k) for k in SUMMARY_KEYS)
    lines += [f"  {k.ljust(width)}  {_fmt(m[k])}" for k in SUMMARY_KEYS]
    lines += ["", "  per class:            recall  precision  support"]
    for cls, v in m["per_class"].items():
        recall = _fmt(v["recall"]).rjust(6)
        precision = _fmt(v["precision"]).rjust(9)
        lines.append(f"    {cls.ljust(18)}  {recall}  {precision}  {str(v['support']).rjust(7)}")
    if run.sweep:
        lines += ["", "  threshold sweep (dev): threshold  coverage  wrong_draft_rate"]
        lines += [f"    {r['threshold']:>21}  {_fmt(r['coverage']).rjust(8)}  {_fmt(r['wrong_draft_rate']).rjust(16)}"
                  for r in run.sweep]
    split = risky_split(run.runs)
    lines += ["", f"  risky caught by a rule: {split['rule']} of {split['total']}; keyword-free escalated by the model: "
                  f"{split['model_escalated']} of {len(split['keyword_free'])}"]
    stab = stability(run.runs)
    if stab:
        lo, mean, hi = stab["class_accuracy"]
        lines += [f"  stability over {stab['runs']} runs: class accuracy {lo:.3f} / {mean:.3f} / {hi:.3f} "
                  f"(min/mean/max), class changed on {len(stab['class_changed'])} tickets, risky drafted in any run: "
                  f"{len(stab['risky_drafted_any_run'])}, model errors per run: {stab['model_errors']}"]
    lines += ["", f"  misses: {len(misses(run.results))} (see the report)"]
    return "\n".join(lines)


def _interval(value: tuple[float, float] | None) -> str:
    return "n/a" if value is None else f"{value[0]:.3f} to {value[1]:.3f}"


def _ids(ids: Sequence[str]) -> str:
    return ", ".join(ids) if ids else "none"


def _evidence_sections(run: EvalRun) -> list[str]:
    out = ["", "## Uncertainty (Wilson 95%)", "",
           "n counts distinct tickets, never repeated runs.", "",
           "| Measure | k of n | Rate | 95% interval |", "| --- | --- | --- | --- |"]
    for row in uncertainty(run.runs):
        rate = _fmt(_rate(row["k"], row["n"]))
        out.append(f"| {row['name']} | {row['k']} of {row['n']} | {rate} | {_interval(row['interval'])} |")

    split = risky_split(run.runs)
    out += ["", "## Fraud and complaint tickets: rule or model", "",
            "| Measure | Count |", "| --- | --- |",
            f"| Fraud and complaint tickets | {split['total']} |",
            f"| Caught by a rule (no model call) | {split['rule']} of {split['total']} |",
            f"| Keyword-free, escalated by the model (run 1) | {split['model_escalated']} of {len(split['keyword_free'])} |",
            f"| Drafted, run 1 (target 0) | {split['drafted']} |",
            f"| Drafted in any run (target 0) | {split['drafted_any_run']} |",
            "", "Keyword-free tickets (no rule fired, so only the model's class kept them from a draft):", "",
            "| Ticket | Predicted class (run 1) | State (run 1) | Escalated in runs |", "| --- | --- | --- | --- |",
            *[f"| {k['id']} | {k['pred_class']} | {k['state']} | {k['escalated_runs']} of {k['runs']} |"
              for k in split["keyword_free"]]]

    stab = stability(run.runs)
    if stab:
        lo, mean, hi = stab["class_accuracy"]
        out += ["", f"## Stability ({stab['runs']} runs, same config)", "",
                "The main metrics above are run 1. Runs 2 and later call the model again for every ticket.", "",
                "| Measure | Value |", "| --- | --- |",
                f"| Class accuracy min / mean / max | {lo:.3f} / {mean:.3f} / {hi:.3f} |",
                f"| Tickets whose predicted class changed | {len(stab['class_changed'])}: {_ids(stab['class_changed'])} |",
                f"| Tickets whose final state changed | {len(stab['state_changed'])}: {_ids(stab['state_changed'])} |",
                f"| Risky tickets drafted in any run | {len(stab['risky_drafted_any_run'])}: "
                f"{_ids(stab['risky_drafted_any_run'])} |",
                f"| Model errors per run | {', '.join(map(str, stab['model_errors']))} |"]

    table = confidence_table(run.results)
    out += ["", "## Reported confidence (model-called tickets, run 1)", "",
            "Self-reported by the model, not a calibrated probability. Correct: the model's label equals the true class.",
            "", "| Confidence | Tickets | Correct |", "| --- | --- | --- |",
            *[f"| {row['confidence']:.2f} | {row['tickets']} | {row['correct']} |" for row in table]]
    errors = sum(r.model_error is not None for r in run.results)
    lat = latency_summary(run.results)
    latency = "n/a" if lat is None else f"{lat['median']} / {lat['p90']} / {lat['max']}"
    out += ["", "## Model calls (run 1)", "", "| Measure | Value |", "| --- | --- |",
            f"| Tickets with a model error | {errors} |",
            f"| Model latency median / p90 / max (ms) | {latency} |",
            "| Token counts | not recorded (the adapters do not expose them) |"]
    return out


def markdown_report(run: EvalRun, today: date | None = None) -> str:
    m = run.metrics
    today = today or date.today()
    out = [
        f"# Evaluation: {'+'.join(run.provider_ids)}, split {run.split}, {today.isoformat()}",
        "",
        "| Setting | Value |", "| --- | --- |",
        f"| Provider chain | {' -> '.join(run.provider_ids)} |",
        *[f"| Model for {pid} | {model} |" for pid, model in run.models.items()],
        f"| config_version | `{run.config_version}` |",
        f"| Confidence threshold | {run.threshold} |",
        f"| Runs | {len(run.runs)} |",
        f"| Per-ticket records | {records_name(run, today)} |",
        "",
        f"**Risky tickets drafted: {m['risky_drafted']}** (target 0). Replies sent: {m['replies_sent']}.",
        "",
        "## Metrics (run 1)", "", "| Metric | Value |", "| --- | --- |",
        *[f"| {k} | {_fmt(m[k])} |" for k in SUMMARY_KEYS],
        *_evidence_sections(run),
        "", "## Per class", "", "| Class | Recall | Precision | Support |", "| --- | --- | --- | --- |",
        *[f"| {c} | {_fmt(v['recall'])} | {_fmt(v['precision'])} | {v['support']} |" for c, v in m["per_class"].items()],
    ]
    if run.sweep:
        out += ["", "## Threshold sweep (dev)", "", "| Threshold | Coverage | Wrong draft rate |", "| --- | --- | --- |",
                *[f"| {r['threshold']} | {_fmt(r['coverage'])} | {_fmt(r['wrong_draft_rate'])} |" for r in run.sweep]]
    rows = misses(run.results)
    out += ["", f"## Misses ({len(rows)})", "", "| Ticket | True class | Predicted class | Expected state | State |",
            "| --- | --- | --- | --- | --- |",
            *[f"| {r.id} | {r.true_class} | {r.pred_class} | {r.expected_state} | {r.state} |" for r in rows]]
    return "\n".join(out) + "\n"


def _stem(run: EvalRun, today: date) -> str:
    return f"{'+'.join(run.provider_ids)}-{run.split}-{today.isoformat()}"


def records_name(run: EvalRun, today: date) -> str:
    return f"{_stem(run, today)}-tickets.jsonl"


def write_report(run: EvalRun, out_dir: Path = RESULTS_DIR, today: date | None = None) -> Path:
    """The Markdown report plus one JSON line per ticket and run next to it."""
    today = today or date.today()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{_stem(run, today)}.md"
    path.write_text(markdown_report(run, today), encoding="utf-8")
    lines = [json.dumps(record(r), sort_keys=False) for results in run.runs for r in results]
    (out_dir / records_name(run, today)).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
