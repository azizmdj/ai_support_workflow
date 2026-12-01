"""Evaluation suite: runs the synthetic ticket set through the real pipeline and measures accuracy,
safety and privacy. Offline by default (fake provider behind the real LLMClassifier, so masking
really runs); the same code measures a live provider chain. Nothing is ever approved or sent.

dataset.py loads the set, harness.py runs it, metrics.py scores it, report.py writes it up and
corrections.py exports reviewer corrections. The names below are re-exported so that
`from triage_agent import evaluation` keeps working as one module.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import httpx

from ..config import Config
from .corrections import CANDIDATES_PATH, export_corrections
from .dataset import (
    BASELINE_PATH,
    EVAL_DIR,
    RECEIVED_AT,
    RESULTS_DIR,
    RISKY,
    TICKETS_PATH,
    EvalTicket,
    load_eval_tickets,
)
from .harness import (
    CachedProvider,
    EvalRun,
    FakeTextModel,
    Harness,
    RecordingTextModel,
    TicketResult,
    Trace,
    TracedClassifier,
    build_harness,
    leaked,
    run_eval,
)
from .metrics import (
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    SWEEP,
    compute_metrics,
    confidence_table,
    drafting_in_scope,
    is_wrong_draft,
    latency_summary,
    misses,
    per_class,
    regressions,
    risky_split,
    stability,
    threshold_sweep,
    uncertainty,
    wilson,
)
from .report import RECORD_FIELDS, SUMMARY_KEYS, markdown_report, record, records_name, summary_table, write_report

__all__ = [
    "BASELINE_PATH", "CANDIDATES_PATH", "EVAL_DIR", "HIGHER_IS_BETTER", "LOWER_IS_BETTER", "RECEIVED_AT",
    "RECORD_FIELDS", "RESULTS_DIR", "RISKY", "SUMMARY_KEYS", "SWEEP", "TICKETS_PATH",
    "CachedProvider", "EvalRun", "EvalTicket", "FakeTextModel", "Harness", "RecordingTextModel", "TicketResult",
    "Trace", "TracedClassifier",
    "baseline_metrics", "build_harness", "compute_metrics", "confidence_table", "drafting_in_scope", "evaluate",
    "export_corrections", "is_wrong_draft", "latency_summary", "leaked", "load_eval_tickets", "markdown_report",
    "misses", "per_class", "record", "records_name", "regressions", "risky_split", "run_eval", "stability",
    "summary_table", "threshold_sweep", "uncertainty", "wilson", "write_baseline", "write_report",
]


def evaluate(config: Config, split: str = "dev", provider_ids: str | None = None,
             env: Mapping[str, str] | None = None, tickets_path: Path = TICKETS_PATH,
             transport: httpx.BaseTransport | None = None, repeat: int = 1) -> EvalRun:
    """Run 1 gives the main metrics and feeds the threshold sweep from a cache; runs 2..repeat call the
    model again for every ticket and only feed the stability block."""
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    tickets = load_eval_tickets(tickets_path, split)
    harness = build_harness(config, provider_ids, env, transport)
    cached = CachedProvider(harness.chain)
    results = run_eval(config, tickets, cached, harness.payloads, harness.current, harness.trace, run=1)
    runs = [results]
    sweep = threshold_sweep(config, tickets, cached) if split == "dev" else None
    for n in range(2, repeat + 1):
        runs.append(run_eval(config, tickets, harness.chain, harness.payloads, harness.current, harness.trace, run=n))
    return EvalRun(split, harness.ids, harness.models, config.version, config.settings.confidence_threshold,
                   compute_metrics(results), results, sweep, runs)


def baseline_metrics(metrics: dict) -> dict:
    return {k: metrics[k] for k in HIGHER_IS_BETTER + LOWER_IS_BETTER}


def write_baseline(config: Config, path: Path = BASELINE_PATH) -> dict:
    """Baseline from the offline fake run, for both splits."""
    data = {split: baseline_metrics(evaluate(config, split, provider_ids="fake", env={}).metrics)
            for split in ("dev", "test")}
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data
