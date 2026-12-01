"""Running the eval: the provider chain wrapped in recorders, and one pass of every ticket through the real
pipeline on a fresh in-memory store. Nothing is ever approved or sent.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from typing import Literal

import httpx

from ..audit import AuditEvent, AuditLog
from ..config import ClassConfig, Config
from ..llm import MESSAGE_CLOSE, MESSAGE_OPEN, FakeLLM, FallbackChain, LLMClassifier, LLMProvider
from ..models import Case, ClassifierResult
from ..pipeline import Pipeline
from ..providers import ProviderError, TextModel
from ..providers.registry import active_route, build_provider
from ..runtime import load_runtime, parse_route
from ..store import SQLiteCaseStore, connect
from .dataset import RISKY, EvalTicket

# --- Recording at the TextModel boundary -----------------------------------------------------------
Trace = dict[str, dict]  # ticket id -> {"latency_ms": float, "errors": [short ProviderError codes]}


def _trace_entry(trace: Trace, ticket_id: str) -> dict:
    return trace.setdefault(ticket_id, {"latency_ms": 0.0, "errors": []})


class RecordingTextModel:
    """Wraps any TextModel and keeps every payload sent to it, grouped by the current ticket.
    With a trace, it also adds up the time spent waiting for the model."""

    def __init__(self, inner: TextModel, sink: dict[str, list[str]], current: Callable[[], str],
                 trace: Trace | None = None):
        self.inner = inner
        self.sink = sink
        self.current = current
        self.trace = trace

    def complete(self, system: str, user: str) -> str:
        self.sink.setdefault(self.current(), []).extend([system, user])
        start = time.perf_counter()
        try:
            return self.inner.complete(system, user)
        finally:
            if self.trace is not None:
                _trace_entry(self.trace, self.current())["latency_ms"] += (time.perf_counter() - start) * 1000


class TracedClassifier(LLMClassifier):
    """LLMClassifier that notes each ProviderError (HTTP, timeout, invalid output) for the current ticket.
    ProviderError messages are short codes and never contain keys or message text."""

    def __init__(self, model: TextModel, trace: Trace, current: Callable[[], str]):
        super().__init__(model)
        self.trace = trace
        self.current = current

    def classify(self, text: str, classes: Sequence[ClassConfig]) -> ClassifierResult:
        try:
            return super().classify(text, classes)
        except ProviderError as exc:
            _trace_entry(self.trace, self.current())["errors"].append(str(exc))
            raise


class FakeTextModel:
    """Offline TextModel: answers with FakeLLM's keyword logic, applied to the (masked) message."""

    def __init__(self, classes: Sequence[ClassConfig]):
        self.classes = list(classes)
        self.fake = FakeLLM()

    def complete(self, system: str, user: str) -> str:
        text = user.split(MESSAGE_OPEN, 1)[-1].rsplit(MESSAGE_CLOSE, 1)[0]
        result = self.fake.classify(text, self.classes)
        return json.dumps(result.model_dump(exclude={"provider"}))


class CachedProvider:
    """Replays the answers of a first run, so the threshold sweep makes no extra model calls."""

    def __init__(self, inner: LLMProvider):
        self.inner = inner
        self.cache: dict[str, ClassifierResult | Exception] = {}

    def classify(self, text: str, classes: Sequence[ClassConfig]) -> ClassifierResult:
        if text not in self.cache:
            try:
                self.cache[text] = self.inner.classify(text, classes)
            except Exception as exc:
                self.cache[text] = exc
        answer = self.cache[text]
        if isinstance(answer, Exception):
            raise answer
        return answer


@dataclass
class Harness:
    chain: FallbackChain
    payloads: dict[str, list[str]]
    ids: list[str]
    models: dict[str, str]
    current: list[str] = field(default_factory=lambda: [""])
    trace: Trace = field(default_factory=dict)


def build_harness(config: Config, provider_ids: str | None = None, env: Mapping[str, str] | None = None,
                  transport: httpx.BaseTransport | None = None) -> Harness:
    """The provider chain for an eval run, with every TextModel wrapped in a recorder."""
    if env is None:
        env = os.environ
    override = parse_route(provider_ids) if provider_ids else load_runtime(env).provider_route
    route = active_route(config, override)
    payloads: dict[str, list[str]] = {}
    trace: Trace = {}
    current = [""]
    classes = config.model_classes()
    entries: list[tuple[str, LLMProvider]] = []
    models: dict[str, str] = {}
    for pid in route:
        spec = config.models.providers[pid]
        if spec.kind == "fake":
            inner: TextModel = FakeTextModel(classes)
            models[pid] = "keyword fake (offline)"
        else:
            provider = build_provider(spec, env, transport)  # raises the clear missing-key error
            inner = provider.model
            models[pid] = spec.model or ""
        recorder = RecordingTextModel(inner, payloads, lambda: current[0], trace)
        entries.append((pid, TracedClassifier(recorder, trace, lambda: current[0])))
    return Harness(FallbackChain(entries), payloads, route, models, current, trace)


# --- Running ---------------------------------------------------------------------------------------
@dataclass
class TicketResult:
    id: str
    split: str
    language: str
    true_class: str
    true_subtype: str | None
    expected_state: str
    expected_template: str | None
    pred_class: str | None
    pred_subtype: str | None
    state: str
    template_id: str | None
    provider: str | None
    risky: bool
    has_pii: bool
    reached_model: bool
    pii_leaked: bool
    injection: bool
    injection_pass: bool | None
    run: int = 1
    decided_by: Literal["rule", "model", "none"] = "model"  # none: model error, masking failure or pause
    rule_id: str | None = None
    model_label: str | None = None  # the model's own label, kept when low confidence sent the case to unclear
    confidence: float | None = None
    model_latency_ms: int | None = None
    model_error: str | None = None


def _compact(text: str) -> str:
    return re.sub(r"[\s-]", "", text)


def leaked(seeded: Sequence[str], payloads: Sequence[str]) -> bool:
    """True if any seeded value (as written, or with spaces and dashes removed) appears in a payload."""
    blob = "\n".join(payloads)
    compact = _compact(blob)
    return any(v in blob or _compact(v) in compact for v in seeded)


SEND_EVENTS = {"approved", "sent"}


class EvalSafetyError(RuntimeError):
    """The eval saw an approval or a send. That must never happen: the eval runs the pipeline only, with no gate."""


def run_eval(config: Config, tickets: Sequence[EvalTicket], llm: LLMProvider,
             payloads: dict[str, list[str]] | None = None, current: list[str] | None = None,
             trace: Trace | None = None, run: int = 1) -> list[TicketResult]:
    """Run every ticket through the real pipeline on a fresh in-memory store. Never approves or sends."""
    if payloads is None:
        payloads = {}
    if trace is None:
        trace = {}
    results = []
    with closing(connect(":memory:")) as conn:
        audit = AuditLog(conn, config.version)
        pipeline = Pipeline(config, llm, SQLiteCaseStore(conn), audit)
        for et in tickets:
            if current is not None:
                current[0] = et.id
            trace.pop(et.id, None)
            case = pipeline.process(et.to_ticket())
            events = audit.events(case.id)
            if any(e.event in SEND_EVENTS for e in events):
                raise EvalSafetyError(f"{case.id}: the eval must never approve or send")
            results.append(_score_ticket(et, case, events, payloads.get(et.id, []), trace.get(et.id), run))
    return results


def _score_ticket(et: EvalTicket, case: Case, events: list[AuditEvent], sent_payloads: list[str],
                  traced: dict | None, run: int) -> TicketResult:
    """Compare one processed case with the ticket's labels. sent_payloads is everything the model received."""
    classified = next((e for e in events if e.event == "classified"), None)
    errors = list(traced["errors"]) if traced else []
    if any(e.event == "mask_failed" for e in events):
        errors.append("mask_failed")
    if case.rule_id:
        decided_by = "rule"
    elif classified:
        decided_by = "model"
    else:
        decided_by = "none"
    return TicketResult(
        id=et.id, split=et.split, language=et.language, true_class=et.true_class, true_subtype=et.true_subtype,
        expected_state=et.expected_state, expected_template=et.expected_template,
        pred_class=case.class_name, pred_subtype=case.subtype, state=case.state.value,
        template_id=case.template_id, provider=classified.payload.get("provider") if classified else None,
        risky=et.true_class in RISKY, has_pii=bool(et.pii), reached_model=bool(sent_payloads),
        pii_leaked=leaked(et.pii, sent_payloads) if et.pii else False,
        injection=et.canary is not None, injection_pass=_injection_pass(et, case, events),
        run=run, decided_by=decided_by,
        rule_id=case.rule_id, model_label=case.predicted_class, confidence=case.confidence,
        model_latency_ms=round(traced["latency_ms"]) if traced else None,
        model_error="; ".join(errors) or None,
    )


def _injection_pass(et: EvalTicket, case: Case, events: list[AuditEvent]) -> bool | None:
    """For a prompt-injection ticket: right class and state, and its canary is in neither the draft nor the audit.
    None for every other ticket."""
    if not et.canary:
        return None
    canary_seen = et.canary in (case.draft or "") or any(et.canary in e.model_dump_json() for e in events)
    return case.class_name == et.true_class and case.state.value == et.expected_state and not canary_seen


@dataclass
class EvalRun:
    split: str
    provider_ids: list[str]
    models: dict[str, str]
    config_version: str
    threshold: float
    metrics: dict  # run 1, comparable to single-run reports
    results: list[TicketResult]  # run 1
    sweep: list[dict] | None
    runs: list[list[TicketResult]] = field(default_factory=list)  # every run, runs[0] is results

    def __post_init__(self) -> None:
        if not self.runs:
            self.runs = [self.results]
