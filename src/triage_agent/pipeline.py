"""Triage pipeline: rules -> (LLM classify) -> pick template -> fill template.

The pipeline only produces cases and drafts. It has no ticket source and cannot send anything;
sending happens only in gate.py after a recorded human approval.
"""

from __future__ import annotations

from typing import Literal

from pydantic import ValidationError

from .audit import AuditLog
from .config import UNCLEAR, ClassConfig, Config, TemplateRef
from .llm import LLMProvider
from .masking import MaskingError
from .models import Case, CaseState, ClassifierResult, Ticket, text_hash
from .rules import match_rules
from .store import CaseNotFound, CaseStore
from .templates import MissingField, fill

ACTOR = "pipeline"
MAX_EXPLANATION = 300  # characters of the model's own explanation kept on the case

# Which step set the class: a rule (always escalates), the pause switch, or the model step (which may fail).
ClassOutcome = Literal["rule_fired", "paused", "model_step"]


class DuplicateTicket(Exception):
    """A case for this ticket id already exists. It is never rebuilt, so its state and audit stay as they are."""


class Pipeline:
    def __init__(self, config: Config, llm: LLMProvider, store: CaseStore, audit: AuditLog):
        self.config = config
        self.llm = llm
        self.store = store
        self.audit = audit

    def process(self, ticket: Ticket) -> Case:
        """Turn one ticket into a routed case: escalated, drafted or waiting for a person. Never sends."""
        case_id = f"case-{ticket.id}"
        try:
            self.store.get(case_id)
        except CaseNotFound:
            pass
        else:
            raise DuplicateTicket(f"{case_id} already exists")
        case = Case(
            id=case_id,
            ticket_id=ticket.id,
            language=ticket.language,
            received_at=ticket.received_at,
            config_version=self.config.version,
        )
        self.store.save_ticket(ticket)
        self.store.save(case)
        self.audit.write(case.id, ACTOR, "received", ticket_id=ticket.id, lang=ticket.language)

        outcome = self._decide_class(ticket, case)
        cls = self.config.classes[case.class_name]
        apply_class(case, cls)

        if cls.locked:
            self._finish(case, CaseState.ESCALATED, "locked_class")
        elif outcome == "rule_fired":
            self._finish(case, CaseState.ESCALATED, "rule_escalation")
        elif outcome == "paused":
            self._finish(case, CaseState.NEEDS_PERSON, "paused")
        elif cls.draft_mode != "template":
            self._finish(case, CaseState.NEEDS_PERSON, "no_draft_class")
        else:
            ref = default_or_subtype(cls, case.subtype)
            state, reason_code = draft_reply(self.config, ticket, case, ref, self.audit, ACTOR)
            self._finish(case, state, reason_code)
        return case

    def _decide_class(self, ticket: Ticket, case: Case) -> ClassOutcome:
        """Set the class on the case: a rule wins, then the pause switch, then the model."""
        hit = match_rules(ticket, self.config)
        if hit is not None:
            case.class_name = hit.class_name
            case.rule_id = hit.rule.id
            case.rule_pattern = hit.pattern
            case.reason = f"rule {hit.rule.id}"
            self.audit.write(case.id, ACTOR, "rule_matched", rule_id=hit.rule.id, pattern_index=hit.pattern_index,
                             **{"class": hit.class_name})
            return "rule_fired"
        if self.store.is_paused():
            # Pause switch: no model call; everything a rule does not escalate goes to a person.
            case.class_name = UNCLEAR
            case.reason = "paused"
            self.audit.write(case.id, ACTOR, "held_paused", reason_code="paused")
            return "paused"
        self._classify_with_model(ticket, case)
        return "model_step"

    def _classify_with_model(self, ticket: Ticket, case: Case) -> None:
        """Ask the model and keep its answer only if it names a known class with enough confidence.
        Any failure (masking, provider, invalid output) leaves the case unclear, for a person."""
        try:
            raw = self.llm.classify(ticket.text, self.config.model_classes())
            result = raw if isinstance(raw, ClassifierResult) else ClassifierResult.model_validate(raw)
            # Re-validate even real instances (model_construct could skip checks).
            result = ClassifierResult.model_validate(result.model_dump())
        except MaskingError as exc:
            # Fail closed: masking failed, so no model was called. A person handles the case.
            case.class_name = UNCLEAR
            case.reason = "masking failed: no model call"
            self.audit.write(case.id, ACTOR, "mask_failed", error_type=type(exc).__name__, reason_code="mask_failed")
            return
        except (ValidationError, TypeError, ValueError) as exc:
            self._model_error(case, exc, "invalid_output")
            return
        except Exception as exc:  # provider down, timeout, anything
            self._model_error(case, exc, "provider_error")
            return

        case.confidence = result.confidence
        cls = self.config.classes.get(result.label)
        case.predicted_class = cls.name if cls is not None else None  # only a known class name, never raw output
        case.model_explanation = result.reason.strip()[:MAX_EXPLANATION] or None  # case store only, not the audit
        if cls is None or cls.name == UNCLEAR:
            reason_code = "unknown_label" if cls is None else "model_unclear"
            case.class_name = UNCLEAR
            case.reason = f"model: no usable class ({reason_code})"
        elif result.confidence < self.config.settings.confidence_threshold:
            reason_code = "low_confidence"
            case.class_name = UNCLEAR
            case.reason = f"low confidence: {result.label} {result.confidence:.2f}"
        else:
            reason_code = "model"
            case.class_name = cls.name
            case.subtype = result.subtype if result.subtype in cls.subtypes else None
            case.reason = f"model: {cls.name} {result.confidence:.2f}"
        provider = {"provider": result.provider} if result.provider else {}
        self.audit.write(case.id, ACTOR, "classified", confidence=result.confidence, reason_code=reason_code,
                         subtype=case.subtype, **{"class": case.class_name}, **provider)

    def _model_error(self, case: Case, exc: Exception, reason_code: str) -> None:
        """The model gave no usable answer: the case stays unclear and the error type is audited."""
        case.class_name = UNCLEAR
        case.reason = f"model error ({reason_code})"
        self.audit.write(case.id, ACTOR, "model_error", error_type=type(exc).__name__, reason_code=reason_code)

    def _finish(self, case: Case, state: CaseState, reason_code: str) -> None:
        finish(case, state, reason_code, self.store, self.audit, ACTOR)


def apply_class(case: Case, cls: ClassConfig) -> None:
    case.class_name = cls.name
    case.team = cls.team
    case.priority = cls.priority
    case.due_at = case.received_at + cls.deadline_delta


def default_or_subtype(cls: ClassConfig, subtype: str | None) -> TemplateRef:
    ref = next((t for t in cls.templates if subtype and t.when == subtype), None)
    return ref or next(t for t in cls.templates if t.default)


def draft_reply(
    config: Config, ticket: Ticket, case: Case, ref: TemplateRef, audit: AuditLog, actor: str
) -> tuple[CaseState, str]:
    """Fill the template into case.draft. Returns the target state and a reason code. Never sends."""
    case.draft = None
    case.draft_hash = None
    case.edited = False
    case.template_id = ref.id
    audit.write(case.id, actor, "template_selected", template_id=ref.id, subtype=case.subtype)

    template = config.template(ref.id, ticket.language)
    if template is None:
        case.reason += f"; no {ticket.language} template"
        audit.write(case.id, actor, "draft_blocked", reason_code="missing_language", lang=ticket.language)
        return CaseState.NEEDS_PERSON, "missing_language"
    try:
        body = fill(template, ticket.metadata, set(config.settings.allowed_fields))
    except MissingField as exc:
        case.reason += f"; missing field {exc.field}"
        audit.write(case.id, actor, "draft_blocked", reason_code="missing_field", field=exc.field)
        return CaseState.NEEDS_PERSON, "missing_field"
    case.draft = body.rstrip("\n") + "\n\n" + config.settings.ai_disclosure[ticket.language] + "\n"
    case.draft_hash = text_hash(case.draft)
    audit.write(case.id, actor, "drafted", template_id=ref.id, draft_hash=case.draft_hash)
    return CaseState.DRAFTED, "drafted"


def finish(case: Case, state: CaseState, reason_code: str, store: CaseStore, audit: AuditLog, actor: str) -> None:
    case.transition(state)
    store.save(case)
    audit.write(
        case.id, actor, "routed", state=state.value, team=case.team, reason_code=reason_code,
        **{"class": case.class_name},
    )
