"""The six-step trail shown on each decision card, derived only from the case, its audit rows and the
loaded config. Nothing here is stored; the audit log never holds message text."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from ..audit import AuditEvent
from ..config import UNCLEAR
from ..models import Case, CaseState

DONE, SKIPPED, YOUR_TURN, PENDING = "Done", "Skipped", "Your turn", "Pending"

# (name, anchor on /system, actor, one-line description)
STEPS = [
    ("Message received", "received", "Customer", "A customer writes to the bank."),
    ("Rules", "rules", "Code", "Keyword rules catch fraud and complaints first."),
    ("Classify", "classify", "AI", "The model labels what the rules did not catch."),
    ("Template", "template", "Code", "An approved template is filled from ticket data."),
    ("Review", "review", "Reviewer", "A person approves, edits, escalates or takes the case."),
    ("Reply", "reply", "Code", "The approved reply is sent, with an AI-assistance note."),
]

_NO_DRAFT = {
    "locked_class": "locked class",
    "rule_escalation": "rule escalation",
    "paused": "paused",
    "no_draft_class": "class has no template",
}

BOX_TEXT_CHARS = 160  # the box shows the start of the masked text; the full text is under "How this was decided"

# The AI box's one-line summary, by the classified row's reason code.
_AI_SUMMARY = {
    "model": "The AI picked a class with enough confidence.",
    "low_confidence": "The AI was not sure enough, so a person decides.",
    "model_unclear": "The AI could not tell which class this is, so a person decides.",
    "unknown_label": "The AI answered with a class that does not exist, so a person decides.",
}


@dataclass(frozen=True)
class Step:
    number: int
    name: str
    anchor: str
    actor: str
    result: str
    status: str
    inputs: str = ""
    config: str = ""


@dataclass(frozen=True)
class Context:
    """Read-only facts from the loaded config, used for the input and config columns."""

    threshold: float | None = None
    rule_count: int | None = None
    providers: dict[str, str] = field(default_factory=dict)  # provider id -> "model x, temperature y"
    chain: str = ""
    masked: str | None = None  # computed on the fly from the stored ticket, never stored
    reviewer: str = ""
    provider_labels: dict[str, str] = field(default_factory=dict)  # provider id -> plain name for the AI box


def _step(number: int, result: str, status: str, inputs: str = "", config: str = "") -> Step:
    name, anchor, actor, _description = STEPS[number - 1]
    return Step(number, name, anchor, actor, result, status, inputs, config)


def _first(rows: list[AuditEvent], event: str) -> AuditEvent | None:
    """The earliest audit row of this kind, if any."""
    return next((row for row in rows if row.event == event), None)


def _last(rows: list[AuditEvent], event: str) -> AuditEvent | None:
    """The latest audit row of this kind, if any."""
    return next((row for row in reversed(rows) if row.event == event), None)


def _threshold_text(ctx: Context) -> str:
    return f"threshold {ctx.threshold}" if ctx.threshold is not None else "threshold from settings.yaml"


def _rules_config(ctx: Context) -> str:
    return f"rules.yaml ({ctx.rule_count} rules)" if ctx.rule_count is not None else "rules.yaml"


def journey(case: Case, rows: list[AuditEvent], ctx: Context | None = None) -> list[Step]:
    """The six steps of one case: what each step saw, what it decided and which config controlled it."""
    if ctx is None:
        ctx = Context()
    received = case.received_at.strftime("%Y-%m-%d %H:%M UTC")
    received_step = _step(1, f"received {received}", DONE, inputs="customer message from the ticket system",
                          config=f"ticket {case.ticket_id}, language {case.language}")
    return [
        received_step,
        _rules_step(case, rows, ctx),
        _classify_step(rows, ctx),
        _template_step(case, rows, ctx),
        *_review_steps(case, rows, ctx),
    ]


def _rules_step(case: Case, rows: list[AuditEvent], ctx: Context) -> Step:
    """Step 2: which rule fired, or that triage was paused, or that no rule matched."""
    rules_input = "the message text (case and accents ignored)"
    rules_cfg = _rules_config(ctx)
    rule = _first(rows, "rule_matched")
    if rule:
        return _step(2, rule_fired_text(rule.payload.get("rule_id"), case.rule_pattern), DONE, rules_input, rules_cfg)
    if _first(rows, "held_paused"):
        return _step(2, "held: paused", DONE, rules_input, f"{rules_cfg}; pause switch on")
    return _step(2, "no rule matched", DONE, rules_input, rules_cfg)


def _classify_step(rows: list[AuditEvent], ctx: Context) -> Step:
    """Step 3: the model's answer, or why the model was not called or failed. A reviewer's correction is added."""
    threshold = _threshold_text(ctx)
    model_input = f"the masked message: {ctx.masked}" if ctx.masked is not None else "the masked message"
    chain_cfg = f"chain {ctx.chain}, {threshold}" if ctx.chain else threshold
    classified = _first(rows, "classified")
    if _first(rows, "rule_matched"):
        step = _step(3, "skipped: rule fired", SKIPPED, "nothing: no model call", "-")
    elif _first(rows, "held_paused"):
        step = _step(3, "skipped: paused", SKIPPED, "nothing: no model call", "pause switch on")
    elif _first(rows, "mask_failed"):
        step = _step(3, "failed: masking failed, no model call", DONE, "nothing: masking failed", chain_cfg)
    elif _first(rows, "model_error"):
        step = _step(3, "failed: model error", DONE, model_input, chain_cfg)
    elif classified:
        step = _classified_step(classified, ctx, model_input)
    else:
        step = _step(3, "not run yet", PENDING)
    corrected = _last(rows, "class_corrected")
    if corrected:
        new_class = corrected.payload.get("new_class")
        step = replace(step, result=f"{step.result}; corrected to {new_class} by {corrected.actor}")
    return step


def _classified_step(classified: AuditEvent, ctx: Context, model_input: str) -> Step:
    """Step 3 when the model answered: label, confidence, provider and subtype, e.g. "fee_question 0.90 via fake"."""
    payload = classified.payload
    label = payload.get("class")
    confidence = payload.get("confidence")
    provider = payload.get("provider")
    text = f"{label} {confidence:.2f}" if isinstance(confidence, (int, float)) else str(label)
    if payload.get("reason_code") == "low_confidence":
        text += " (low confidence)"
    if provider:
        text += f" via {provider}"
    if payload.get("subtype"):
        text += f"; subtype {payload['subtype']}"
    model_cfg = ctx.providers.get(provider or "", "")
    cfg = ", ".join(part for part in (model_cfg, _threshold_text(ctx)) if part)
    return _step(3, text, DONE, model_input, cfg)


def _template_step(case: Case, rows: list[AuditEvent], ctx: Context) -> Step:
    """Step 4: the template used, or why there is no draft. The last outcome wins (a class correction redrafts)."""
    tpl_input = f"class {case.class_name}, language {case.language}, ticket fields"
    tpl_cfg = "taxonomy.yaml, templates/, allowed fields in settings.yaml"
    rule = _first(rows, "rule_matched")
    step = _step(4, "not run yet", PENDING)
    for row in rows:
        reason_code = row.payload.get("reason_code")
        if row.event == "drafted":
            step = _step(4, str(row.payload.get("template_id")), DONE, tpl_input, tpl_cfg)
        elif row.event == "draft_blocked":
            if reason_code == "missing_field":
                why = f"missing {row.payload.get('field')}"
            else:
                why = f"no {row.payload.get('lang')} template"
            step = _step(4, f"no draft: {why}", SKIPPED, tpl_input, tpl_cfg)
        elif row.event == "routed" and reason_code in _NO_DRAFT:
            if rule and reason_code in {"locked_class", "rule_escalation"}:
                # The pipeline records the locked class first, but what the reader needs is that a rule fired.
                rule_id = rule.payload.get("rule_id")
                step = _step(4, f"no draft: rule {rule_id} fired", SKIPPED, tpl_input, _rules_config(ctx))
                continue
            why = _NO_DRAFT[reason_code]
            if reason_code == "no_draft_class" and row.payload.get("class") == UNCLEAR:
                why = "class unclear"
            step = _step(4, f"no draft: {why}", SKIPPED, tpl_input, "risk flag and draft mode in taxonomy.yaml")
    return step


def _review_steps(case: Case, rows: list[AuditEvent], ctx: Context) -> list[Step]:
    """Steps 5 and 6: what the reviewer did (or still has to do) and whether a reply went out."""
    gate_cfg = f"approval gate, reviewer {ctx.reviewer}" if ctx.reviewer else "approval gate"
    review_input = f"draft {case.draft_hash[:8]}" if case.draft_hash else "the case, without a draft"
    reply_cfg = f"AI-disclosure line ({case.language}) from settings.yaml"
    not_sent = _step(6, "not sent yet", PENDING, "the approved draft", reply_cfg)
    handled_by_person = _step(6, "no reply: handled by a person", SKIPPED, "-", "-")
    if case.state == CaseState.SENT:
        approved = _last(rows, "approved")
        who = approved.actor if approved else case.reviewer_id
        verb = "edited and approved" if _first(rows, "edited") else "approved"
        return [_step(5, f"{verb} by {who}", DONE, review_input, gate_cfg),
                _step(6, "sent, with AI-assistance note", DONE, "the approved draft", reply_cfg)]
    if case.state == CaseState.TAKEN:
        return [_step(5, f"taken by {case.reviewer_id}", DONE, review_input, gate_cfg), handled_by_person]
    if case.state == CaseState.ESCALATED:
        by = _last(rows, "escalated")
        text = f"escalated by {by.actor}: waiting for Take case" if by else "escalated: waiting for Take case"
        return [_step(5, text, YOUR_TURN, review_input, gate_cfg), handled_by_person]
    if case.state == CaseState.DRAFTED:
        text = "waiting: approve, edit or escalate" + (" (edited)" if case.edited else "")
        return [_step(5, text, YOUR_TURN, review_input, gate_cfg), not_sent]
    if case.state == CaseState.NEEDS_PERSON:
        return [_step(5, "waiting: pick a class or escalate", YOUR_TURN, review_input, gate_cfg), not_sent]
    return [_step(5, "waiting", PENDING), _step(6, "not sent yet", PENDING)]


# --- AI decision box ----------------------------------------------------------------------------
@dataclass(frozen=True)
class AIDecision:
    """What the model did for this case, in plain words. Built from the case, its audit rows and the config."""

    summary: str
    rows: list[tuple[str, str]] = field(default_factory=list)  # (label, value), one line each
    model_called: bool = False
    facts: list[tuple[str, str]] = field(default_factory=list)  # short (label, value) pairs shown on one line


def _short(text: str) -> str:
    if len(text) <= BOX_TEXT_CHARS:
        return text
    return text[:BOX_TEXT_CHARS].rstrip() + "… (full text under How this was decided)"


def rule_fired_text(rule_id: object, pattern: str | None) -> str:
    """'rule fraud_keywords fired on the keyword "betrug"': the pattern comes from the config, not the message."""
    text = f"rule {rule_id} fired"
    if pattern:
        kind = "pattern" if pattern.startswith("re:") else "keyword"
        text += f" on the {kind} \"{pattern}\""
    return text


def ai_decision(case: Case, rows: list[AuditEvent], ctx: Context | None = None) -> AIDecision:
    """The AI decision box: whether a model was called, what it answered and why the case went where it did."""
    if ctx is None:
        ctx = Context()
    first: dict[str, AuditEvent] = {}
    for row in rows:
        first.setdefault(row.event, row)

    skipped = _no_model_call(case, first)
    if skipped is not None:
        return AIDecision(skipped)
    saw = [("The model saw", _short(ctx.masked) if ctx.masked is not None else "the masked message")]
    error = first.get("model_error")
    if error:
        return AIDecision(f"The AI call failed ({error.payload.get('reason_code')}), so a person decides.",
                          saw, True, [("Models tried", ctx.chain or "-")])
    classified = first.get("classified")
    if not classified:
        return AIDecision("The AI has not run for this case yet.")

    rows_out = list(saw)
    if case.model_explanation:
        rows_out.append(("Model's explanation (unverified)", case.model_explanation))
    return AIDecision(_answer_summary(case, classified, first), rows_out, True, _answer_facts(case, classified, ctx))


def _no_model_call(case: Case, first: dict[str, AuditEvent]) -> str | None:
    """Why no model was called (a rule fired, triage was paused, masking failed), or None if one was."""
    rule = first.get("rule_matched")
    if rule:
        text = rule_fired_text(rule.payload.get("rule_id"), case.rule_pattern)
        return f"No AI call: {text}" + (" from pack/rules.yaml." if case.rule_pattern else ".")
    if "held_paused" in first:
        return "No AI call: triage was paused when this message arrived."
    if "mask_failed" in first:
        return "No AI call: masking personal data failed, so nothing was sent to a model."
    return None


def _answer_facts(case: Case, classified: AuditEvent, ctx: Context) -> list[tuple[str, str]]:
    """The model's answer on one line: predicted class (and subtype), confidence against the threshold, provider."""
    payload = classified.payload
    if payload.get("reason_code") == "unknown_label":
        predicted = "not a known class"
    else:
        predicted = (case.predicted_class or payload.get("class") or "-").replace("_", " ")
        if payload.get("subtype"):
            predicted += f" / {str(payload['subtype']).replace('_', ' ')}"
    conf = payload.get("confidence")
    confidence = f"{conf:.2f}" if isinstance(conf, (int, float)) else "-"
    if ctx.threshold is not None:
        confidence += f", needs {ctx.threshold:.2f}"
    provider = payload.get("provider") or ""
    return [
        ("Predicted class", predicted),
        ("Confidence", confidence),
        ("Answered by", ctx.provider_labels.get(provider, provider) or "-"),
    ]


def _answer_summary(case: Case, classified: AuditEvent, first: dict[str, AuditEvent]) -> str:
    """One sentence on the outcome. A confident answer that still ended at a person (missing field or language)
    says why, unless a reviewer has since corrected the class."""
    reason = classified.payload.get("reason_code")
    blocked = first.get("draft_blocked")
    blocked_after_confident_answer = (
        reason == "model" and blocked is not None and blocked.actor == "pipeline"
        and case.state == CaseState.NEEDS_PERSON and "class_corrected" not in first
    )
    if not blocked_after_confident_answer:
        return _AI_SUMMARY.get(reason, "The AI classified this message.")
    if blocked.payload.get("reason_code") == "missing_field":
        return ("The AI picked a class with enough confidence, but a required detail is missing "
                f"({blocked.payload.get('field')}), so no draft was made.")
    return ("The AI picked a class with enough confidence, but there is no approved template "
            f"in this language ({blocked.payload.get('lang')}), so no draft was made.")
