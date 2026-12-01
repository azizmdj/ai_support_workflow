"""HTML for the console's three pages, rendered from what the service read. Nothing here touches the database."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader

from ..audit import AuditEvent
from ..config import Config, Scenario
from ..masking import try_mask
from ..models import FINAL_STATES, Case, CaseState
from . import monitor, system
from .durations import human_duration, relative_due, short_due
from .journey import Context, ai_decision, journey
from .service import LANES, MAX_MESSAGE_CHARS, CaseView, MonitorView

HERE = Path(__file__).parent

# Banner text for each message key an action redirects with (?msg=...).
MESSAGES = {
    "sent": "Reply sent via mock ticket system.",
    "edited_sent": "Edited reply sent via mock ticket system. The edit and the approval are both logged.",
    "escalated": "Case escalated. It is now in the Urgent lane.",
    "corrected": "Class corrected. The case moved to the lane for its new class.",
    "redrafted": "Class changed. A new draft was made from the new class's template.",
    "corrected_stayed": "Class changed, but no draft could be made. The case stays in Needs a person.",
    "taken": "Case taken. It left the queue.",
    "paused": "Triage paused. New tickets go to a person unless a rule escalates them.",
    "resumed": "Triage resumed.",
    "scenario": "New scenario ticket created and triaged.",
    "message": "Test message created and triaged.",
    "invalid_message": "Nothing was created. Type 1 to 2000 characters and pick a listed language.",
    "duplicate": "Nothing was created: a case for this ticket id already exists. Try again.",
    "stale": "This draft changed or was already handled. Nothing was sent. Check the current version below.",
    "error": "That action is not allowed for this case. Nothing was sent.",
}
ERROR_MESSAGES = {"stale", "error", "invalid_message", "duplicate"}

BLOCKED_NOTES = {
    "missing_field": "A required detail is missing, so no draft can be made. Ask the customer or escalate.",
    "missing_language": "There is no approved template in this language, so no draft can be made. Escalate.",
}
MASKING_FAILED = "(masking failed: nothing would be sent to a model)"


def blocked_note(events: list[AuditEvent]) -> str | None:
    """Why the latest draft attempt was blocked, if it was. A different class cannot fix this, so the card
    offers Escalate as the main action instead of "Set class and draft"."""
    for e in reversed(events):
        if e.event == "draft_blocked":
            return BLOCKED_NOTES.get(e.payload.get("reason_code"))
        if e.event in {"drafted", "class_corrected"}:
            return None
    return None


def class_label(name: str | None) -> str:
    return (name or "no class").replace("_", " ")


def queue_line(case: Case, now: datetime) -> str:
    """One short line per queue item, e.g. "T03 · fraud report · 1h late"; a closed case shows its outcome."""
    tail = case.state.value if case.state in FINAL_STATES else short_due(case.due_at, now)
    return f"{case.ticket_id} · {class_label(case.class_name)} · {tail}"


def masked_view(text: str) -> str:
    """What a real model sees. Computed on the fly from the stored ticket, never stored."""
    masked = try_mask(text)
    return MASKING_FAILED if masked is None else masked


class ConsoleViews:
    """Renders the Review, Setup and Monitor pages. Holds the fixed facts every page shows (model chain, config)."""

    def __init__(self, config: Config, model_ids: list[str], offline_test_ids: set[str], reviewer: str,
                 scenarios: dict[str, Scenario], languages: list[str], now: Callable[[], datetime], eval_results: Path,
                 env: Mapping[str, str]):
        self.config = config
        self.model_ids = model_ids
        self.offline_test_ids = offline_test_ids  # injected providers that are offline test models
        self.reviewer = reviewer
        self.scenarios = scenarios
        self.languages = languages
        self.now = now
        self.eval_results = eval_results
        self.env = env
        self.model_label = ", then ".join(self._label(pid) for pid in model_ids)
        self.jinja = Environment(loader=FileSystemLoader(HERE / "templates"), autoescape=True)

    def review(self, view: CaseView, msg: str | None) -> HTMLResponse:
        """The Review page: the queue, and the open case card with its trail and AI decision box."""
        current = self.now()
        selected = view.selected
        is_final = bool(selected and selected.state in FINAL_STATES)
        steps = []
        ai = None
        if selected:
            ctx = self._trail_context(view)
            steps = journey(selected, view.events, ctx)
            ai = ai_decision(selected, view.events, ctx)
        open_lanes = [(key, title, view.lanes[key], True) for key, title, _state in LANES]
        return self._page(
            "review.html", "review", view.paused, msg,
            scenarios=list(self.scenarios.values()),
            languages=self.languages,
            max_chars=MAX_MESSAGE_CHARS,
            lanes=open_lanes + [("done", "Done", view.lanes["done"], is_final)],
            is_final=is_final,
            total=sum(len(view.lanes[key]) for key, _title, _state in LANES),
            selected=selected,
            ticket=view.ticket,
            events=view.events,
            steps=steps,
            ai=ai,
            classes=self.config.model_classes(),
            due=lambda c: relative_due(c.due_at, current),
            line=lambda c: queue_line(c, current),
            blocked=blocked_note(view.events) if selected and selected.state == CaseState.NEEDS_PERSON else None,
        )

    def setup(self, paused: bool) -> HTMLResponse:
        """The Setup tab. Read-only; the prompt is rendered with a placeholder and no model is called."""
        config = self.config
        prompt_system, prompt_user = system.classifier_prompt(config)
        return self._page(
            "system.html", "system", paused,
            flow=system.flow_rows(config, self.model_ids),
            threshold=config.settings.confidence_threshold,
            unclear_deadline=human_duration(config.settings.unclear_deadline),
            reviewer=self.reviewer,
            providers=system.provider_rows(config, self.model_ids, self.env),
            classes=system.class_rows(config),
            rules=system.rule_rows(config),
            deadlines={name: human_duration(cls.deadline) for name, cls in config.classes.items()},
            templates=system.template_rows(config),
            allowed_fields=config.settings.allowed_fields,
            disclosure=sorted(config.settings.ai_disclosure.items()),
            prompt_system=prompt_system,
            prompt_user=prompt_user,
            transitions=system.transitions(),
        )

    def monitor(self, view: MonitorView) -> HTMLResponse:
        """Read-only overview: counts, overdue cases, the latest eval report and recent audit rows."""
        current = self.now()
        return self._page(
            "monitor.html", "monitor", view.paused,
            states=monitor.state_counts(view.cases),
            late=monitor.overdue(view.cases, current),
            by_class=monitor.class_counts(view.cases),
            report=monitor.latest_eval(self.eval_results, list(self.config.models.providers)),
            events=view.recent_events,
            line=lambda c: queue_line(c, current),
        )

    def _trail_context(self, view: CaseView) -> Context:
        """Config facts for the trail and the AI box, plus the masked message when a model was called."""
        model_called = any(e.event in {"classified", "model_error"} for e in view.events)
        return Context(
            masked=masked_view(view.ticket.text) if model_called and view.ticket else None,
            threshold=self.config.settings.confidence_threshold,
            rule_count=len(self.config.rules),
            providers={pid: system.model_summary(self.config, pid) for pid in self.model_ids},
            chain=" -> ".join(self.model_ids),
            reviewer=self.reviewer,
            provider_labels={pid: self._label(pid) for pid in self.model_ids},
        )

    def _label(self, pid: str) -> str:
        return system.provider_label(self.config, pid, self.offline_test_ids)

    def _page(self, template: str, name: str, paused: bool, msg: str | None = None, **context: Any) -> HTMLResponse:
        """Render a page with the shared header: tab, model chain, config version, pause state and banner."""
        header = {
            "page": name,
            "model_label": self.model_label,
            "config_version": self.config.version,
            "paused": paused,
            "banner": MESSAGES.get(msg or ""),
            "banner_is_error": msg in ERROR_MESSAGES,
        }
        return HTMLResponse(self.jinja.get_template(template).render(**header, **context))
