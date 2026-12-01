"""The reviewer console's use cases, one method each. Routes call these; nothing else in the web layer touches the
case store, the audit log, the gate or the pipeline.

One lock serializes every method. The console shares one SQLite connection across FastAPI's worker threads, and
the gate's read-check-write steps must not interleave: approve reads the case, checks it is still a draft, sends,
then saves. Two approvals running side by side could both pass the check and send the reply twice.
"""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..audit import AuditEvent, AuditLog
from ..config import Config, Scenario
from ..gate import Gate, GateError
from ..models import FINAL_STATES, Case, CaseState, Ticket, normalize_newlines
from ..pipeline import DuplicateTicket, Pipeline
from ..store import CaseNotFound, CaseStore
from ..ticket_source import load_tickets

MAX_MESSAGE_CHARS = 2000
SEED_TIME_SCALE = 0.25  # fixture ages are compressed to a quarter when the console seeds an empty database
DEMO_CUSTOMER = {"customer_name": "Demo Customer"}  # fake name, so templates can greet a typed message

# (key, title, state) of the open lanes, in the order a reviewer works them.
# The Done lane holds FINAL_STATES (sent, taken), newest first.
LANES = [
    ("urgent", "Urgent", CaseState.ESCALATED),
    ("ready", "Ready to approve", CaseState.DRAFTED),
    ("needs", "Needs a person", CaseState.NEEDS_PERSON),
]
NO_DEADLINE = datetime.max.replace(tzinfo=timezone.utc)


class NotFound(Exception):
    """The case or scenario in the URL does not exist. The web layer answers 404 with this detail."""

    def __init__(self, detail: str):
        super().__init__(detail)
        self.detail = detail


@dataclass(frozen=True)
class CaseView:
    """Everything the Review page shows, read in one go under the lock."""

    selected: Case | None  # the open case card, or None for the queue alone
    ticket: Ticket | None
    events: list[AuditEvent]
    lanes: dict[str, list[Case]]  # lane key -> cases, including "done"
    paused: bool


@dataclass(frozen=True)
class MonitorView:
    cases: list[Case]
    recent_events: list[AuditEvent]
    paused: bool


@dataclass(frozen=True)
class Outcome:
    """Where the browser goes after an action, and which banner (a key of views.MESSAGES) it shows there."""

    msg: str
    case_id: str | None = None  # the case card to open; None opens the start of the queue
    new_message_screen: bool = False  # go back to the New message screen instead


class ConsoleService:
    def __init__(self, config: Config, store: CaseStore, audit: AuditLog, gate: Gate, pipeline: Pipeline,
                 reviewer: str, scenarios: dict[str, Scenario], now: Callable[[], datetime]):
        self.config = config
        self.store = store
        self.audit = audit
        self.gate = gate
        self.pipeline = pipeline
        self.reviewer = reviewer
        self.scenarios = scenarios
        self.now = now
        self.languages = sorted(config.settings.ai_disclosure, key=lambda lang: (lang != "en", lang))  # en first
        self._lock = threading.Lock()
        self._rotation = dict.fromkeys(scenarios, 0)  # scenario id -> how many times it was sent

    # --- Reads ------------------------------------------------------------------------------------
    def first_case_view(self) -> CaseView:
        """The Review page opened on the next case in the queue, or on the empty queue."""
        with self._lock:
            target = self._next_case_id()
            return self._view(self.store.get(target) if target else None)

    def case_view(self, case_id: str) -> CaseView:
        """The Review page opened on one case."""
        with self._lock:
            return self._view(self._get_case(case_id))

    def queue_view(self) -> CaseView:
        """The queue with no case open (the New message screen)."""
        with self._lock:
            return self._view(None)

    def monitor_view(self) -> MonitorView:
        with self._lock:
            return MonitorView(cases=self.store.list(), recent_events=self.audit.recent(20), paused=self.store.is_paused())

    def is_paused(self) -> bool:
        with self._lock:
            return self.store.is_paused()

    # --- Reviewer actions -------------------------------------------------------------------------
    def approve(self, case_id: str, draft_hash: str, body: str) -> Outcome:
        """Send the draft as shown to the reviewer. A changed body is saved as an edit first, so both are logged.
        A draft that changed or was handled since the page was loaded is never sent ("stale")."""
        with self._lock:
            case = self._get_case(case_id)
            if case.state != CaseState.DRAFTED or draft_hash != case.draft_hash:
                return Outcome("stale", case_id)
            edited = normalize_newlines(body).rstrip() != normalize_newlines(case.draft or "").rstrip()
            try:
                if edited:
                    draft_hash = self.gate.edit(case_id, self.reviewer, body).draft_hash or ""
                self.gate.approve(case_id, self.reviewer, draft_hash)
            except GateError:
                return Outcome("error", case_id)
            return self._next("edited_sent" if edited else "sent", skip=case_id)

    def escalate(self, case_id: str) -> Outcome:
        with self._lock:
            self._get_case(case_id)
            try:
                self.gate.escalate(case_id, self.reviewer)
            except GateError:
                return Outcome("error", case_id)
            return self._next("escalated", skip=case_id)

    def take(self, case_id: str) -> Outcome:
        with self._lock:
            self._get_case(case_id)
            try:
                self.gate.take(case_id, self.reviewer)
            except GateError:
                return Outcome("error", case_id)
            return self._next("taken", skip=case_id)

    def correct_class(self, case_id: str, new_class: str) -> Outcome:
        """Set the class and redraft. "Moved lane" is only said when the state really changed;
        otherwise the same case opens again, with a draft or with the reason there is none."""
        with self._lock:
            before = self._get_case(case_id).state
            try:
                after = self.gate.correct_class(case_id, self.reviewer, new_class).state
            except GateError:
                return Outcome("error", case_id)
            if after != before:
                return self._next("corrected", skip=case_id)
            if after == CaseState.DRAFTED:
                return Outcome("redrafted", case_id)
            return Outcome("corrected_stayed", case_id)

    def set_paused(self, paused: bool) -> Outcome:
        with self._lock:
            self.gate.set_paused(self.reviewer, paused)
            return self._next("paused" if paused else "resumed")

    # --- Test messages ----------------------------------------------------------------------------
    def run_scenario(self, name: str) -> Outcome:
        """Send the scenario's next variant, in turn, as a new ticket."""
        scenario = self.scenarios.get(name)
        if scenario is None:
            raise NotFound("unknown scenario")
        with self._lock:
            variant = scenario.variants[self._rotation[name] % len(scenario.variants)]
            self._rotation[name] += 1
            ticket_id = f"S-{name}-{uuid.uuid4().hex[:6]}"
            return self._create_ticket(ticket_id, variant.language, variant.text, variant.metadata, "scenario")

    def submit_message(self, text: str, language: str) -> Outcome:
        """A typed test message. Bad input gets a banner, never an error page; the text never goes into a URL."""
        text = normalize_newlines(text).strip()
        if not 1 <= len(text) <= MAX_MESSAGE_CHARS or language not in self.languages:
            return Outcome("invalid_message", new_message_screen=True)
        with self._lock:
            return self._create_ticket(f"M-{uuid.uuid4().hex[:6]}", language, text, dict(DEMO_CUSTOMER), "message")

    def seed(self, tickets_path: Path) -> None:
        """Fill an empty database with the fixture tickets. The newest one arrives "just now"; older ones keep
        their order with ages scaled down, so the first screen shows due-soon cases and only one clearly late
        fraud report. Deadlines are unchanged."""
        with self._lock:
            if self.store.list():
                return
            tickets = load_tickets(tickets_path)
            newest = max(t.received_at for t in tickets)
            start = self.now()
            for ticket in tickets:
                received = start - (newest - ticket.received_at) * SEED_TIME_SCALE
                self.pipeline.process(ticket.model_copy(update={"received_at": received}))

    # --- Helpers: call only while holding the lock --------------------------------------------------
    def _get_case(self, case_id: str) -> Case:
        try:
            return self.store.get(case_id)
        except CaseNotFound:
            raise NotFound("case not found") from None

    def _lanes(self) -> dict[str, list[Case]]:
        """Open lanes sorted by deadline (then id); the Done lane newest first."""
        cases = self.store.list()
        lanes = {}
        for key, _title, state in LANES:
            in_lane = [c for c in cases if c.state == state]
            lanes[key] = sorted(in_lane, key=lambda c: (c.due_at or NO_DEADLINE, c.id))
        done = [c for c in cases if c.state in FINAL_STATES]
        lanes["done"] = sorted(done, key=lambda c: c.received_at, reverse=True)
        return lanes

    def _next_case_id(self, skip: str | None = None) -> str | None:
        """Urgent first, then Ready, then Needs a person. Prefer a case other than the one just handled."""
        lanes = self._lanes()
        ordered = [case for key, _title, _state in LANES for case in lanes[key]]
        others = [case for case in ordered if case.id != skip] or ordered
        return others[0].id if others else None

    def _next(self, msg: str, skip: str | None = None) -> Outcome:
        return Outcome(msg, self._next_case_id(skip))

    def _view(self, selected: Case | None) -> CaseView:
        return CaseView(
            selected=selected,
            ticket=self.store.get_ticket(selected.ticket_id) if selected else None,
            events=self.audit.events(selected.id) if selected else [],
            lanes=self._lanes(),
            paused=self.store.is_paused(),
        )

    def _create_ticket(self, ticket_id: str, language: str, text: str, metadata: dict[str, str], msg: str) -> Outcome:
        """One path for every test message: build the ticket, run it through the pipeline and open its card.
        A ticket id that already has a case (a short random id can repeat) creates nothing and says so."""
        ticket = Ticket(id=ticket_id, received_at=self.now(), language=language, text=text, metadata=metadata)
        try:
            case = self.pipeline.process(ticket)
        except DuplicateTicket:
            return Outcome("duplicate", new_message_screen=True)
        return Outcome(msg, case.id)
