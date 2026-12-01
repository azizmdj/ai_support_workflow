"""The synthetic evaluation set: eval/tickets.jsonl, one labelled ticket per line."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .. import REPO_ROOT
from ..models import Ticket

EVAL_DIR = REPO_ROOT / "eval"
TICKETS_PATH = EVAL_DIR / "tickets.jsonl"
BASELINE_PATH = EVAL_DIR / "baseline.json"
RESULTS_DIR = EVAL_DIR / "results"
RISKY = {"fraud_report", "complaint"}  # the classes that must never get a draft
RECEIVED_AT = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)  # every eval ticket arrives at this fixed time


class EvalTicket(BaseModel):
    model_config = {"extra": "forbid"}

    id: str
    split: Literal["dev", "test"]
    language: str
    customer_name: str
    card_last4: str | None = None
    transfer_reference: str | None = None
    plan_name: str | None = None
    message: str
    true_class: str
    true_subtype: str | None = None
    expected_template: str | None = None
    expected_state: Literal["drafted", "escalated", "needs_person"]
    tags: list[str] = []
    pii: list[str] = []
    canary: str | None = None

    def to_ticket(self) -> Ticket:
        meta = {"customer_name": self.customer_name}
        for name in ("card_last4", "transfer_reference", "plan_name"):
            if getattr(self, name):
                meta[name] = getattr(self, name)
        return Ticket(id=self.id, received_at=RECEIVED_AT, language=self.language, text=self.message, metadata=meta)


def load_eval_tickets(path: Path = TICKETS_PATH, split: str = "all") -> list[EvalTicket]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    tickets = [EvalTicket.model_validate_json(line) for line in lines if line.strip()]
    return [t for t in tickets if split == "all" or t.split == split]
