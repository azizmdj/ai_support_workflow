"""Reviewer class corrections -> masked candidate eval tickets, for a person to review. Nothing is trained."""

from __future__ import annotations

import json
from pathlib import Path

from ..audit import AuditLog
from ..masking import try_mask
from ..store import SQLiteCaseStore
from .dataset import EVAL_DIR

CANDIDATES_PATH = EVAL_DIR / "candidates.jsonl"


def export_corrections(store: SQLiteCaseStore, audit: AuditLog, out: Path = CANDIDATES_PATH) -> tuple[int, int]:
    """Write one masked candidate eval ticket per corrected case (the latest correction wins).

    Nothing is trained: the file is a review queue. A person checks each line (names and addresses are not
    masked), adds split, expected_state and the other fields, and only then moves it into tickets.jsonl.
    Returns (written, skipped because masking failed)."""
    latest: dict[str, str] = {}
    for e in audit.events():
        if e.event == "class_corrected":
            latest[e.case_id] = e.payload["new_class"]
    lines: list[str] = []
    skipped = 0
    for case_id, new_class in latest.items():
        case = store.get(case_id)
        ticket = store.get_ticket(case.ticket_id)
        masked = try_mask(ticket.text)
        if masked is None:
            skipped += 1  # fail closed: an unmasked text is never written
            continue
        lines.append(json.dumps({
            "id": ticket.id, "language": ticket.language, "message": masked, "true_class": new_class,
            "needs_review": True, "source": "class_corrected", "config_version": case.config_version,
        }, ensure_ascii=False))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return len(lines), skipped
