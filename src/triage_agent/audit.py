"""Append-only audit log. Payloads hold ids, labels, numbers and hashes only, never message text."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel

ALLOWED_PAYLOAD_KEYS = {
    "class", "subtype", "confidence", "rule_id", "template_id", "draft_hash", "old_hash", "new_hash",
    "reason_code", "field", "lang", "error_type", "state", "team", "ticket_id", "old_class", "new_class", "provider",
    # Which pattern of the rule fired, as its position in pack/rules.yaml (resolve it with the row's config
    # version). An index, not the keyword: a keyword that fired also occurs in the customer's message.
    "pattern_index",
}


class AuditEvent(BaseModel):
    id: int
    case_id: str
    ts: str
    actor: str
    event: str
    config_version: str
    payload: dict[str, Any]


_COLUMNS = "id, case_id, ts, actor, event, config_version, payload_json"


def _to_event(row: tuple) -> AuditEvent:
    """One audit table row, in _COLUMNS order, as an AuditEvent."""
    event_id, case_id, ts, actor, event, config_version, payload_json = row
    return AuditEvent(id=event_id, case_id=case_id, ts=ts, actor=actor, event=event, config_version=config_version,
                      payload=json.loads(payload_json))


class AuditLog:
    def __init__(self, conn: sqlite3.Connection, config_version: str):
        self.conn = conn
        self.config_version = config_version
        conn.execute(
            "CREATE TABLE IF NOT EXISTS audit ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, case_id TEXT NOT NULL, ts TEXT NOT NULL,"
            " actor TEXT NOT NULL, event TEXT NOT NULL, config_version TEXT NOT NULL, payload_json TEXT NOT NULL)"
        )
        conn.commit()

    def write(self, case_id: str, actor: str, event: str, **payload: Any) -> None:
        unknown = set(payload) - ALLOWED_PAYLOAD_KEYS
        if unknown:
            raise ValueError(f"audit payload keys not allowed: {sorted(unknown)}")
        for value in payload.values():
            if not (value is None or isinstance(value, (int, float, bool)) or (isinstance(value, str) and len(value) <= 80)):
                raise ValueError("audit payload values must be short scalars")
        self.conn.execute(
            "INSERT INTO audit (case_id, ts, actor, event, config_version, payload_json) VALUES (?, ?, ?, ?, ?, ?)",
            (
                case_id,
                datetime.now(timezone.utc).isoformat(),
                actor,
                event,
                self.config_version,
                json.dumps(payload, sort_keys=True),
            ),
        )
        self.conn.commit()

    def recent(self, limit: int = 20) -> list[AuditEvent]:
        """The newest rows across all cases, newest first."""
        rows = self.conn.execute(f"SELECT {_COLUMNS} FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [_to_event(row) for row in rows]

    def events(self, case_id: str | None = None) -> list[AuditEvent]:
        """Rows for one case, or every row when case_id is None, oldest first."""
        if case_id is None:
            rows = self.conn.execute(f"SELECT {_COLUMNS} FROM audit ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(f"SELECT {_COLUMNS} FROM audit WHERE case_id = ? ORDER BY id", (case_id,)).fetchall()
        return [_to_event(row) for row in rows]
