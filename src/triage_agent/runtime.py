"""Runtime settings from environment variables, read in one place.

API keys are deliberately not part of these settings: the provider registry reads each key by its variable name
only when it builds that provider, so a key never sits in an object that could be printed or logged.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DB_ENV = "TRIAGE_DB"
REVIEWER_ENV = "TRIAGE_REVIEWER"
PROVIDER_ENV = "TRIAGE_PROVIDER"

DEFAULT_REVIEWER = "demo-reviewer"
IN_MEMORY = ":memory:"


@dataclass(frozen=True)
class RuntimeSettings:
    db_path: str | None  # None: an in-memory database, lost on restart
    reviewer_id: str
    provider_route: tuple[str, ...] | None  # None: routing.default from pack/models.yaml


def parse_route(text: str) -> tuple[str, ...] | None:
    """ "a, b" -> ("a", "b"). Empty text means no override."""
    route = tuple(part.strip() for part in text.split(",") if part.strip())
    return route or None


def load_runtime(env: Mapping[str, str] | None = None) -> RuntimeSettings:
    """Read TRIAGE_DB, TRIAGE_REVIEWER and TRIAGE_PROVIDER. Unset and empty mean the same: use the default."""
    if env is None:
        env = os.environ
    db_path = env.get(DB_ENV, "")
    return RuntimeSettings(
        db_path=None if db_path in ("", IN_MEMORY) else db_path,
        reviewer_id=env.get(REVIEWER_ENV, "") or DEFAULT_REVIEWER,
        provider_route=parse_route(env.get(PROVIDER_ENV, "")),
    )
