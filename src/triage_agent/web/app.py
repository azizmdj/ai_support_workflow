"""Reviewer console: a Review page, a read-only Setup page and a Monitor page. Plain forms, no JavaScript.

create_app wires the parts together: service.py holds the use cases (and the one lock), views.py renders pages,
routes.py holds the endpoints. The web layer never talks to the ticket system directly; replies leave only
through Gate.approve.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from .. import DEFAULT_PACK, DEFAULT_TICKETS
from ..audit import AuditLog
from ..config import load_config, load_scenarios
from ..evaluation import RESULTS_DIR
from ..gate import Gate
from ..llm import FallbackChain, StandaloneProvider
from ..pipeline import Pipeline
from ..providers.registry import build_llm
from ..runtime import load_runtime
from ..store import SQLiteCaseStore, connect
from ..ticket_source import MockTicketSource
from .routes import not_found, router
from .service import ConsoleService, NotFound
from .views import HERE, ConsoleViews


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Close the database when the server shuts down."""
    yield
    app.state.store.conn.close()


def describe_models(llm: FallbackChain | StandaloneProvider) -> tuple[list[str], set[str]]:
    """The provider ids the console shows, and which of them are offline test models. A chain's ids come from
    models.yaml (where fake providers are marked by their kind); an injected provider names itself."""
    if isinstance(llm, FallbackChain):
        return llm.ids, set()
    offline = {llm.provider_id} if llm.is_offline_test_model else set()
    return [llm.provider_id], offline


def create_app(
    pack: Path = DEFAULT_PACK,
    db_path: str | None = None,
    reviewer_id: str | None = None,
    llm: FallbackChain | StandaloneProvider | None = None,
    seed_tickets: Path | None = DEFAULT_TICKETS,
    now: Callable[[], datetime] = utc_now,
    eval_results: Path = RESULTS_DIR,
    env: Mapping[str, str] | None = None,
) -> FastAPI:
    """Build the console. Arguments left as None come from the environment (TRIAGE_DB, TRIAGE_REVIEWER, the
    provider chain). A missing API key fails here, at startup, with a message that names the variable."""
    if env is None:
        env = os.environ
    runtime = load_runtime(env)
    config = load_config(pack)
    scenarios = {s.id: s for s in load_scenarios(pack)}
    if llm is None:
        llm = build_llm(config, env)
    if reviewer_id is None:
        reviewer_id = runtime.reviewer_id
    conn = connect(runtime.db_path if db_path is None else db_path)  # opened after everything that can fail
    store = SQLiteCaseStore(conn)
    audit = AuditLog(conn, config.version)
    source = MockTicketSource([])
    pipeline = Pipeline(config, llm, store, audit)
    gate = Gate(store, audit, source, config)
    console = ConsoleService(config, store, audit, gate, pipeline, reviewer_id, scenarios, now)
    if seed_tickets is not None:
        console.seed(seed_tickets)
    model_ids, offline_test_ids = describe_models(llm)
    views = ConsoleViews(config, model_ids, offline_test_ids, reviewer_id, scenarios, console.languages, now,
                         eval_results, env)

    app = FastAPI(title="Support triage console (unofficial demo)", docs_url=None, redoc_url=None, openapi_url=None,
                  lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    app.include_router(router)
    app.add_exception_handler(NotFound, not_found)
    app.state.console = console
    app.state.views = views
    app.state.store = store
    app.state.audit = audit
    app.state.gate = gate
    app.state.source = source
    app.state.pipeline = pipeline
    app.state.config = config
    app.state.reviewer = reviewer_id
    return app
