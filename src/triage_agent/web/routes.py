"""HTTP endpoints of the reviewer console. Each one parses the request, calls the service and renders or redirects.

GET requests only read. Every action is a POST that calls the service (and through it the gate) and then
redirects, usually to the next case. Replies leave only through Gate.approve.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse

from .service import ConsoleService, NotFound, Outcome
from .views import ConsoleViews

router = APIRouter()


def get_service(request: Request) -> ConsoleService:
    return request.app.state.console


def get_views(request: Request) -> ConsoleViews:
    return request.app.state.views


Service = Annotated[ConsoleService, Depends(get_service)]
Views = Annotated[ConsoleViews, Depends(get_views)]


def redirect(outcome: Outcome) -> RedirectResponse:
    """303 to the page an action leads to. The URL carries only a message key, never message text."""
    if outcome.new_message_screen:
        url = f"/new?msg={outcome.msg}"
    elif outcome.case_id:
        url = f"/cases/{outcome.case_id}?msg={outcome.msg}"
    else:
        url = f"/?msg={outcome.msg}"
    return RedirectResponse(url, status_code=303)


async def not_found(_request: Request, exc: Exception) -> JSONResponse:
    """A missing case or scenario is a 404 with a short detail, like FastAPI's HTTPException."""
    detail = exc.detail if isinstance(exc, NotFound) else "not found"
    return JSONResponse({"detail": detail}, status_code=404)


# --- Pages (read only) ------------------------------------------------------------------------------
@router.get("/health")
def health(views: Views) -> dict[str, object]:
    """Liveness check for containers: provider ids only, no state change, no secrets."""
    return {"status": "ok", "models": views.model_ids}


@router.get("/system", response_class=HTMLResponse)
def setup_page(service: Service, views: Views) -> HTMLResponse:
    return views.setup(service.is_paused())


@router.get("/monitor", response_class=HTMLResponse)
def monitor_page(service: Service, views: Views) -> HTMLResponse:
    return views.monitor(service.monitor_view())


@router.get("/", response_class=HTMLResponse)
def index(service: Service, views: Views, msg: str | None = None) -> HTMLResponse:
    return views.review(service.first_case_view(), msg)


@router.get("/new", response_class=HTMLResponse)
def new_message(service: Service, views: Views, msg: str | None = None) -> HTMLResponse:
    """The New message screen: the queue and the test-message buttons, no case open."""
    return views.review(service.queue_view(), msg)


@router.get("/cases/{case_id}", response_class=HTMLResponse)
def show_case(service: Service, views: Views, case_id: str, msg: str | None = None) -> HTMLResponse:
    return views.review(service.case_view(case_id), msg)


# --- Actions (POST only) ----------------------------------------------------------------------------
@router.post("/cases/{case_id}/approve")
def approve(service: Service, case_id: str, draft_hash: str = Form(...), body: str = Form(...)) -> RedirectResponse:
    return redirect(service.approve(case_id, draft_hash, body))


@router.post("/cases/{case_id}/escalate")
def escalate(service: Service, case_id: str) -> RedirectResponse:
    return redirect(service.escalate(case_id))


@router.post("/cases/{case_id}/take")
def take(service: Service, case_id: str) -> RedirectResponse:
    return redirect(service.take(case_id))


@router.post("/cases/{case_id}/class")
def correct_class(service: Service, case_id: str, new_class: str = Form("")) -> RedirectResponse:
    """A missing or placeholder class gets the error banner (not a 422); the gate rejects it before any write."""
    return redirect(service.correct_class(case_id, new_class))


@router.post("/pause")
def pause(service: Service, paused: str = Form(...)) -> RedirectResponse:
    return redirect(service.set_paused(paused == "on"))


@router.post("/scenarios/{name}")
def run_scenario(service: Service, name: str) -> RedirectResponse:
    return redirect(service.run_scenario(name))


@router.post("/messages")
def send_message(service: Service, text: str = Form(""), language: str = Form("")) -> RedirectResponse:
    """A typed test message. Checked by the service, not by Form limits, so a bad input gets a banner, not a 422."""
    return redirect(service.submit_message(text, language))
