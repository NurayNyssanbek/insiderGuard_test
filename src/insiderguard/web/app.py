"""InsiderGuard analyst console: FastAPI JSON API + server-rendered pages.

    insiderguard serve            -> http://127.0.0.1:8000
    /docs                         -> interactive API documentation
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from ..config import Settings, load_settings
from .repository import STATUS_ORDER, VERDICTS, NotReady, Repository

HERE = Path(__file__).parent


class VerdictIn(BaseModel):
    verdict: str = Field(pattern="^(confirmed|benign|follow_up)$")
    comment: str = ""
    analyst: str = "analyst"


def _clean(obj):
    """Make pandas/numpy values JSON-safe (NaN -> None, timestamps -> ISO)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()[:10]
    if hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings(os.environ.get("INSIDERGUARD_CONFIG"),
                                         dataset=os.environ.get("INSIDERGUARD_DATASET"))
    app = FastAPI(title="InsiderGuard", version="0.1.0",
                  description="Daily ranked insider-threat alerts with explanations (read API + analyst verdicts).")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters["fmt"] = lambda v, d=2: "—" if v is None or (isinstance(v, float) and math.isnan(v)) \
        else f"{v:,.{d}f}"
    templates.env.filters["pct"] = lambda v, d=1: "—" if v is None or (isinstance(v, float) and math.isnan(v)) \
        else f"{v * 100:.{d}f}%"
    templates.env.filters["tojson_safe"] = lambda v: json.dumps(_clean(v))

    state: dict[str, Repository] = {}

    def repo() -> Repository:
        if "repo" not in state:
            state["repo"] = Repository(settings.out_dir, settings.features_path)
        return state["repo"]

    def page(request: Request, name: str, active: str, **ctx):
        r = repo()
        base = {"active": active, "meta": r.meta, "k_main": r.k_main}
        return templates.TemplateResponse(request, name, {**base, **ctx})

    @app.exception_handler(NotReady)
    async def not_ready(request: Request, exc: NotReady):
        if request.url.path.startswith("/api"):
            return JSONResponse({"detail": str(exc)}, status_code=503)
        return templates.TemplateResponse(request, "not_ready.html", {"message": str(exc)}, status_code=503)

    # ------------------------------------------------------------------ pages
    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request, day: int | None = None):
        r = repo()
        d = day or r.default_day()
        return page(request, "dashboard.html", "dashboard", d=r.dashboard(d), days=r.alert_days())

    @app.get("/alerts", response_class=HTMLResponse)
    def alerts(request: Request, day: int | None = None, k: int = Query(10, ge=1, le=20), status: str = "All"):
        r = repo()
        d = day or r.default_day()
        return page(request, "alerts.html", "alerts", day=d, date=r.day_date(d), k=k, status=status,
                    rows=r.queue(d, k, status).to_dict("records"), counts=r.status_counts(d, k),
                    days=r.alert_days(), statuses=["All", *STATUS_ORDER],
                    n_scored=int((r.scores["day_index"] == d).sum()))

    @app.get("/alerts/{alert_id}", response_class=HTMLResponse)
    def alert_detail(request: Request, alert_id: str):
        try:
            a = repo().alert(alert_id)
        except KeyError as exc:
            raise HTTPException(404, f"alert {alert_id} not found") from exc
        return page(request, "alert_detail.html", "alerts", a=a, verdicts=VERDICTS)

    @app.post("/alerts/{alert_id}/verdict")
    def alert_verdict_form(alert_id: str, verdict: str = Form(...), comment: str = Form("")):
        try:
            repo().set_verdict(alert_id, verdict, comment)
        except KeyError as exc:
            raise HTTPException(404, f"alert {alert_id} not found") from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return RedirectResponse(f"/alerts/{alert_id}", status_code=303)

    @app.get("/users", response_class=HTMLResponse)
    def users(request: Request, q: str = "", role: str = "", show: str = "alerts", page_no: int = Query(1, ge=1)):
        r = repo()
        u = r.list_users(q, role, show)
        per = 25
        pages = max(1, math.ceil(len(u) / per))
        page_no = min(page_no, pages)
        return page(request, "users.html", "users", rows=u.iloc[(page_no - 1) * per: page_no * per].to_dict("records"),
                    total=len(u), q=q, role=role, show=show, roles=r.roles(), page_no=page_no, pages=pages)

    @app.get("/users/{user}", response_class=HTMLResponse)
    def user_profile(request: Request, user: str, day: int | None = None):
        try:
            p = repo().user_profile(user, day)
        except KeyError as exc:
            raise HTTPException(404, f"user {user} not found") from exc
        return page(request, "user_profile.html", "users", p=p)

    @app.get("/metrics", response_class=HTMLResponse)
    def metrics(request: Request):
        r = repo()
        return page(request, "metrics.html", "metrics", v=r.metrics_view())

    # -------------------------------------------------------------------- API
    @app.get("/api/meta", tags=["api"])
    def api_meta():
        return _clean(repo().meta)

    @app.get("/api/alerts", tags=["api"])
    def api_alerts(day: int | None = None, k: int = Query(10, ge=1, le=20), status: str = "All"):
        r = repo()
        d = day or r.default_day()
        cols = ["alert_id", "user", "day", "day_index", "rank", "score", "status", "explanation"]
        return {"day_index": d, "date": r.day_date(d), "k": k,
                "alerts": _clean(r.queue(d, k, status)[cols].to_dict("records"))}

    @app.get("/api/alerts/{alert_id}", tags=["api"])
    def api_alert(alert_id: str):
        try:
            return _clean(repo().alert(alert_id))
        except KeyError as exc:
            raise HTTPException(404, f"alert {alert_id} not found") from exc

    @app.post("/api/alerts/{alert_id}/verdict", tags=["api"])
    def api_verdict(alert_id: str, body: VerdictIn):
        try:
            return repo().set_verdict(alert_id, body.verdict, body.comment, body.analyst)
        except KeyError as exc:
            raise HTTPException(404, f"alert {alert_id} not found") from exc

    @app.get("/api/users", tags=["api"])
    def api_users(q: str = "", role: str = "", show: str = "all"):
        cols = ["user", "role", "department", "active_days", "alerts", "max_score", "last_alert", "cold_start_now"]
        return _clean(repo().list_users(q, role, show)[cols].to_dict("records"))

    @app.get("/api/users/{user}", tags=["api"])
    def api_user(user: str, day: int | None = None):
        try:
            return _clean(repo().user_profile(user, day))
        except KeyError as exc:
            raise HTTPException(404, f"user {user} not found") from exc

    @app.get("/api/metrics", tags=["api"])
    def api_metrics():
        return _clean(repo().results)

    @app.get("/health", tags=["api"])
    def health():
        return {"status": "ok", "dataset": settings.dataset}

    return app
