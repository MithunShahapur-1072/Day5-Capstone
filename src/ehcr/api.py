"""FastAPI service: query API, graph explorer data, DAG, observability / SRE / RCA dashboard endpoints."""
from __future__ import annotations

import json
import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import chaos
from .config import HP, KPI_TARGETS, SETTINGS
from .runtime import get_runtime
from .workflow import run_query

UI_DIR = Path(__file__).parent / "ui"
app = FastAPI(title="EHCR - Enterprise Healthcare Graph RAG", version="1.0.0",
              description="LangGraph + MCP Graph RAG with Observability, SRE, RCA and Red-Team agents")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    hospital_tenant_id: str | None = None
    max_hops: int | None = Field(None, ge=1, le=3)


def admin(x_admin_token: str | None = Header(default=None)):
    if SETTINGS.admin_token and not secrets.compare_digest(x_admin_token or "", SETTINGS.admin_token):
        raise HTTPException(401, "admin token required")


@app.on_event("startup")
def _startup():
    get_runtime()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    return get_runtime().health()


@app.post("/query")
def query(req: QueryRequest, response: Response):
    rt = get_runtime()
    try:
        out = run_query(rt, req.query, req.hospital_tenant_id, req.max_hops)
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))
    response.headers["X-SRE-Breaker"] = out["sre"]["breaker"]
    response.headers["X-Cache"] = "HIT" if out["cache_hit"] else "MISS"
    response.headers["X-Request-Id"] = out["request_id"]
    if out["status"] == "error":
        response.status_code = 503
    return out


@app.get("/graph")
def graph(tenant: str | None = None):
    try:
        return get_runtime().index(tenant or SETTINGS.default_tenant).graph_view()
    except KeyError as e:
        raise HTTPException(404, str(e).strip("'\""))


@app.get("/dag")
def dag():
    rt = get_runtime()
    return {"workflow": rt.workflow.get_graph().draw_mermaid(), "rca_subgraph": rt.rca_graph.get_graph().draw_mermaid()}


@app.get("/kpis")
def kpis():
    return get_runtime().telemetry.kpis()


@app.get("/metrics")
def metrics(window_s: float = 300):
    rt = get_runtime()
    return {"telemetry": rt.telemetry.metrics(window_s), "cache": rt.cache.stats(), "mcp": {k: v.stats() for k, v in rt.mcp.items()},
            "observability": {"written": rt.observability.written, "dropped": rt.observability.dropped, "queue": rt.observability.q.qsize()}}


@app.get("/traces")
def traces(limit: int = 50):
    return get_runtime().telemetry.recent(min(limit, 500))


@app.get("/sre/state")
def sre_state():
    return {**get_runtime().sre.state(), "chaos": chaos.state() if SETTINGS.enable_chaos else "disabled"}


@app.get("/incidents")
def incidents():
    return get_runtime().telemetry.incidents(50)


@app.get("/rca")
def rca_list():
    return [{k: v for k, v in r.items() if k != "markdown"} for r in get_runtime().rca.reports][-50:]


@app.get("/rca/{rid}", response_class=PlainTextResponse)
def rca_get(rid: str):
    p = SETTINGS.reports_dir / "rca" / f"{Path(rid).name}.md"
    if not p.exists():
        raise HTTPException(404, "report not found")
    return p.read_text()


@app.get("/config/hyperparameters")
def get_hp():
    return {"hyperparameters": HP.to_dict(), "kpi_targets": KPI_TARGETS}


@app.post("/config/hyperparameters", dependencies=[Depends(admin)])
def set_hp(body: dict):
    try:
        return HP.update(**body)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/admin/chaos", dependencies=[Depends(admin)])
def admin_chaos(body: dict):
    try:
        return chaos.configure(**body) if body else (chaos.reset() or chaos.state())
    except PermissionError as e:
        raise HTTPException(403, str(e))


@app.post("/admin/reindex", dependencies=[Depends(admin)])
def reindex():
    rt = get_runtime()
    rt.load_indexes(force_rebuild=True)
    return {t: ix.stats for t, ix in rt.indexes.items()}


@app.get("/", response_class=HTMLResponse)
def ui():
    return FileResponse(UI_DIR / "index.html")


app.mount("/static", StaticFiles(directory=UI_DIR), name="static")
